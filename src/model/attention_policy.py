"""Hybrid attention policy persistence and runtime patching for Sage-Decision-1.5.

Supports both ``causal`` (v1.0) and ``noncausal_full_attention`` (v1.5, where
full-attention layers run bidirectional attention across each unpadded request
while Gated DeltaNet linear-attention layers retain causal recurrence).
"""

from __future__ import annotations

import json
from functools import wraps
from pathlib import Path

KEY = "sage_decision_attention"
LEGACY_KEY = "intern_decision_attention"
MODES = ("causal", "noncausal_full_attention")


def checked(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"Unsupported attention mode: {mode!r}")
    return mode


def checkpoint_attention_policy(path: str | Path) -> tuple[str, int | None]:
    """Read attention policy metadata from a checkpoint's ``config.json``."""
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    entry = config.get(KEY)
    if entry is None:
        entry = config.get(LEGACY_KEY)
    if entry is None:
        return "causal", None
    if not isinstance(entry, dict) or entry.get("version") != 1:
        raise ValueError("Invalid persisted attention policy in config.json")
    mode = checked(entry.get("mode"))
    expected_full = entry.get("full_attention_layers")
    if expected_full is None:
        text_cfg = config.get("text_config", config)
        layer_types = text_cfg.get("layer_types")
        if layer_types:
            expected_full = sum(kind == "full_attention" for kind in layer_types)
    return mode, int(expected_full) if expected_full is not None else None


def _noncausal_hf_pre_hook(module, args, kwargs):
    hidden_states = args[0] if args else kwargs.get("hidden_states")
    if hidden_states is not None and hidden_states.shape[0] != 1:
        raise RuntimeError(
            "Non-causal full-attention HF inference expects a single unpadded sequence (batch_size == 1)."
        )
    new_args = list(args)
    if len(new_args) >= 3:
        new_args[2] = None
    new_kwargs = dict(kwargs)
    if "attention_mask" in new_kwargs:
        new_kwargs["attention_mask"] = None
    new_kwargs["is_causal"] = False
    return tuple(new_args), new_kwargs


def apply_hf_attention_policy(model, checkpoint: str | Path) -> tuple[str, int]:
    """Configure Hugging Face ``Qwen3_5ForConditionalGeneration`` full-attention layers."""
    mode, expected_full = checkpoint_attention_policy(checkpoint)
    if mode == "causal":
        return mode, 0

    language_model = getattr(getattr(model, "model", model), "language_model", None)
    if language_model is None or not hasattr(language_model, "layers"):
        raise RuntimeError("Could not locate language_model.layers on Qwen3_5ForConditionalGeneration")

    patched = 0
    for layer in language_model.layers:
        block_type = getattr(layer, "block_type", None) or getattr(layer, "layer_type", None)
        if block_type == "full_attention" or (block_type is None and hasattr(layer, "self_attn")):
            if not hasattr(layer, "self_attn"):
                raise RuntimeError("Full-attention layer is missing self_attn; refusing silent causal fallback")
            layer.self_attn.is_causal = False
            layer.self_attn.register_forward_pre_hook(_noncausal_hf_pre_hook, with_kwargs=True)
            patched += 1

    if expected_full is not None and patched != expected_full:
        raise RuntimeError(
            f"Patched {patched} full-attention layers, expected {expected_full}; refusing silent causal fallback"
        )
    if patched == 0:
        raise RuntimeError("No full-attention layers found to patch for noncausal_full_attention")
    return mode, patched


def _wrap_noncausal_xtuner_attn(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        if kwargs.get("cu_seqlens_q") is None or kwargs.get("cu_seqlens_k") is None:
            raise ValueError("Noncausal attention requires explicit sequence boundaries")
        kwargs["causal"] = False
        return fn(*args, **kwargs)

    return call


def apply_xtuner_attention_policy(language_model, mode: str, expected_full: int | None = None) -> int:
    """Configure XTuner Qwen3.5 full-attention layers to run non-causally."""
    mode = checked(mode)
    if mode == "causal":
        return 0
    layers = language_model.layers.values() if isinstance(language_model.layers, dict) else language_model.layers
    patched = 0
    for layer in layers:
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "attn_impl_func"):
            layer.self_attn.attn_impl_func = _wrap_noncausal_xtuner_attn(layer.self_attn.attn_impl_func)
            patched += 1
    if expected_full is None:
        layer_types = getattr(getattr(language_model, "config", None), "layers_type", None)
        if layer_types:
            expected_full = list(layer_types).count("full_attention")
    if expected_full is not None and patched != expected_full:
        raise RuntimeError(
            f"Patched {patched} XTuner full-attention layers, expected {expected_full}; refusing silent causal fallback"
        )
    if patched == 0:
        raise RuntimeError("No XTuner full-attention layers found to patch for noncausal_full_attention")
    return patched


def save_attention_policy(checkpoint: str | Path, mode: str) -> None:
    """Persist ``sage_decision_attention`` metadata into an exported HF ``config.json``."""
    mode = checked(mode)
    path = Path(checkpoint) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    layer_types = text.get("layer_types")
    if layer_types:
        full = sum(kind == "full_attention" for kind in layer_types)
        linear = len(layer_types) - full
    else:
        count = int(text["num_hidden_layers"])
        full = count // int(text.get("full_attention_interval", 4))
        linear = count - full
    config.pop(LEGACY_KEY, None)
    config[KEY] = {
        "version": 1,
        "mode": mode,
        "full_attention_layers": full,
        "gated_delta_net_layers": linear,
        "gated_delta_net": "unchanged causal recurrence",
        "head": "marker",
    }
    pending = path.with_name("config.json.attention-pending")
    pending.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def install_export_hook(mode: str) -> None:
    """Install a synchronous XTuner export hook that writes ``sage_decision_attention``."""
    checked(mode)
    from xtuner.v1.train.trainer import Trainer

    if getattr(Trainer, "_sage_attention_policy_installed", False):
        return
    native = Trainer._finalize_hf_save

    def finalize(self, finalized_hf_path, step, epoch, delete_hf_dirs):
        native(self, finalized_hf_path, step, epoch, delete_hf_dirs)
        if self.rank == 0:
            save_attention_policy(finalized_hf_path, mode)

    Trainer._finalize_hf_save = finalize
    Trainer._sage_attention_policy_installed = True
