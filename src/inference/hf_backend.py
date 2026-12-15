"""Native Transformers masked inference; no XTuner imports or runtime patches."""

import copy
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen2VLImageProcessor, Qwen3_5ForConditionalGeneration

from src.inputs.schema import CODEBOOK_CAPACITY, DECISION_TOKEN, build_codebook, compile_row
from src.model.attention_policy import apply_hf_attention_policy


class _PilImageProcessorAdapter:
    """Minimal PIL-backed image processor fallback when torchvision is unavailable."""

    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token = getattr(tokenizer, "image_token", None) or "<|image_pad|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def __call__(self, text, images, return_tensors="pt", padding=False):
        img_inputs = self.image_processor(images=images, return_tensors=return_tensors)
        merge_length = self.image_processor.merge_size**2
        # Expand each original placeholder once, without matching inserted image tokens.
        parts = text[0].split(self.image_token)
        grids = img_inputs["image_grid_thw"]
        if len(parts) - 1 != len(grids):
            raise ValueError(f"Found {len(parts) - 1} image placeholders for {len(grids)} images")
        chunks = [parts[0]]
        for grid, suffix in zip(grids, parts[1:]):
            num_tokens = int(grid.prod().item()) // merge_length
            chunks.extend((self.image_token * num_tokens, suffix))
        rendered = "".join(chunks)
        batch = self.tokenizer(rendered, add_special_tokens=False, return_tensors=return_tensors)
        batch["mm_token_type_ids"] = (batch["input_ids"] == self.image_token_id).int()
        batch.update(img_inputs)
        return batch


class HFBackend:
    def __init__(
        self,
        checkpoint,
        processor_path=None,
        media_root="",
        max_length=32768,
        max_pixels=None,
        device="cuda",
        dtype="bfloat16",
        attn_implementation="sdpa",
        capacity=CODEBOOK_CAPACITY,
        **kwargs,
    ):
        self.checkpoint = str(Path(checkpoint).resolve())
        self.media_root = Path(media_root or ".").resolve()
        self.max_length = int(max_length)
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, local_files_only=True)
        marker_id = self.tokenizer.convert_tokens_to_ids(DECISION_TOKEN)
        if marker_id is None or marker_id == self.tokenizer.unk_token_id:
            raise ValueError("Checkpoint must include its trained <decision> marker token")
        self.marker_id = int(marker_id)
        self.symbols, self.code_ids = build_codebook(self.tokenizer, int(capacity))
        self.symbol_to_id = dict(zip(self.symbols, self.code_ids))

        self._processor_path = str(Path(processor_path).resolve()) if processor_path else self.checkpoint
        self._max_pixels = int(max_pixels) if max_pixels is not None else None
        self.processor = None

        self.model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                self.checkpoint,
                dtype=getattr(torch, dtype),
                local_files_only=True,
                attn_implementation=attn_implementation,
            )
            .to(self.device)
            .eval()
        )
        if self.marker_id >= self.model.get_input_embeddings().weight.shape[0]:
            raise ValueError("Decision marker exceeds checkpoint vocabulary")
        self.attention_mode, self.noncausal_layers = apply_hf_attention_policy(self.model, self.checkpoint)

    def _get_processor(self):
        if self.processor is None:
            try:
                processor = AutoProcessor.from_pretrained(self._processor_path, local_files_only=True)
                processor.tokenizer = self.tokenizer
            except ImportError:
                image_processor = Qwen2VLImageProcessor.from_pretrained(self._processor_path, local_files_only=True)
                processor = _PilImageProcessorAdapter(image_processor, self.tokenizer)
            if self._max_pixels is not None and hasattr(processor, "image_processor"):
                image_processor = processor.image_processor
                if hasattr(image_processor, "size") and isinstance(image_processor.size, dict):
                    image_processor.size = dict(image_processor.size, longest_edge=self._max_pixels)
                if hasattr(image_processor, "max_pixels"):
                    image_processor.max_pixels = self._max_pixels
            self.processor = processor
        return self.processor

    def encode(self, row):
        compiled = compile_row(row, include_targets=False, answer_symbols=self.symbols)
        messages = copy.deepcopy(compiled.messages)
        images = []
        if row.get("images"):
            content = messages[1]["content"]
            converted = []
            for part in content:
                if part["type"] == "image_url":
                    path = Path(part["image_url"]["url"])
                    path = path if path.is_absolute() else self.media_root / path
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                    converted.append({"type": "image"})
                else:
                    converted.append(part)
            messages[1]["content"] = converted
        # Keep the empty think block and complete assistant skeleton used in training.
        processor = self._get_processor() if images else None
        template = processor if images else self.tokenizer
        text = template.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
            add_vision_id=True,
        )
        if images:
            batch = processor(text=[text], images=images, return_tensors="pt", padding=False)
        else:
            batch = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        length = batch["input_ids"].shape[-1]
        if length > self.max_length:
            raise ValueError(f"Example has {length} tokens, above {self.max_length}; truncation is forbidden")
        positions = (batch["input_ids"][0] == self.marker_id).nonzero().flatten() - 1
        if len(positions) != len(compiled.fields) or (positions < 0).any():
            raise ValueError("Decision marker count or position mismatch")
        return compiled, batch, positions

    @torch.inference_mode()
    def score(self, row):
        compiled, batch, positions = self.encode(row)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        batch = batch.to(self.device)
        # Native HF slices hidden states before the LM head, avoiding L x V logits.
        output = self.model(**batch, use_cache=False, logits_to_keep=positions.to(self.device)).logits[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return compiled, output, batch["input_ids"].shape[-1], (time.perf_counter() - start) * 1000
