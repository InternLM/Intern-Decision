<h1 align="center">Intern-Decision</h1>

<p align="center">
  <a href="https://huggingface.co/spaces/internlm/intern-decision"><strong>🎮 Demo</strong></a>
  &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2610.22131"><strong>📄 Technical Report (v1.0)</strong></a>
  &nbsp; · &nbsp;
  <a href="https://huggingface.co/collections/internlm/intern-decision"><strong>🤗 Model Weights (v1.0)</strong></a>
  &nbsp; · &nbsp;
  <a href="https://huggingface.co/collections/internlm/sage-decision-15"><strong>🤗 Model Weights (v1.5)</strong></a>
</p>

<p align="center">
  <a href="README_zh-CN.md">简体中文</a> ·
  <a href="docs/DATA.md">Data interface</a> ·
  <a href="docs/EVALUATION.md">Reproduce evaluations</a>
</p>

**Sage-Decision-1.5** (v1.5, `0.8B / 2B / 4B / 9B / 27B`) and **Intern-Decision** (v1.0, `0.8B / 2B / 4B`) are multimodal native structured decision models built on Qwen3.5 / Qwen3.8. Given a shared `state`, optional `images`, and a schema of typed questions (`choice`, `score`, `noul`), the model returns calibrated probability distributions for all fields in a single forward pass without free-form text generation.

Compared with v1.0, **Sage-Decision-1.5** upgrades the full-attention layers to **non-causal (bidirectional) attention** while retaining causal Gated DeltaNet recurrence, expands the single-token answer codebook to **1,203 options** without resizing embeddings, extends the family up to **9B and 27B**, and evolves through a **multi-agent collaborative Recursive Self-Improvement (RSI)** training loop. This repository provides training, native Hugging Face and XTuner inference backends (automatically supporting both v1.0 causal and v1.5 hybrid non-causal checkpoints), benchmark scoring, temperature calibration, and a browser demo.

<h2 align="center">🎬 Demonstrations</h2>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <p align="center"><strong>🚗 Autonomous Driving Planning (NAVSIM 2.0)</strong></p>
      <img src="assets/demos/NAVSIM-2.0.gif" width="420" alt="NAVSIM 2.0 Autonomous Driving Planning" />
    </td>
    <td align="center" width="50%">
      <p align="center"><strong>🦾 Embodied Bimanual Control (ALOHA 14-DoF)</strong></p>
      <img src="assets/demos/ALOHA-Bimanual.gif" width="420" alt="ALOHA 14-DoF Bimanual Handover" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <p align="center"><strong>🧪 Wet-Lab Chemistry Interlock (Iodine Clock)</strong></p>
      <img src="assets/demos/Iodine-Clock.gif" width="420" alt="Iodine Clock Reaction Visual Interlock" />
    </td>
    <td align="center" width="50%">
      <p align="center"><strong>📚 Scientific Literature Reranking (PubMedQA)</strong></p>
      <img src="assets/demos/Literature-Rerank.gif" width="420" alt="Scientific Literature Reranking" />
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <p align="center"><strong>🎮 Real-Time 3D Control (Temple Run 2)</strong></p>
      <img src="assets/demos/Temple-Run-2.gif" width="420" alt="Temple Run 2 Real-Time 3D Control" />
    </td>
  </tr>
</table>

## Community Projects

Applications and demos built by the Intern-Decision community:

- [Intern-Decision-4B Demo](https://huggingface.co/spaces/hugging-apps/internlm-intern-decision-4b) — A Gradio demo by Hugging Apps.
- [Abstract Master](https://abstract-master.vercel.app/) — A community application built with Intern-Decision.

Have a project to share? Submit a pull request to add it here.

## Method

Sage-Decision-1.5 performs structured candidate scoring in a single forward pass:

- **Masked decision skeleton & 1,203-symbol codebook**: Each request maps every
  question's options in order to deterministic single-token answer symbols
  (`A`–`Z`, `a`–`z`, `0`–`9`, extended with 1,141 existing single-token CJK
  symbols up to 1,203 options without resizing the vocabulary). The assistant
  input contains a complete JSON skeleton with one `<decision>` token per field;
  ground-truth symbols appear only in labels, never in the prompt.
- **Hybrid non-causal full-attention**: Full-attention layers run bidirectional
  (non-causal) attention across the entire request so every field and candidate
  attends jointly to all state, visual evidence, and sibling placeholders, while
  Gated DeltaNet linear-attention layers retain their standard causal recurrence.
  This policy is persisted in `config.json` under `sage_decision_attention`
  (`mode: "noncausal_full_attention"`), and logits are read at the position
  immediately **before** each `<decision>` placeholder.
- **Candidate probability calibration**: Training computes cross-entropy over
  the vocabulary; inference restricts logits to each field's allowed candidate
  symbols, takes a softmax, applies checkpoint-specific global temperature
  scaling (`softmax(log(p) / T)`), and maps symbols back to typed JSON answers.
- **Multi-agent collaborative RSI**: Models iterate through a closed loop of
  targeted weakness diagnosis & data synthesis, independent cross-agent
  verification & held-out deduplication, and full text+vision promotion gating.

## Results

Evaluated under identical prompts and official scorers on **Public Decision
Index 0.3** (37 public benchmarks across 5 areas, 110,087 requests) and **Public
Vision Decision Index 0.3** (11 public multimodal benchmarks, 12,210 requests).
**Sage-Decision-1.5** delivers large gains over v1.0 across every matched size
and surpasses frontier commercial decision models starting from 4B, with 9B and
27B reaching **70.60 / 76.24** and **73.76 / 79.35**.

### Public Decision Index 0.3 & Public Vision Decision Index 0.3

| Model | Public Decision Index 0.3 ↑ | Public Vision Decision Index 0.3 ↑ | Knowledge | Language | Retrieval | Tools | Arts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna (Decisions) | 47.34 | 59.89 | 31.34 | 51.06 | 49.37 | 68.05 | 37.13 |
| Microsoft Decision 1.1 | 60.78 | 68.71 | 50.32 | 63.51 | 65.28 | 75.90 | 44.07 |
| Gemini Decision 1 | 60.82 | 73.34 | 51.06 | 63.50 | 65.93 | 75.87 | 41.37 |
| Jev 1.14 | 60.70 | 74.08 | 57.12 | 61.18 | 63.53 | 73.78 | 39.16 |
| Intern-Decision-0.8B (v1.0) | 8.45 | 38.82 | 6.87 | 9.92 | 1.56 | 16.67 | 7.48 |
| Intern-Decision-2B (v1.0) | 14.99 | 53.40 | 11.50 | 18.98 | 10.81 | 19.33 | 14.17 |
| Intern-Decision-4B (v1.0) | 25.48 | 61.83 | 22.94 | 36.29 | 11.43 | 28.15 | 27.35 |
| Sage-Decision-1.5-0.8B | 50.82 | 58.71 | 26.50 | 53.51 | 66.14 | 71.82 | 37.64 |
| Sage-Decision-1.5-2B | 59.18 | 68.62 | 35.42 | 61.96 | 69.75 | 82.26 | 50.05 |
| Sage-Decision-1.5-4B | 68.63 | 75.61 | 51.59 | 71.58 | 74.28 | 88.20 | 58.00 |
| **Sage-Decision-1.5-9B** | **70.60** | **76.24** | **55.79** | **73.39** | **75.26** | **88.29** | **60.04** |
| **Sage-Decision-1.5-27B** | **73.76** | **79.35** | **62.99** | **76.03** | **76.14** | **89.01** | **63.11** |

### Probability calibration

Each checkpoint's global temperature `T` is fitted by NLL minimization on a 20%
source-group split across 35 Public Decision Index 0.3 benchmarks and evaluated
on the remaining 80% split (87,334 requests), with Top-10 ranking checks on
`ToolRet` and `BRIGHT`.

| Model | Default `T` | Held-Out Acc | Raw ECE ↓ | Calibrated ECE ↓ | Raw NLL ↓ | Calibrated NLL ↓ | Retrieval Top-10 Preserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sage-Decision-1.5-0.8B | 1.153619 | 66.17% | 4.36% | 1.36% | 0.8819 | 0.8750 | 100% (0 changed) |
| Sage-Decision-1.5-2B | 1.178300 | 72.44% | 4.05% | 1.39% | 0.7557 | 0.7462 | 100% (0 changed) |
| Sage-Decision-1.5-4B | 1.125386 | 79.84% | 1.88% | 1.21% | 0.5789 | 0.5753 | 100% (0 changed) |
| **Sage-Decision-1.5-9B** | **1.139244** | **81.48%** | **1.66%** | **0.61%** | **0.5304** | **0.5266** | **100% (0 changed)** |
| **Sage-Decision-1.5-27B** | **1.134724** | **83.67%** | **1.22%** | **0.94%** | **0.4728** | **0.4691** | **100% (0 changed)** |

## Installation

Use Linux, Python 3.12, and CUDA for the trained backends. Run commands from
this repository root. Keep HF, XTuner, and LMDeploy in separate virtual
environments. HF and XTuner use local HF checkpoint directories including
weights, processor, tokenizer, chat template, `<decision>` token, and
`sage_decision_attention` policy metadata in `config.json`.

LMDeploy accepts either a Hugging Face model ID or a local HF checkpoint
directory containing the same files. To use local weights, replace
`internlm/Intern-Decision-4B` in the [LMDeploy serving command](#lmdeploy-serving)
with `/path/to/Intern-Decision-4B`. Keep `--model-name Intern-Decision-4B`
so the API request examples use the same model name.

### Native Hugging Face inference

```bash
python3.12 -m venv .venv-hf
source .venv-hf/bin/activate
python -m pip install -r requirements-inference.txt -r requirements-eval.txt
```

This backend loads `Qwen3_5ForConditionalGeneration` directly (`torch==2.9.1`,
`torchvision==0.24.1`, `transformers==5.14.1`), automatically applies the
checkpoint's `sage_decision_attention` non-causal full-attention policy, and
requires no XTuner import or compatibility patch. Do not put `runtime/xtuner`
on its `PYTHONPATH`. Installing `flash-linear-attention` and `causal-conv1d` on
CUDA GPUs enables fused Gated DeltaNet kernels (otherwise Transformers falls
back to its exact PyTorch reference implementation).

### XTuner training and inference (v1.0)

Model execution for v1.0 uses XTuner with the supplied runtime adaptations. The
upstream source revision is pinned; no third-party source or datasets are
vendored into this publication folder.

```bash
python3.12 -m venv .venv-xtuner
source .venv-xtuner/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-xtuner.txt -r requirements-eval.txt
mkdir -p third_party
git clone https://github.com/InternLM/xtuner.git third_party/xtuner
git -C third_party/xtuner checkout fb51baebdf91b03bd39255c4427edac9aca82865
python -m pip install --no-deps -e third_party/xtuner
# Install a flash-attn 2.8.3 wheel/build matching your Torch/CUDA toolchain.
python -m pip install flash-attn==2.8.3 --no-build-isolation
export XTUNER_PATH="$PWD/third_party/xtuner"
```

The explicit dependency override preserves Transformers 4.57.0 for this
XTuner path. `runtime/xtuner/sitecustomize.py` supplies the tested Torch 2.6
compatibility hooks; launchers enable it only for XTuner. CUDA development
tools may be needed by optional extensions. The HF environment remains
independent. Different kernels and BF16 rounding can produce probability
differences between backends; do not claim bitwise backend equivalence.

### XTuner training and inference (v1.5)

Sage-Decision-1.5 training and XTuner inference use a separate environment
(`requirements-xtuner-v1.5.txt`) with PyTorch 2.9.1 (CUDA 12.8), Transformers
5.2+, FlashAttention, and XTuner:

```bash
python3.12 -m venv .venv-xtuner-v15
source .venv-xtuner-v15/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-xtuner-v1.5.txt -r requirements-eval.txt
mkdir -p third_party
git clone https://github.com/InternLM/xtuner.git third_party/xtuner
python -m pip install --no-deps -e third_party/xtuner
# Install FlashAttention-3 (or flash-attn) and causal-conv1d matching your Torch/CUDA toolchain.
python -m pip install causal-conv1d --no-build-isolation
export XTUNER_PATH="$PWD/third_party/xtuner"
```

### LMDeploy

Install [LMDeploy](https://github.com/InternLM/lmdeploy) from its `main` branch
in a separate environment:

```bash
python3.12 -m venv .venv-lmdeploy
source .venv-lmdeploy/bin/activate
DISABLE_TURBOMIND=1 python -m pip install \
    "git+https://github.com/InternLM/lmdeploy.git@main"
```

Intern-Decision serving uses the PyTorch backend. See the
[LMDeploy installation guide](https://github.com/InternLM/lmdeploy/blob/main/docs/en/get_started/installation.md#install-from-source)
for system requirements.

## Inference

For HF and XTuner, create a request JSON using [docs/DATA.md](docs/DATA.md).
Their shared settings are `MODEL_PATH` (only if the matching processor is
stored separately), `MEDIA_ROOT` (the base directory for CLI image paths),
and `CALIBRATION_PATH` (a checkpoint-specific calibration JSON file).
Without a calibration file, temperature is 1.0. Do not reuse a temperature
from another checkpoint or treat a sampling temperature as calibration.

### Hugging Face (HF)

Activate the HF environment and run inference:

```bash
source .venv-hf/bin/activate
export MODEL_CHECKPOINT=/path/to/checkpoint
python -m src.inference --backend hf --input /path/to/request.json
```

HF supports `device`, `dtype`, and `attn_implementation` settings in
`configs/inference/default.json`.

### XTuner

Activate the XTuner environment and explicitly enable its runtime.
This backend uses CUDA/BF16:

```bash
source .venv-xtuner/bin/activate
export MODEL_CHECKPOINT=/path/to/checkpoint
export PYTHONPATH="$PWD/runtime/xtuner:$PWD:$XTUNER_PATH"
export XTUNER_HF_IMPL=1 XTUNER_USE_FA3=0
python -m src.inference --backend xtuner --input /path/to/request.json
```

### LMDeploy serving

From this repository root in a new terminal, activate the LMDeploy environment
and start a single-GPU BF16 server for Intern-Decision-4B:

```bash
source .venv-lmdeploy/bin/activate
lmdeploy serve api_server \
    internlm/Intern-Decision-4B \
    --backend pytorch \
    --task intern-decision \
    --model-name Intern-Decision-4B \
    --dtype bfloat16 \
    --tp 1 \
    --server-name 127.0.0.1 \
    --server-port 23333
```

Keep `--task intern-decision`: it enables the dedicated decision service.
Decision requests score the input and return calibrated answers without
generating tokens.

Request format reference:

```bash
curl http://127.0.0.1:23333/v1/decisions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Intern-Decision-4B",
        "input": "The customer was charged twice.",
        "questions": [
            {
                "type": "predicate",
                "name": "duplicate_charge",
                "instructions": "Was the customer charged more than once?"
            }
        ]
    }'
```

For Intern-Decision-0.8B or Intern-Decision-2B, replace the checkpoint ID,
`--model-name`, and request `model` accordingly. LMDeploy resolves calibration
automatically for the official checkpoints. Use `--decision-temperature` with
a finite positive value to override it. The `CALIBRATION_PATH` setting above
applies to native HF/XTuner inference.

For local checkpoints, LMDeploy reads `DEFAULT_TEMPERATURE` from `inference.py`,
falling back to a recognized official checkpoint directory name. If neither
provides a valid calibration temperature, set `--decision-temperature` explicitly.

LMDeploy also exposes `/v1/systemone` for the Systemone format (`state`, a
`questions` object, and optional image `assets`). See the
[LMDeploy Intern-Decision documentation](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/intern_decision.md#http)
for protocol details and image examples.

## Training on your own data

Supply an already prepared JSONL file matching the documented contract.
The loader does not perform dataset construction, relabeling, split generation,
or format conversion. Review your records and splits before training.

```bash
export MODEL_PATH=/path/to/base-qwen35-instruction-checkpoint
export DATA_PATH=/path/to/your/train.jsonl
export MEDIA_ROOT=/path/to/your/media  # omit for text-only data
export WORK_DIR="$PWD/outputs/train-001"  # must not exist
export NPROC_PER_NODE=4
bash scripts/train.sh
```

`configs/training/qwen35.py` reads architecture dimensions from the base
checkpoint and supports the 0.8B, 2B, 4B and 9B dense Qwen3.5 variants (v1.0
causal training). For **v1.5** training (0.8B, 2B, 4B, 9B, and 27B dense
Qwen3.5 / Qwen3.8 with `noncausal_full_attention`, 1,203-symbol codebook, and
automatic `sage_decision_attention` export to `config.json`), use
`configs/training/qwen35_v15.py` in `.venv-xtuner-v15`:

```bash
export TRAIN_CONFIG=configs/training/qwen35_v15.py
export ATTENTION_MODE=noncausal_full_attention
bash scripts/train.sh
```
The launcher records the user-selected configuration and hashes, performs
training on user-supplied records, and saves only the final HF checkpoint. It does not automatically
resume a prior run. Runtime tokenization rejects invalid/overlength rows.
`training-config.json` is separate from the HF checkpoint's `config.json`.

Verify the saved weights and initial per-rank load audits:

```bash
python -m scripts.verify_checkpoint --base "$MODEL_PATH" \
  --checkpoint /path/to/final/hf-checkpoint \
  --audit-dir "$WORK_DIR/weight-audit" --ranks 4 \
  --output "$WORK_DIR/checkpoint-verification.json"
```

## Evaluation: seven suites

Install the pinned Jevbench scoring package via `requirements-eval.txt`.
The exact evaluation records are bundled under `benchmarks/accuracy-v1/`.
Follow [docs/EVALUATION.md](docs/EVALUATION.md) to verify them and reproduce both
tables. No dataset conversion scripts are needed.

| Suite | Rows | Decisions |
|---|---:|---:|
| Jevbench Easy / Original / Hard | 48 / 72 / 111 | 48 / 72 / 111 |
| AG News | 7,600 | 7,600 |
| ToolACE | 310 | 310 |
| Typed Decision | 400 | 2,000 |
| WildJailBreak | 2,210 | 2,210 |

```bash
python -m src.eval.verify_bundle
python -m src.eval.jev --backend hf --checkpoint "$MODEL_CHECKPOINT" \
  --suite --output outputs/eval-t1
```

Use `--backend xtuner` in the XTuner environment for the reported scoring
backend. `--public-only` runs the three public Jevbench suites without requiring
the other datasets. The default paths use the bundled records; `--test-root`,
`EVAL_DATA_ROOT` and `JEVBENCH_DATA_ROOT` can override them for separate experiments.

Outputs include raw candidate probabilities, correct/total counts, accuracy,
ECE, Brier, hard TVD, input hashes, and checkpoint hashes. Hard TVD is evaluated
only on the 10 public items with `gold_probs`. Gold labels and distributions
never enter the model prompt. For multiple processes, use `--worker R --workers N`
on distinct GPUs, then the same command with `--merge --workers N` after all
workers succeed. Merge validates prediction identity, coverage, hashes,
temperature, and backend.

## Selecting temperature

For the released models, first use the hash-verified presets described in
[docs/EVALUATION.md](docs/EVALUATION.md). The following is for your own models.

Fit one positive scalar per checkpoint by **NLL on calibration data only**.
Supply your own disjoint records with `validation_role` set to `calibration`
or `selection`; private calibration and validation split details are not disclosed.
Keep calibration and validation disjoint from training and benchmark tests.

```bash
python -m src.eval.collect --backend hf --checkpoint "$MODEL_CHECKPOINT" \
  --data /path/to/your/validation.jsonl --output outputs/validation-predictions.jsonl
python -m src.eval.fit --checkpoint "$MODEL_CHECKPOINT" \
  --predictions outputs/validation-predictions.jsonl --output outputs/calibration
python -m src.eval.replay --checkpoint "$MODEL_CHECKPOINT" \
  --baseline outputs/eval-t1 --calibration outputs/calibration/calibration.json \
  --output outputs/eval-calibrated
export CALIBRATION_PATH="$PWD/outputs/calibration/calibration.json"
```

Again, use XTuner collection for an XTuner evaluation. Optional flags
`--expected-fit-rows` and `--expected-validation-rows` validate counts you
specify for your own data. The optimizer bisects the convex NLL derivative in inverse
temperature over T ∈ [0.01, 100] and saves the search curve and separate
validation scores. The artifact is fixed before benchmark replay.

Replay applies `softmax(log(p) / T)` to saved candidate probabilities and
checks **zero changed decisions**. It writes before/after metrics and
`verification.json`. It does not optimize benchmark ECE or select checkpoints.
NLL-optimal temperature need not minimize ECE on another dataset. Calibration
artifacts are bound to checkpoint metadata hashes; regenerate one after
changing weights. If relocating a checkpoint, update its artifact's
`checkpoint` path only after checking all stored file hashes.

## Browser demo and HTTP API

This section describes this repository's HF/XTuner demo and HTTP service.
For LMDeploy deployment and its request formats, see [LMDeploy serving](#lmdeploy-serving).

```bash
export MODEL_CHECKPOINT=/path/to/checkpoint
export INFERENCE_BACKEND=hf  # or xtuner in its separate environment
bash scripts/demo.sh
```

Open <http://127.0.0.1:7860>. The demo supports typed questions, multiple
image uploads, probabilities, and calibrated confidence. API endpoints:
`POST /v1/decisions` (alias `/v1/jev`), `GET /health`, and interactive `/docs`.
HTTP accepts uploaded image bytes, not server file paths or remote URLs.
Uploads are temporary and removed after inference. CLI local paths are for
trusted callers. Default serving is loopback, with no request-content logging.
Add authentication and request-size limits before exposing it publicly.

An optional external thinking handoff is disabled by default. To enable it,
configure your own model in the inference config and provide `LLM_BASE_URL`
and `LLM_API_KEY` through the environment. Only explicitly enabled requests
can send evidence to that provider; handoff outputs are not calibrated local
probabilities and are not used in the reported evaluations.

## Checks and layout

```bash
python -m unittest tests.check_inference tests.check_image_uploads tests.test_release
python -m tests.check_temperature
```

These CPU checks use synthetic fixtures and mocked models; they do not launch
training, claim checkpoint quality, or replace GPU validation of a new runtime.
In the XTuner environment, with `MODEL_PATH` pointing to a local base processor
and the XTuner `PYTHONPATH` above, run `python -m tests.check_training_runtime`
for CPU checks of causal label alignment, packing, image tokens and convolution
output/gradient parity. It creates synthetic media temporarily and loads no model weights.

```text
configs/         Portable inference and training configuration
src/inputs/      Runtime schema, tokenization and collation only
src/model/       Qwen architecture and frozen-vision training adaptations
src/inference/   Native HF and XTuner engines, temperature scaling
src/eval/        Scoring, calibration collection/fitting and replay
src/service/     HTTP endpoint and browser demo
runtime/xtuner/  Explicit XTuner compatibility environment
scripts/         Training launcher and checkpoint verification
tests/           Synthetic CPU regression checks
docs/DATA.md     Expected user-supplied input format
```

Third-party dependencies retain their own licenses: Qwen model terms apply to
weights; XTuner is Apache-2.0; Jevbench is MIT. Neither weights nor third-party
repositories are redistributed in this folder.

## Citation

If you find Intern-Decision useful, please cite our technical report:

```bibtex
@article{zhu2026intern,
  title={Intern-Decision: Efficient Multimodal Decision Making with Autoregressive Masked Language Modeling},
  author={Zhu, Tong and Xu, Zhe and He, Zefeng and Chai, Yunkai and Hu, Xuyang and Zheng, Dehong and Luo, Yun and Li, Yafu and Zhang, Qi and Cheng, Yu},
  journal={arXiv preprint arXiv:2610.22131},
  year={2026}
}
```
