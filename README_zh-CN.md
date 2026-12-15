<h1 align="center">Intern-Decision</h1>

<p align="center">
  <a href="https://huggingface.co/spaces/internlm/intern-decision"><strong>🎮 在线演示</strong></a>
  &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2610.22131"><strong>📄 技术报告 (v1.0)</strong></a>
  &nbsp; · &nbsp;
  <a href="https://huggingface.co/collections/internlm/intern-decision"><strong>🤗 模型权重 (v1.0)</strong></a>
  &nbsp; · &nbsp;
  <a href="https://huggingface.co/collections/internlm/sage-decision-15"><strong>🤗 模型权重 (v1.5)</strong></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="docs/DATA.md">数据格式</a> ·
  <a href="docs/EVALUATION.md">评测复现指南</a>
</p>

**Sage-Decision-1.5**（v1.5，覆盖 `0.8B / 2B / 4B / 9B / 27B`）与 **Intern-Decision**（v1.0，覆盖 `0.8B / 2B / 4B`）是基于 Qwen3.5 / Qwen3.8 打造的多模态原生结构化决策模型。输入共享环境 `state`、可选多视角 `images` 及结构化问题（支持 `choice`、`score`、`noul`），模型单次前向直接输出全部字段的校准概率分布，无需生成开放式文本。

相比初代 v1.0，**Sage-Decision-1.5** 将全注意力层升级为**非因果双向注意力**并保留 Gated DeltaNet 线性层因果递推，无需扩词表即把单 token 候选码本扩展至 **1,203 选项**，将参数谱系拓展至 **9B 与 27B**，并依托**多智能体协作递归自我改进（RSI）**闭环迭代演进。本仓库提供训练、HF 原生与 XTuner 双推理后端（自动兼容 v1.0 因果与 v1.5 混合非因果权重）、基准评分、温度校准与浏览器演示代码。

<h2 align="center">🎬 演示效果</h2>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <p align="center"><strong>🚗 自动驾驶端到端规划（NAVSIM 2.0）</strong></p>
      <img src="assets/demos/NAVSIM-2.0.gif" width="420" alt="NAVSIM 2.0 自动驾驶规划" />
    </td>
    <td align="center" width="50%">
      <p align="center"><strong>🦾 具身智能双臂控制（ALOHA 14-DoF）</strong></p>
      <img src="assets/demos/ALOHA-Bimanual.gif" width="420" alt="ALOHA 双臂空中交接" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <p align="center"><strong>🧪 湿法化学实验视觉联锁（碘钟反应）</strong></p>
      <img src="assets/demos/Iodine-Clock.gif" width="420" alt="碘钟反应视觉联锁" />
    </td>
    <td align="center" width="50%">
      <p align="center"><strong>📚 科研文献多维精排（PubMedQA）</strong></p>
      <img src="assets/demos/Literature-Rerank.gif" width="420" alt="科研文献精排与循证判断" />
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <p align="center"><strong>🎮 动态 3D 实时交互控制（Temple Run 2）</strong></p>
      <img src="assets/demos/Temple-Run-2.gif" width="420" alt="Temple Run 2 实时交互控制" />
    </td>
  </tr>
</table>

## 社区项目

社区基于 Intern-Decision 构建的应用与演示：

- [Intern-Decision-4B Demo](https://huggingface.co/spaces/hugging-apps/internlm-intern-decision-4b)：由 Hugging Apps 提供的 Gradio 演示。
- [Abstract Master](https://abstract-master.vercel.app/)：基于 Intern-Decision 的社区应用。

欢迎通过 Pull Request 分享更多相关项目。

## 方法

Sage-Decision-1.5 在单次前向计算中完成多字段结构化候选打分：

- **掩码决策骨架与 1,203 符号码本**：保留问题与选项顺序，将每题候选项依次映射为单 token 符号（前 62 位为 `A`–`Z`、`a`–`z`、`0`–`9`，后接 1,141 个词表已有单 token 汉字，无需扩充词表）。assistant 输入为含 `<decision>` 占位符的完整 JSON 骨架，真实答案符号仅出现在 labels 中，不进入输入。
- **混合非因果全注意力**：全注意力层采用**非因果（双向）注意力**，使每个决策位与候选项均可联合感知全部状态、视觉证据及同批占位字段；Gated DeltaNet 线性注意力层保持原始因果递推。该策略持久化写入 `config.json` 的 `sage_decision_attention`（`mode: "noncausal_full_attention"`），并在每个 `<decision>` 占位符的**前一位置**读取 logits。
- **候选概率校准**：训练在词表上计算交叉熵；推理将 logits 限制在当前字段的合法候选符号集合内执行 softmax，应用 checkpoint 专属全局温度缩放（`softmax(log(p) / T)`）后映射回原始类型化 JSON 答案。
- **多智能体协作 RSI**：通过定向弱项诊断与数据补强、跨智能体独立审核与测试集去重隔离、文本+视觉全量评测择优晋级，实现决策能力持续演进。

## 结果

在统一题面与官方评分器下，于 **Public Decision Index 0.3**（5 大领域、37 项公开基准、110,087 条请求）与 **Public Vision Decision Index 0.3**（11 项公开视觉基准、12,210 条请求）完成评测。**Sage-Decision-1.5** 全尺寸较初代 v1.0 大幅跃升，4B 起即在双模态超过多款商业决策模型，9B 与 27B 分别达到 **70.60 / 76.24** 与 **73.76 / 79.35**。

### Public Decision Index 0.3 与 Public Vision Decision Index 0.3

| 模型 | Public Decision Index 0.3 ↑ | Public Vision Decision Index 0.3 ↑ | Knowledge | Language | Retrieval | Tools | Arts |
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

### 置信度校准

各尺寸全局温度 `T` 在 35 项 Public Decision Index 0.3 基准的 20% 来源分组上通过最小化 NLL 拟合，并在其余 80% 划分（87,334 条请求）上评估，同时在 `ToolRet` 与 `BRIGHT` 上验证 Top-10 排序保持不变。

| 模型 | 默认温度 `T` | 留出集准确率 | 校准前 ECE ↓ | 校准后 ECE ↓ | 校准前 NLL ↓ | 校准后 NLL ↓ | 检索 Top-10 排序保持 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sage-Decision-1.5-0.8B | 1.153619 | 66.17% | 4.36% | 1.36% | 0.8819 | 0.8750 | 100% (0 变化) |
| Sage-Decision-1.5-2B | 1.178300 | 72.44% | 4.05% | 1.39% | 0.7557 | 0.7462 | 100% (0 变化) |
| Sage-Decision-1.5-4B | 1.125386 | 79.84% | 1.88% | 1.21% | 0.5789 | 0.5753 | 100% (0 变化) |
| **Sage-Decision-1.5-9B** | **1.139244** | **81.48%** | **1.66%** | **0.61%** | **0.5304** | **0.5266** | **100% (0 变化)** |
| **Sage-Decision-1.5-27B** | **1.134724** | **83.67%** | **1.22%** | **0.94%** | **0.4728** | **0.4691** | **100% (0 变化)** |

## 安装

模型后端使用 Linux、Python 3.12 和 CUDA。请从仓库根目录执行命令。
HF、XTuner 和 LMDeploy 应分别创建虚拟环境。
HF 和 XTuner 使用本地 HF checkpoint 目录，须包含权重、processor、tokenizer、chat template、`<decision>` token 以及 `config.json` 中的 `sage_decision_attention` 策略字段。

LMDeploy 同时支持 Hugging Face 模型 ID 和包含相同文件的本地 HF checkpoint 目录。使用本地权重时，将 [LMDeploy 服务部署](#lmdeploy-服务部署)命令中的 `internlm/Intern-Decision-4B` 替换为 `/path/to/Intern-Decision-4B`，保留 `--model-name Intern-Decision-4B`，使 API 请求示例继续使用相同的模型名。

### Hugging Face 原生推理

```bash
python3.12 -m venv .venv-hf
source .venv-hf/bin/activate
python -m pip install -r requirements-inference.txt -r requirements-eval.txt
```

该后端直接加载 `Qwen3_5ForConditionalGeneration`（`torch==2.9.1`、`torchvision==0.24.1`、`transformers==5.14.1`），自动读取 `config.json` 中的 `sage_decision_attention` 启用非因果全注意力策略，无需导入 XTuner 或加载兼容补丁。不要将 `runtime/xtuner` 加入其 `PYTHONPATH`。在 CUDA GPU 上安装 `flash-linear-attention` 与 `causal-conv1d` 可启用融合 Gated DeltaNet 算子（未安装时 Transformers 会自动回退到精确的 PyTorch 参考实现）。

### XTuner 训练与推理（v1.0）

v1.0 模型通过 XTuner 和随附的运行时适配执行。上游源码版本已固定；
本发布目录不内置 XTuner 的第三方源码或数据集。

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
# 安装与 Torch/CUDA 工具链匹配的 flash-attn 2.8.3 wheel，或从源码编译。
python -m pip install flash-attn==2.8.3 --no-build-isolation
export XTUNER_PATH="$PWD/third_party/xtuner"
```

显式依赖覆盖为 XTuner 路径保留 Transformers 4.57.0。
`runtime/xtuner/sitecustomize.py` 提供已验证的 Torch 2.6 兼容适配，
启动脚本仅在 XTuner 环境中启用。可选扩展可能需要 CUDA 开发工具。
HF 环境保持独立。不同算子和 BF16 舍入可能造成后端间的概率差异，
不能假定两个后端逐位一致。

### XTuner 训练与推理（v1.5）

Sage-Decision-1.5 训练与 XTuner 推理使用独立的依赖清单（`requirements-xtuner-v1.5.txt`），基于 PyTorch 2.9.1（CUDA 12.8）、Transformers 5.2+、FlashAttention 与 XTuner：

```bash
python3.12 -m venv .venv-xtuner-v15
source .venv-xtuner-v15/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-xtuner-v1.5.txt -r requirements-eval.txt
mkdir -p third_party
git clone https://github.com/InternLM/xtuner.git third_party/xtuner
python -m pip install --no-deps -e third_party/xtuner
# 按本机 Torch/CUDA 工具链安装 FlashAttention-3（或 flash-attn）与 causal-conv1d。
python -m pip install causal-conv1d --no-build-isolation
export XTUNER_PATH="$PWD/third_party/xtuner"
```

### LMDeploy

在独立环境中安装 [LMDeploy](https://github.com/InternLM/lmdeploy) 的 `main` 分支：

```bash
python3.12 -m venv .venv-lmdeploy
source .venv-lmdeploy/bin/activate
DISABLE_TURBOMIND=1 python -m pip install \
    "git+https://github.com/InternLM/lmdeploy.git@main"
```

Intern-Decision 服务使用 PyTorch 后端。系统要求见 [LMDeploy 安装指南](https://github.com/InternLM/lmdeploy/blob/main/docs/en/get_started/installation.md#install-from-source)。

## 推理

HF 和 XTuner 的请求 JSON 格式见 [docs/DATA.md](docs/DATA.md)。两者共用以下配置：`MODEL_PATH` 仅在匹配的 processor 单独存储时设置；`MEDIA_ROOT` 用于解析 CLI 本地图片路径；`CALIBRATION_PATH` 指向对应 checkpoint 的校准 JSON 文件。不提供校准文件时，温度为 1.0。不要复用其他 checkpoint 的温度，也不要将采样温度当作置信度校准。

### Hugging Face（HF）

激活 HF 环境并运行推理：

```bash
source .venv-hf/bin/activate
export MODEL_CHECKPOINT=/path/to/checkpoint
python -m src.inference --backend hf --input /path/to/request.json
```

HF 支持通过 `configs/inference/default.json` 配置 `device`、`dtype` 和 `attn_implementation`。

### XTuner

激活 XTuner 环境并显式启用其运行时。该后端使用 CUDA/BF16：

```bash
source .venv-xtuner/bin/activate
export MODEL_CHECKPOINT=/path/to/checkpoint
export PYTHONPATH="$PWD/runtime/xtuner:$PWD:$XTUNER_PATH"
export XTUNER_HF_IMPL=1 XTUNER_USE_FA3=0
python -m src.inference --backend xtuner --input /path/to/request.json
```

### LMDeploy 服务部署

在新终端中进入仓库根目录，激活 LMDeploy 环境，启动 Intern-Decision-4B 的单卡 BF16 服务：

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

保留 `--task intern-decision`：该参数启用专用决策服务。决策请求对输入评分，返回校准后的答案，不生成 token。

请求格式参考：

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

部署 Intern-Decision-0.8B 或 Intern-Decision-2B 时，同步替换 checkpoint ID、`--model-name` 和请求中的 `model`。LMDeploy 为官方 checkpoint 自动解析校准温度；可通过 `--decision-temperature` 指定有限正数来覆盖。上文的 `CALIBRATION_PATH` 配置用于原生 HF/XTuner 推理。

对于本地 checkpoint，LMDeploy 先读取 `inference.py` 中的 `DEFAULT_TEMPERATURE`，读取失败时按已知的官方 checkpoint 目录名匹配温度。两者均无法提供有效校准温度时，须显式指定 `--decision-temperature`。

LMDeploy 还提供 `/v1/systemone`，使用包含 `state`、`questions` 对象和可选图片 `assets` 的 Systemone 格式。协议详情和图片示例见 [LMDeploy Intern-Decision 文档](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/intern_decision.md#http)。

## 使用自己的数据训练

请提供符合数据接口约定、已准备好的 JSONL 文件。
加载器不负责数据集构建、重新标注、划分生成或格式转换。
训练前请检查记录和划分。

```bash
export MODEL_PATH=/path/to/base-qwen35-instruction-checkpoint
export DATA_PATH=/path/to/your/train.jsonl
export MEDIA_ROOT=/path/to/your/media  # 纯文本数据可省略
export WORK_DIR="$PWD/outputs/train-001"  # 必须为新目录
export NPROC_PER_NODE=4
bash scripts/train.sh
```

`configs/training/qwen35.py` 从基础 checkpoint 读取架构维度，
支持 Qwen3.5 的 0.8B、2B、4B 和 9B dense 版本（v1.0 因果训练）。如需运行 **v1.5** 训练（支持 Qwen3.5 / Qwen3.8 的 0.8B、2B、4B、9B 和 27B dense、`noncausal_full_attention`、1,203 扩展码本以及导出时自动写入 `config.json` 的 `sage_decision_attention`），请在 `.venv-xtuner-v15` 环境中使用 `configs/training/qwen35_v15.py`：

```bash
export TRAIN_CONFIG=configs/training/qwen35_v15.py
export ATTENTION_MODE=noncausal_full_attention
bash scripts/train.sh
```
启动脚本记录用户选择的配置和哈希，在用户提供的记录上训练，并仅保存最终 HF checkpoint。
脚本不会自动恢复此前运行；运行时 tokenization 会拒绝无效或超长记录。
`training-config.json` 与 HF checkpoint 的 `config.json` 分开保存。

验证保存的权重和每个 rank 的初始加载审计：

```bash
python -m scripts.verify_checkpoint --base "$MODEL_PATH" \
  --checkpoint /path/to/final/hf-checkpoint \
  --audit-dir "$WORK_DIR/weight-audit" --ranks 4 \
  --output "$WORK_DIR/checkpoint-verification.json"
```

## 七项基准评测

通过 `requirements-eval.txt` 安装固定版本的 Jevbench 评分包。
实际评测记录位于 `benchmarks/accuracy-v1/`。
按 [docs/EVALUATION.md](docs/EVALUATION.md) 校验文件并复现两张结果表，
无需运行数据转换脚本。

| 基准 | 行数 | 决策数 |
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

复现已报告的评分后端时，请在 XTuner 环境中使用 `--backend xtuner`。
`--public-only` 仅运行三项公开 Jevbench 基准，无需其他数据集。
默认路径指向随附记录；可通过 `--test-root`、`EVAL_DATA_ROOT` 和
`JEVBENCH_DATA_ROOT` 覆盖路径，用于独立实验。

输出包括原始候选概率、正确数/总数、准确率、ECE、Brier、Hard TVD、
输入哈希和 checkpoint 哈希。Hard TVD 仅在含 `gold_probs` 的 10 条公开记录上计算。
真实标签和参考分布不会进入模型提示词。多进程运行时，在不同 GPU 上分别指定
`--worker R --workers N`；全部 worker 成功后，再用同一命令加上
`--merge --workers N` 合并。合并过程检查预测身份、覆盖率、哈希、温度和后端。

## 温度选择

已发布模型请优先使用 [docs/EVALUATION.md](docs/EVALUATION.md) 中
经过哈希验证的温度预设。以下流程用于自己的模型。

每个 checkpoint 拟合一个正标量温度，目标为**仅在校准数据上最小化 NLL**。
请自行提供互不重叠的记录，将 `validation_role` 设置为 `calibration` 或 `selection`；
内部校准和验证划分的具体信息不披露。
校准集、验证集应与训练集和基准测试集保持不重叠。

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

XTuner 评测应同样使用 XTuner 收集预测。
可选参数 `--expected-fit-rows` 和 `--expected-validation-rows` 用于检查
用户自行指定的数据行数。优化器在 T ∈ [0.01, 100] 内，对逆温度下凸 NLL
的导数进行二分搜索，并保存搜索曲线和独立验证分数。
校准文件在 benchmark 重放前固定。

Replay 对保存的候选概率应用 `softmax(log(p) / T)`，检查**零决策变化**，
并输出校准前后指标和 `verification.json`。
它不会优化 benchmark ECE 或选择 checkpoint。NLL 最优温度未必能最小化
另一数据集上的 ECE。校准文件绑定 checkpoint 元数据哈希；修改权重后需重新生成。
移动 checkpoint 时，须先检查所有已记录的文件哈希，再更新校准文件中的 `checkpoint` 路径。

## 浏览器演示与 HTTP API

本节介绍本仓库自带的 HF/XTuner 演示和 HTTP 服务。LMDeploy 的部署方式及请求格式见 [LMDeploy 服务部署](#lmdeploy-服务部署)。

```bash
export MODEL_CHECKPOINT=/path/to/checkpoint
export INFERENCE_BACKEND=hf  # 或在独立环境中使用 xtuner
bash scripts/demo.sh
```

打开 <http://127.0.0.1:7860>。演示支持结构化问题、多图片上传、概率和校准置信度。
API 端点包括 `POST /v1/decisions`（别名 `/v1/jev`）、`GET /health` 和交互文档 `/docs`。
HTTP 接收上传的图片字节，不接受服务器文件路径或远程 URL。
上传内容为临时文件，推理后删除；CLI 本地路径仅供可信调用方使用。
服务默认只监听本机，不记录请求内容。公开部署前应添加身份认证和请求大小限制。

可选的外部思考转交默认关闭。启用时，在推理配置中指定自己的模型，
并通过环境变量提供 `LLM_BASE_URL` 和 `LLM_API_KEY`。
只有显式启用的请求才会向该服务发送证据；转交输出不是本地校准概率，
也未用于已报告的评测。

## 检查与目录

```bash
python -m unittest tests.check_inference tests.check_image_uploads tests.test_release
python -m tests.check_temperature
```

这些 CPU 检查使用合成样例和 mock 模型，不启动训练，也不能证明 checkpoint 的质量
或替代新运行时的 GPU 验证。在 XTuner 环境中，将 `MODEL_PATH` 指向本地基础模型
processor，并设置上述 XTuner `PYTHONPATH`，然后运行
`python -m tests.check_training_runtime`，可在 CPU 上检查因果标签对齐、packing、
图像 token 以及卷积输出/梯度的一致性。测试仅临时创建合成媒体，不加载模型权重。

```text
configs/         可移植的推理与训练配置
src/inputs/      运行时 schema、tokenization 和 collation
src/model/       Qwen 架构与冻结视觉模块的训练适配
src/inference/   HF 原生及 XTuner 引擎、温度缩放
src/eval/        评分、校准预测收集、拟合与重放
src/service/     HTTP 接口和浏览器演示
runtime/xtuner/  显式启用的 XTuner 兼容环境
scripts/         训练启动器与 checkpoint 验证
tests/           使用合成样例的 CPU 回归检查
docs/DATA.md     用户输入数据的格式约定
```

第三方依赖遵循各自许可证：权重适用 Qwen 模型条款，XTuner 为 Apache-2.0，
Jevbench 为 MIT。本目录不再分发模型权重或第三方代码仓库。

## 引用

如果本项目对你的研究或应用有帮助，欢迎引用我们的技术报告：

```bibtex
@article{zhu2026intern,
  title={Intern-Decision: Efficient Multimodal Decision Making with Autoregressive Masked Language Modeling},
  author={Zhu, Tong and Xu, Zhe and He, Zefeng and Chai, Yunkai and Hu, Xuyang and Zheng, Dehong and Luo, Yun and Li, Yafu and Zhang, Qi and Cheng, Yu},
  journal={arXiv preprint arXiv:2610.22131},
  year={2026}
}
```
