# HPFA：基于超图的配对失败归因

[English](README.md) | [简体中文](README_zh.md)

本仓库提供论文 **HPFA: Hypergraph-Based Paired Failure Attribution for LLM Reasoning**（COLM 2026）的代码实现。

HPFA 从同一道题的成功与失败推理轨迹中构建依赖超图，利用轨迹之间的结构差异定位失败根因，并通过反事实修复验证归因结果。验证后的归因数据可用于训练 Attributor；推理时，Attributor 向基础模型提供错误位置和原因，以引导模型重新作答。

## 项目结构

```text
.
├── src/hpfa/
│   ├── synthesis/
│   │   ├── collect_pairs.py          # 采样并配对成功/失败轨迹
│   │   ├── build_hypergraphs.py      # 构建依赖超图
│   │   ├── localize.py               # 定位并验证失败根因
│   │   └── build_training_data.py    # 导出 SFT 和 GRPO 训练数据
│   ├── evaluation/
│   │   ├── run.py                    # 运行基础模型与 HPFA 评测
│   │   └── score.py                  # 从保存的输出计算指标
│   ├── tasks/
│   │   ├── math.py                   # 数学任务适配器
│   │   └── code.py                   # 代码任务适配器
│   ├── client.py                     # OpenAI-compatible 模型客户端
│   ├── grading.py                    # 数学答案判定
│   ├── code_grading.py               # 代码执行与判定
│   ├── parsing.py                    # 模型输出解析
│   └── prompts.py                    # Prompt 模板
├── scripts/
│   ├── run_data_synthesis.sh         # 数据合成流水线
│   ├── prepare_mbpp.py               # 确定性生成 MBPP 划分
│   ├── run_math_eval.sh              # 数学评测
│   ├── run_code_eval.sh              # 通用代码评测
│   ├── run_mbpp_eval.sh              # MBPP 评测
│   └── run_repair_eval.sh            # 失败轨迹修复评测
├── examples/                         # 输入及中间数据示例
└── tests/                             # 核心测试
```

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[math,code]'
cp .env.example .env
```

模型通过 OpenAI-compatible API 调用。请在 `.env` 中配置服务地址和模型名称：

```bash
export HPFA_BASE_URL=http://127.0.0.1:8000/v1
export HPFA_API_KEY=EMPTY
export HPFA_MODEL=Qwen/Qwen3-8B

export HPFA_ATTRIBUTOR_BASE_URL=http://127.0.0.1:8001/v1
export HPFA_ATTRIBUTOR_API_KEY=EMPTY
export HPFA_ATTRIBUTOR_MODEL=hpfa-attributor
```

## 数据合成

完整的数据合成流程包括轨迹采样、超图构建、根因验证和训练数据导出：

```bash
bash scripts/run_data_synthesis.sh data/train.jsonl outputs/synthesis math
```

最后一个参数可设为 `math` 或 `code`。代码任务需要执行生成程序的测试，因此必须使用下文所述的 Docker 沙箱。

流水线产物如下：

```text
outputs/synthesis/
├── pairs.jsonl                # 成功/失败轨迹对
├── graphs.jsonl               # 依赖超图
├── verified.jsonl             # 经反事实修复验证的根因
├── verification_metrics.json # 图归因验证率
├── attributor_sft.jsonl       # SFT 数据
└── attributor_grpo.jsonl      # GRPO 数据
```

输入格式可参考 [`examples/math_input.jsonl`](examples/math_input.jsonl)。各阶段也可以通过 `hpfa-collect`、`hpfa-build-graphs`、`hpfa-localize` 和 `hpfa-build-training` 单独运行。`verification_metrics.json` 中的 `verified` 比例表示：在配对失败轨迹上，图引导的根因定位能否通过反事实修复验证。

## 评测

仓库提供两种评测协议：

- `task` 从原始题目开始。基础模型首先生成答案；使用 HPFA 时，模型随后报告置信度，低于 `0.99` 时触发归因和一次完整修复。该协议报告初始任务准确率和最终任务准确率。
- `repair` 用于评测训练后的 Attributor。它从给定的失败轨迹开始，始终执行归因和一次修复，并报告失败恢复率。

数据合成阶段的图引导根因定位由上文所述的 `verified` 比例单独评测。这些指标的输入和分母不同，不应视为同一种指标。

以下数据集脚本使用端到端 `task` 协议：

```bash
bash scripts/run_math_eval.sh data/math500.jsonl outputs/math500_eval math500
bash scripts/run_math_eval.sh data/gsm8k.jsonl outputs/gsm8k_eval gsm8k
bash scripts/build_code_sandbox.sh
bash scripts/run_code_eval.sh data/kodcode.jsonl outputs/kodcode_eval kodcode
python scripts/prepare_mbpp.py \
  --input data/mbpp_train.jsonl \
  --input data/mbpp_validation.jsonl \
  --input data/mbpp_test.jsonl \
  --input data/mbpp_prompt.jsonl \
  --output-dir outputs/mbpp_data
bash scripts/run_mbpp_eval.sh outputs/mbpp_data/mbpp_eval_244.jsonl outputs/mbpp_eval
```

每个评测脚本分别保存基础模型和 HPFA 的逐题输出及汇总指标。例如：

```text
outputs/math500_eval/
├── math500_base.jsonl
├── math500_base_metrics.json
├── math500_hpfa.jsonl
└── math500_hpfa_metrics.json
```

如只评测一种方法，可直接调用命令行入口：

```bash
hpfa-eval --input data/math500.jsonl --output outputs/base.jsonl --method base --protocol task --task math
hpfa-eval --input data/math500.jsonl --output outputs/hpfa.jsonl --method hpfa --protocol task --task math
```

如需在已知失败轨迹上评测 HPFA，输入记录应包含 `query`、`gold_answer` 和 `negative.response`，即 `hpfa-collect` 的输出格式：

```bash
bash scripts/run_repair_eval.sh data/failed_pairs.jsonl outputs/math_repair math
```

`repair` 协议会先验证输入轨迹确实错误，再将其计入分母。指标文件报告 `recovered_failures` 和 `failure_recovery_rate`；`task` 评测还会报告 `initial_accuracy`、`accuracy`（最终准确率）、触发率以及正确答案被错误修改的数量。

代码任务默认在禁网、只读且限制资源的 Docker 容器中运行测试。首次进行代码评测前，请运行 `scripts/build_code_sandbox.sh`。

本仓库不分发 MBPP 数据。准备脚本从官方数据确定性构造 3:1 划分，并记录校验信息。MBPP 与其他任务使用相同的单次生成评测协议。

请从原始发布方获取所有评测数据集，并遵守相应的数据许可证。

## 测试

```bash
pytest -q
```

## 许可证

本项目采用 [MIT License](LICENSE)。
