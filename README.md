# HPFA: Hypergraph-Based Paired Failure Attribution

[English](README.md) | [简体中文](README_zh.md)

This repository provides the implementation of **HPFA: Hypergraph-Based Paired Failure Attribution for LLM Reasoning** (COLM 2026).

HPFA builds dependency hypergraphs from successful and failed reasoning trajectories for the same problem. It identifies failure root causes from structural differences between the trajectories and validates the attribution through counterfactual repair. The verified attribution data can be used to train an attributor. At inference time, the attributor provides the base model with the location and cause of an error to guide a new reasoning attempt.

## Project Structure

```text
.
├── src/hpfa/
│   ├── synthesis/
│   │   ├── collect_pairs.py          # Sample and pair successful/failed trajectories
│   │   ├── build_hypergraphs.py      # Build dependency hypergraphs
│   │   ├── localize.py               # Locate and validate failure root causes
│   │   └── build_training_data.py    # Export SFT and GRPO training data
│   ├── evaluation/
│   │   ├── run.py                    # Run base-model and HPFA evaluation
│   │   └── score.py                  # Compute metrics from saved outputs
│   ├── tasks/
│   │   ├── math.py                   # Math task adapter
│   │   └── code.py                   # Code task adapter
│   ├── client.py                     # OpenAI-compatible model client
│   ├── grading.py                    # Math answer grading
│   ├── code_grading.py               # Code execution and grading
│   ├── parsing.py                    # Model-output parsing
│   └── prompts.py                    # Prompt templates
├── scripts/
│   ├── run_data_synthesis.sh         # Data synthesis pipeline
│   ├── prepare_mbpp.py               # Deterministic MBPP split preparation
│   ├── run_math_eval.sh              # Math evaluation
│   ├── run_code_eval.sh              # General code evaluation
│   ├── run_mbpp_eval.sh              # MBPP evaluation
│   └── run_repair_eval.sh            # Failed-trajectory repair evaluation
├── examples/                         # Input and intermediate-data examples
└── tests/                             # Core tests
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[math,code]'
cp .env.example .env
```

Models are accessed through OpenAI-compatible APIs. Configure the endpoints and model names in `.env`:

```bash
export HPFA_BASE_URL=http://127.0.0.1:8000/v1
export HPFA_API_KEY=EMPTY
export HPFA_MODEL=Qwen/Qwen3-8B

export HPFA_ATTRIBUTOR_BASE_URL=http://127.0.0.1:8001/v1
export HPFA_ATTRIBUTOR_API_KEY=EMPTY
export HPFA_ATTRIBUTOR_MODEL=hpfa-attributor
```

## Data Synthesis

The complete synthesis pipeline covers trajectory sampling, hypergraph construction, root-cause validation, and training-data export:

```bash
bash scripts/run_data_synthesis.sh data/train.jsonl outputs/synthesis math
```

The final argument can be either `math` or `code`. Code tasks execute tests against generated programs and therefore require the Docker sandbox described below.

The pipeline produces:

```text
outputs/synthesis/
├── pairs.jsonl              # Successful/failed trajectory pairs
├── graphs.jsonl             # Dependency hypergraphs
├── verified.jsonl           # Counterfactually validated root causes
├── verification_metrics.json # Graph-localization verification rate
├── attributor_sft.jsonl     # SFT data
└── attributor_grpo.jsonl    # GRPO data
```

See [`examples/math_input.jsonl`](examples/math_input.jsonl) for the input format. Individual stages can also be run with `hpfa-collect`, `hpfa-build-graphs`, `hpfa-localize`, and `hpfa-build-training`. The `verified` rate in `verification_metrics.json` measures graph-guided root-cause localization through counterfactual repair on paired failure traces.

## Evaluation

Two evaluation protocols are provided:

- `task` starts from the original problem. The base model first produces a solution. For HPFA, the model then reports its confidence; a score below `0.99` triggers attribution and one complete repair attempt. This protocol reports initial and final task accuracy.
- `repair` evaluates the trained Attributor. It starts from a supplied failed trajectory and always runs attribution followed by one repair attempt, reporting the failure recovery rate.

Graph-guided localization during data synthesis is evaluated separately by the `verified` rate described above. These measurements use different inputs and denominators and should not be treated as the same metric.

The dataset scripts below use the end-to-end `task` protocol:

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

Each evaluation script saves per-example outputs and aggregate metrics for both the base model and HPFA. For example:

```text
outputs/math500_eval/
├── math500_base.jsonl
├── math500_base_metrics.json
├── math500_hpfa.jsonl
└── math500_hpfa_metrics.json
```

To evaluate only one method, invoke the CLI directly:

```bash
hpfa-eval --input data/math500.jsonl --output outputs/base.jsonl --method base --protocol task --task math
hpfa-eval --input data/math500.jsonl --output outputs/hpfa.jsonl --method hpfa --protocol task --task math
```

To evaluate HPFA on known failed trajectories, provide records containing `query`, `gold_answer`, and `negative.response` (the output format of `hpfa-collect`):

```bash
bash scripts/run_repair_eval.sh data/failed_pairs.jsonl outputs/math_repair math
```

The repair protocol validates that every supplied trajectory is incorrect before including it in the denominator. Its metrics file reports `recovered_failures` and `failure_recovery_rate`; task evaluation additionally reports `initial_accuracy`, `accuracy` (final accuracy), trigger rate, and regressions.

Code-task tests run by default in a network-disabled, read-only, resource-limited Docker container. Run `scripts/build_code_sandbox.sh` before the first code evaluation.

MBPP data is not distributed with this repository. The preparation script deterministically constructs a 3:1 split from the official data and records validation metadata. MBPP uses the same single-generation evaluation protocol as the other tasks.

Please obtain all evaluation datasets from their original publishers and comply with the corresponding licenses.

## Tests

```bash
pytest -q
```

## License

This project is released under the [MIT License](LICENSE).
