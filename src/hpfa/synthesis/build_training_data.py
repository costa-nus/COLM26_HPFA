from __future__ import annotations

import argparse
import json
import random

from hpfa.io import read_jsonl, write_jsonl
from hpfa.prompts import ATTRIBUTOR_SYSTEM, attribution_user


def target(record: dict) -> dict:
    root = record["root_cause"]
    return {
        "error_step": root.get("node_id", ""),
        "error_type": root.get("error_type", "reasoning error"),
        "analysis": root.get("text", ""),
    }


def sft_row(record: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": ATTRIBUTOR_SYSTEM},
            {
                "role": "user",
                "content": attribution_user(record["query"], record["negative"]["response"]),
            },
            {"role": "assistant", "content": json.dumps(target(record), ensure_ascii=False)},
        ],
        "metadata": {
            "id": record.get("id"),
            "source": record.get("source", "hpfa"),
            "task": record.get("task", "math"),
        },
    }


def grpo_row(record: dict) -> dict:
    return {
        "prompt": [
            {"role": "system", "content": ATTRIBUTOR_SYSTEM},
            {
                "role": "user",
                "content": attribution_user(record["query"], record["negative"]["response"]),
            },
        ],
        "data_source": "hpfa_root_cause_attribution",
        "reward_model": {"ground_truth": target(record)},
        "extra_info": {
            "id": record.get("id"),
            "task": record.get("task", "math"),
            "problem": record["query"],
            "failed_trace": record["negative"]["response"],
            "successful_trace": record["positive"]["response"],
            "counterfactual_response": record.get("counterfactual_response", ""),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export rollout-verified HPFA labels for SFT or GRPO.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=("sft", "grpo"), default="sft")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.input) if row.get("verified") and row.get("root_cause")]
    random.Random(args.seed).shuffle(rows)
    if args.limit:
        rows = rows[: args.limit]
    convert = sft_row if args.format == "sft" else grpo_row
    count = write_jsonl(args.output, (convert(row) for row in rows))
    print(f"wrote {count} {args.format} records -> {args.output}")


if __name__ == "__main__":
    main()
