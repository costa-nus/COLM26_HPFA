from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from hpfa.grading import math_correct, response_from_row, row_gold
from hpfa.io import read_jsonl


def score_rows(rows: list[dict], trust_existing: bool = False) -> dict:
    outcomes = []
    by_subject: dict[str, list[bool]] = {}
    for row in rows:
        if trust_existing and isinstance(row.get("is_correct"), bool):
            correct = row["is_correct"]
        elif isinstance(row.get("final_correct"), bool):
            correct = row["final_correct"]
        elif isinstance(row.get("verified"), bool):
            correct = row["verified"]
        elif isinstance(row.get("success"), bool):
            correct = row["success"]
        else:
            correct = math_correct(response_from_row(row), row_gold(row))
        outcomes.append(bool(correct))
        subject = str(row.get("subject", "unknown"))
        by_subject.setdefault(subject, []).append(bool(correct))
    total, correct = len(outcomes), sum(outcomes)
    metric = "accuracy"
    if rows and all(isinstance(row.get("verified"), bool) for row in rows):
        metric = "counterfactual_verification_rate"
    elif rows and all(isinstance(row.get("success"), bool) for row in rows):
        metric = "repair_success_rate"
    elif rows and rows[0].get("protocol") == "repair":
        metric = "failure_recovery_rate"
    elif rows and all(isinstance(row.get("final_correct"), bool) for row in rows):
        metric = "final_task_accuracy"
    report = {
        "metric": metric,
        "n": total,
        "correct": correct,
        "accuracy": round(correct / total, 6) if total else 0.0,
        "incorrect": total - correct,
        "by_subject": {
            key: {"n": len(values), "correct": sum(values), "accuracy": round(sum(values) / len(values), 6)}
            for key, values in sorted(by_subject.items())
        },
        "label_counts": dict(Counter(str(value) for value in outcomes)),
    }
    if rows and all(isinstance(row.get("initial_correct"), bool) for row in rows):
        initial_correct = sum(bool(row["initial_correct"]) for row in rows)
        initial_incorrect = total - initial_correct
        triggered = sum(bool(row.get("repair_triggered")) for row in rows)
        recovered = sum(
            not row["initial_correct"] and bool(row.get("final_correct")) for row in rows
        )
        regressed = sum(
            row["initial_correct"] and not bool(row.get("final_correct")) for row in rows
        )
        report.update(
            {
                "protocol": rows[0].get("protocol"),
                "initial_correct": initial_correct,
                "initial_accuracy": round(initial_correct / total, 6) if total else 0.0,
                "initial_incorrect": initial_incorrect,
                "repair_triggered": triggered,
                "repair_trigger_rate": round(triggered / total, 6) if total else 0.0,
                "recovered_failures": recovered,
                "failure_recovery_rate": round(recovered / initial_incorrect, 6)
                if initial_incorrect
                else 0.0,
                "regressed_correct_answers": regressed,
            }
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Score saved task generations without model inference.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument(
        "--trust-existing",
        action="store_true",
        help="Use a boolean is_correct field from an archived run instead of re-grading.",
    )
    args = parser.parse_args()
    rows = list(read_jsonl(args.input))
    report = {
        "input": args.input,
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "trust_existing": args.trust_existing,
        **score_rows(rows, trust_existing=args.trust_existing),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
