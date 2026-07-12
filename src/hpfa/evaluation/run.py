from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from hpfa.client import ChatClient
from hpfa.io import read_jsonl, write_jsonl
from hpfa.parsing import extract_json_object
from hpfa.prompts import (
    ATTRIBUTOR_SYSTEM,
    CONFIDENCE_SYSTEM,
    REPAIR_SYSTEM,
    TASK_REPAIR_GUIDANCE,
    attribution_user,
    confidence_user,
    repair_user,
)
from hpfa.tasks import TASK_NAMES, get_task


def messages(system: str, user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_confidence(text: str) -> float | None:
    """Parse the final standalone confidence value, with conservative fallbacks."""
    lines = [line.strip().replace(",", ".") for line in (text or "").splitlines() if line.strip()]
    if lines and re.fullmatch(r"(?:0(?:\.\d+)?|1(?:\.0+)?)", lines[-1]):
        value = float(lines[-1])
        if 0 <= value <= 1:
            return value
    percentages = re.findall(r"(?<!\d)(\d+(?:\.\d+)?)\s*%", text or "")
    if percentages:
        value = float(percentages[-1])
        if 0 <= value <= 100:
            return value / 100
    values = re.findall(r"(?<![\d.])(?:0(?:\.\d+)?|1(?:\.0+)?)(?![\d.])", text or "")
    return float(values[-1]) if values else None


def failed_trajectory(row: dict) -> str:
    negative = row.get("negative")
    if isinstance(negative, dict) and negative.get("response"):
        return str(negative["response"])
    for key in ("failed_response", "initial_response"):
        if row.get(key):
            return str(row[key])
    raise KeyError(
        "Repair-protocol input requires a failed trajectory in negative.response, "
        "failed_response, or initial_response"
    )


def diagnose_and_repair(
    row: dict,
    problem: str,
    failed: str,
    base: ChatClient,
    attributor: ChatClient,
    max_tokens: int,
    task: str,
) -> tuple[dict, str]:
    adapter = get_task(task)
    raw_diagnosis = attributor.generate(
        messages(ATTRIBUTOR_SYSTEM, attribution_user(problem, failed)),
        temperature=0,
        max_tokens=1024,
    )[0].text
    try:
        diagnosis = extract_json_object(raw_diagnosis)
    except ValueError:
        diagnosis = {
            "error_step": "",
            "error_type": "",
            "analysis": raw_diagnosis,
        }
    repaired = base.generate(
        messages(
            REPAIR_SYSTEM
            + "\n"
            + TASK_REPAIR_GUIDANCE[task]
            + "\n"
            + adapter.repair_guidance(row),
            repair_user(problem, failed, diagnosis),
        ),
        temperature=0,
        max_tokens=max_tokens,
    )[0].text
    return diagnosis, repaired


def evaluate_one(
    row: dict,
    base: ChatClient,
    attributor: ChatClient | None,
    method: str,
    protocol: str,
    max_tokens: int,
    temperature: float,
    confidence_threshold: float,
    task: str,
    allow_local_code_execution: bool,
) -> dict:
    adapter = get_task(task)
    problem = adapter.problem(row)
    gold = adapter.gold(row)
    grade = lambda text: adapter.is_correct(
        text,
        row,
        allow_local_code_execution=allow_local_code_execution,
    )

    confidence_response = None
    confidence = None
    diagnosis = None

    if protocol == "repair":
        if method != "hpfa" or attributor is None:
            raise ValueError("The repair protocol requires --method hpfa")
        initial = failed_trajectory(row)
        initial_correct = grade(initial)
        if initial_correct:
            raise ValueError(
                f"Repair-protocol row {row.get('id') or row.get('question_id')} "
                "does not contain a failed trajectory"
            )
        repair_triggered = True
    else:
        initial = base.generate(
            [{"role": "user", "content": adapter.solve_prompt(row)}],
            temperature=temperature,
            max_tokens=max_tokens,
        )[0].text
        initial_correct = grade(initial)
        repair_triggered = False
        if method == "hpfa":
            assert attributor is not None
            confidence_response = base.generate(
                messages(CONFIDENCE_SYSTEM, confidence_user(problem, initial)),
                temperature=0,
                max_tokens=128,
            )[0].text
            confidence = parse_confidence(confidence_response)
            # A missing confidence is treated conservatively as a request to revise.
            repair_triggered = confidence is None or confidence < confidence_threshold

    final = initial
    if repair_triggered:
        assert attributor is not None
        diagnosis, final = diagnose_and_repair(
            row,
            problem,
            initial,
            base,
            attributor,
            max_tokens,
            task,
        )
    final_correct = grade(final)

    return {
        "id": row.get("id") or row.get("unique_id") or row.get("question_id"),
        "source": row.get("source"),
        "split": row.get("split"),
        "subject": row.get("subject"),
        "level": row.get("level"),
        "problem": problem,
        "gold": gold,
        "initial_response": initial,
        "initial_correct": initial_correct,
        "confidence_response": confidence_response,
        "confidence": confidence,
        "confidence_threshold": confidence_threshold if method == "hpfa" and protocol == "task" else None,
        "repair_triggered": repair_triggered,
        "diagnosis": diagnosis,
        "final_response": final,
        "final_correct": final_correct,
        "repair_success": bool(not initial_correct and final_correct),
        "regressed": bool(initial_correct and not final_correct),
        "method": method,
        "protocol": protocol,
        "task": task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate direct task accuracy or HPFA repair on known failed trajectories."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=("base", "hpfa"), default="hpfa")
    parser.add_argument(
        "--protocol",
        choices=("task", "repair"),
        default="task",
        help="task starts from the problem; repair starts from a supplied failed trajectory.",
    )
    parser.add_argument("--task", choices=TASK_NAMES, default="math")
    parser.add_argument("--allow-local-code-execution", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--confidence-threshold", type=float, default=0.99)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.protocol == "repair" and args.method != "hpfa":
        parser.error("--protocol repair requires --method hpfa")
    if not 0 <= args.confidence_threshold <= 1:
        parser.error("--confidence-threshold must be in [0, 1]")

    rows = list(read_jsonl(args.input))
    if args.limit:
        rows = rows[: args.limit]
    base = ChatClient()
    attributor = ChatClient(env_prefix="HPFA_ATTRIBUTOR") if args.method == "hpfa" else None
    results: list[dict | None] = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                evaluate_one,
                row,
                base,
                attributor,
                args.method,
                args.protocol,
                args.max_tokens,
                args.temperature,
                args.confidence_threshold,
                args.task,
                args.allow_local_code_execution,
            ): index
            for index, row in enumerate(rows)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"{args.protocol}:{args.method}"):
            results[futures[future]] = future.result()
    output_rows = [row for row in results if row is not None]
    count = write_jsonl(args.output, output_rows)
    correct = sum(row["final_correct"] for row in output_rows)
    recovered = sum(row["repair_success"] for row in output_rows)
    initial_failures = sum(not row["initial_correct"] for row in output_rows)
    print(
        f"{args.protocol}:{args.method}: final={correct}/{count} "
        f"({correct / max(count, 1):.2%}), recovered={recovered}/{initial_failures} "
        f"({recovered / max(initial_failures, 1):.2%}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
