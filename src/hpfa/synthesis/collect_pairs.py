from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from hpfa.client import ChatClient, user_message
from hpfa.io import read_jsonl, write_jsonl
from hpfa.tasks import TASK_NAMES, get_task


def collect_one(
    row: dict,
    client: ChatClient,
    attempts: int,
    temperature: float,
    max_tokens: int,
    task: str,
    allow_local_code_execution: bool,
) -> dict | None:
    adapter = get_task(task)
    problem = adapter.problem(row)
    gold = adapter.gold(row)
    generations = client.generate(
        user_message(adapter.solve_prompt(row)),
        temperature=temperature,
        max_tokens=max_tokens,
        n=attempts,
    )
    samples = []
    for generation in generations:
        samples.append(
            {
                "response": generation.text,
                "answer": adapter.extract_answer(generation.text),
                "is_correct": adapter.is_correct(
                    generation.text,
                    row,
                    allow_local_code_execution=allow_local_code_execution,
                ),
            }
        )
    positive = [sample for sample in samples if sample["is_correct"]]
    negative = [sample for sample in samples if not sample["is_correct"]]
    if not positive or not negative:
        return None
    # The paper uses the closest-length success/failure pair.
    pos, neg = min(
        ((p, n) for p in positive for n in negative),
        key=lambda pair: abs(len(pair[0]["response"]) - len(pair[1]["response"])),
    )
    result = {
        "id": row.get("id") or row.get("unique_id") or row.get("question_id"),
        "question_id": row.get("question_id"),
        "query": problem,
        "gold_answer": gold,
        "positive": {"response": pos["response"], "answer": pos["answer"]},
        "negative": {"response": neg["response"], "answer": neg["answer"]},
        "task": task,
        "sampling": {"attempts": attempts, "temperature": temperature},
        **adapter.public_fields(row),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect closest-length success/failure trajectory pairs.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--task", choices=TASK_NAMES, default="math")
    parser.add_argument("--allow-local-code-execution", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = list(read_jsonl(args.input))
    if args.limit:
        rows = rows[: args.limit]
    client = ChatClient()
    results: list[dict | None] = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                collect_one,
                row,
                client,
                args.attempts,
                args.temperature,
                args.max_tokens,
                args.task,
                args.allow_local_code_execution,
            ): index
            for index, row in enumerate(rows)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="collect"):
            results[futures[future]] = future.result()
    kept = write_jsonl(args.output, (row for row in results if row is not None))
    print(f"kept {kept}/{len(rows)} paired instances -> {args.output}")


if __name__ == "__main__":
    main()
