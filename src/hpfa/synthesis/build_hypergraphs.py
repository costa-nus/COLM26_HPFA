from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from hpfa.client import ChatClient
from hpfa.io import read_jsonl, write_jsonl
from hpfa.parsing import extract_json_object
from hpfa.prompts import HYPERGRAPH_SYSTEM, TASK_GRAPH_GUIDANCE, hypergraph_user
from hpfa.tasks import TASK_NAMES


def validate_graph(graph: dict) -> dict:
    steps, dependencies = graph.get("steps"), graph.get("dependencies")
    if not isinstance(steps, list) or not steps:
        raise ValueError("graph.steps must be a non-empty list")
    if not isinstance(dependencies, list):
        raise ValueError("graph.dependencies must be a list")
    ids = set()
    normalized_steps = []
    for step in steps:
        node_id = str(step.get("node_id", "")).strip()
        if not node_id or node_id in ids:
            raise ValueError(f"missing or duplicate node_id: {node_id!r}")
        ids.add(node_id)
        tids = step.get("trajectory_ids", step.get("trajectoryies_id", []))
        if isinstance(tids, str):
            tids = [tids]
        tids = ["T+" if tid in ("T1", "positive") else "T-" if tid in ("T2", "negative") else tid for tid in tids]
        normalized_steps.append(
            {
                "node_id": node_id,
                "trajectory_ids": tids,
                "text": str(step.get("text", "")).strip(),
                "is_last_step": bool(step.get("is_last_step")),
            }
        )
    normalized_dependencies = []
    for edge in dependencies:
        sources, targets = edge.get("from", []), edge.get("to", [])
        if isinstance(sources, str):
            sources = [sources]
        if isinstance(targets, str):
            targets = [targets]
        if not sources or not targets or not set(sources + targets) <= ids:
            raise ValueError(f"invalid hyperedge: {edge}")
        normalized_dependencies.append({"from": sources, "to": targets})
    return {"steps": normalized_steps, "dependencies": normalized_dependencies}


def build_one(row: dict, client: ChatClient, max_tokens: int, task: str) -> dict:
    messages = [
        {
            "role": "system",
            "content": HYPERGRAPH_SYSTEM + "\n\nTask-specific guidance: " + TASK_GRAPH_GUIDANCE[task],
        },
        {"role": "user", "content": hypergraph_user(row["query"], row["positive"], row["negative"])},
    ]
    output = client.generate(messages, temperature=0, max_tokens=max_tokens)[0].text
    graph = validate_graph(extract_json_object(output))
    return {**row, **graph, "trajectory_correctness": {"T+": True, "T-": False}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build aligned dependency hypergraphs for trajectory pairs.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--task", choices=TASK_NAMES, default="math")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = list(read_jsonl(args.input))
    if args.limit:
        rows = rows[: args.limit]
    client = ChatClient()
    results: list[dict | None] = [None] * len(rows)
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(build_one, row, client, args.max_tokens, args.task): i
            for i, row in enumerate(rows)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="hypergraphs"):
            try:
                results[futures[future]] = future.result()
            except Exception as exc:
                errors += 1
                print(f"[skip index={futures[future]}] {exc}")
    kept = write_jsonl(args.output, (row for row in results if row is not None))
    print(f"wrote {kept} graphs; skipped {errors} -> {args.output}")


if __name__ == "__main__":
    main()
