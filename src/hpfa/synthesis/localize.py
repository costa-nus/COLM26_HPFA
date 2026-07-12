from __future__ import annotations

import argparse
import re
from collections import deque

import networkx as nx

from hpfa.client import ChatClient
from hpfa.io import read_jsonl, write_jsonl
from hpfa.prompts import COUNTERFACTUAL_SYSTEM, TASK_REPAIR_GUIDANCE, counterfactual_user
from hpfa.tasks import TASK_NAMES, get_task


def _sort_key(node_id: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", node_id)
    return (int(match.group(1)) if match else 10**9, node_id)


def candidates(record: dict) -> list[dict]:
    """Backward search over the failed subgraph, preserving hyperedge prerequisites."""
    steps = {step["node_id"]: step for step in record["steps"]}
    failed = {node for node, step in steps.items() if "T-" in step.get("trajectory_ids", [])}
    success = {node for node, step in steps.items() if "T+" in step.get("trajectory_ids", [])}
    only_failed = failed - success
    graph = nx.DiGraph()
    graph.add_nodes_from(steps)
    for edge in record.get("dependencies", []):
        for source in edge["from"]:
            for target in edge["to"]:
                graph.add_edge(source, target)
    sinks = [
        node for node in failed
        if steps[node].get("is_last_step") or not any(target in failed for target in graph.successors(node))
    ]
    queue, seen, found = deque(sinks), set(sinks), set()
    while queue:
        node = queue.popleft()
        parents = [parent for parent in graph.predecessors(node) if parent in failed]
        if node in only_failed and (not parents or any(parent in success for parent in parents)):
            found.add(node)
        for parent in parents:
            if parent in only_failed and node in success:
                found.add(parent)
            if parent not in seen:
                seen.add(parent)
                queue.append(parent)
    if not found:
        found = only_failed
    return [steps[node] for node in sorted(found, key=_sort_key)]


def verify_candidates(
    record: dict,
    client: ChatClient,
    max_candidates: int,
    max_tokens: int,
    task: str,
    allow_local_code_execution: bool,
) -> dict:
    adapter = get_task(task)
    attempts = []
    for step in candidates(record)[:max_candidates]:
        messages = [
            {
                "role": "system",
                "content": COUNTERFACTUAL_SYSTEM
                + "\n"
                + TASK_REPAIR_GUIDANCE[task]
                + "\n"
                + adapter.repair_guidance(record),
            },
            {"role": "user", "content": counterfactual_user(
                record["query"], record["negative"]["response"], step["text"]
            )},
        ]
        repaired = client.generate(messages, temperature=0.7, max_tokens=max_tokens)[0].text
        correct = adapter.is_correct(
            repaired,
            record,
            allow_local_code_execution=allow_local_code_execution,
        )
        attempts.append({"candidate": step, "repaired_response": repaired, "correct": correct})
        if correct:
            return {**record, "root_cause": step, "counterfactual_response": repaired, "verified": True, "verification_attempts": attempts}
    return {**record, "root_cause": None, "verified": False, "verification_attempts": attempts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Localize and rollout-verify HPFA root causes.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--task", choices=TASK_NAMES, default="math")
    parser.add_argument("--allow-local-code-execution", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--no-verify", action="store_true", help="Only emit graph candidates; do not call a model.")
    args = parser.parse_args()
    rows = list(read_jsonl(args.input))
    if args.no_verify:
        output = ({**row, "candidates": candidates(row)} for row in rows)
    else:
        client = ChatClient()
        output = (
            verify_candidates(
                row,
                client,
                args.max_candidates,
                args.max_tokens,
                args.task,
                args.allow_local_code_execution,
            )
            for row in rows
        )
    count = write_jsonl(args.output, output)
    print(f"wrote {count} records -> {args.output}")


if __name__ == "__main__":
    main()
