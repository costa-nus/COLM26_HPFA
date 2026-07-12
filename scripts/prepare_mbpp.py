#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import warnings
from pathlib import Path


TOTAL = 974
TRAIN_SIZE = 730
SEED = 42


def task_id(row: dict) -> int:
    value = row.get("task_id")
    if value is None:
        value = row.get("metadata", {}).get("row_id")
    if value is None and str(row.get("question_id", "")).startswith("MBPP_"):
        value = str(row["question_id"]).split("_", 1)[1]
    return int(value)


def canonical_rank(identifier: int) -> int:
    # Canonical order of the four official MBPP portions.
    if 601 <= identifier <= 974:
        return identifier - 601
    if 511 <= identifier <= 600:
        return 374 + identifier - 511
    if 11 <= identifier <= 510:
        return 464 + identifier - 11
    if 1 <= identifier <= 10:
        return 964 + identifier - 1
    raise ValueError(f"Unexpected MBPP task_id: {identifier}")


def top_level_names(source: str) -> list[str]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        return []
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    names.append(target.id)
    return list(dict.fromkeys(names))


def pytest_source(solution: str, setup: str, assertions: list[str]) -> str:
    names = top_level_names(solution)
    imported = ", ".join(names) if names else "*"
    parts = [f"from solution import {imported}"]
    for name in names:
        if name.startswith("test_"):
            parts.append(f"{name}.__test__ = False")
    if setup.strip():
        parts.extend(("", setup.replace("\r\n", "\n").strip()))
    nonempty = [str(value) for value in assertions if str(value).strip()]
    if nonempty:
        parts.append("")
    for index, assertion in enumerate(nonempty):
        parts.append(f"def test_mbpp_{index}():")
        parts.extend("    " + line for line in str(assertion).strip().splitlines())
    if not nonempty:
        parts.extend(("", "def test_mbpp_placeholder():", "    assert True"))
    return "\n".join(parts)


def normalize(row: dict) -> dict:
    identifier = task_id(row)
    if row.get("question") and row.get("solution") and row.get("test"):
        out = dict(row)
        if "from solution import" not in str(out["test"]):
            raw = str(out["test"])
            assertions = [line for line in raw.splitlines() if line.strip()]
            out["test"] = pytest_source(str(out["solution"]), "", assertions)
        return out

    solution = str(row.get("code", "")).replace("\r\n", "\n").replace("\r", "\n")
    assertions = [
        *row.get("test_list", []),
        *row.get("challenge_test_list", []),
    ]
    question = str(row.get("text", "")).replace("\r\n", "\n").replace("\r", "\n")
    return {
        "question_id": f"MBPP_{identifier}",
        "question": question,
        "solution": solution,
        "test": pytest_source(
            solution,
            str(row.get("test_setup_code", "")),
            [str(value) for value in assertions],
        ),
        "metadata": {"prompt_id": str(identifier), "row_id": identifier},
    }


def digest(ids: list[int]) -> str:
    payload = "\n".join(map(str, ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the deterministic 3:1 MBPP train/evaluation split."
    )
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    rows: list[dict] = []
    for path in args.input:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    by_id = {task_id(row): row for row in rows}
    if len(rows) != TOTAL or set(by_id) != set(range(1, TOTAL + 1)):
        raise ValueError("Expected exactly one row for every MBPP task_id from 1 to 974")

    ordered = [by_id[key] for key in sorted(by_id, key=canonical_rank)]
    train_indices = set(random.Random(SEED).sample(range(TOTAL), TRAIN_SIZE))
    train = [normalize(row) for index, row in enumerate(ordered) if index in train_indices]
    evaluation = [normalize(row) for index, row in enumerate(ordered) if index not in train_indices]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "mbpp_train_730.jsonl", train)
    write_jsonl(args.output_dir / "mbpp_eval_244.jsonl", evaluation)
    train_ids = [task_id(row) for row in train]
    evaluation_ids = [task_id(row) for row in evaluation]
    manifest = {
        "source_size": TOTAL,
        "train_size": TRAIN_SIZE,
        "evaluation_size": TOTAL - TRAIN_SIZE,
        "ratio": "3:1",
        "seed": SEED,
        "sampler": "random.Random(seed).sample(range(974), 730)",
        "train_ids_sha256": digest(train_ids),
        "evaluation_ids_sha256": digest(evaluation_ids),
    }
    (args.output_dir / "mbpp_split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
