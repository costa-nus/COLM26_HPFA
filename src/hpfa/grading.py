from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from hpfa.parsing import extract_last_boxed


def _normalize(answer: str) -> str:
    value = (answer or "").strip().lower()
    value = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", value)
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\,", "").replace("\\!", "")
    value = value.replace(" ", "").replace("$", "")
    value = value.rstrip(".")
    value = re.sub(r"^(?:x=|y=)", "", value)
    return value


def _fraction_value(answer: str) -> Fraction | None:
    value = _normalize(answer).replace(",", "")
    match = re.fullmatch(r"-?\\frac\{(-?\d+)\}\{(-?\d+)\}", value)
    if match:
        return Fraction(int(match.group(1)), int(match.group(2)))
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def math_correct(response_or_answer: str, gold: str) -> bool:
    """Use math-verify when installed, otherwise a conservative exact/numeric check."""
    response = response_or_answer or ""
    try:
        from math_verify import parse, verify

        pred = parse(response)
        if pred:
            for candidate in (str(gold), f"\\boxed{{{gold}}}", f"${gold}$"):
                parsed_gold = parse(candidate)
                if parsed_gold and verify(parsed_gold, pred):
                    return True
    except (ImportError, Exception):
        pass
    pred_answer = extract_last_boxed(response) or response
    if _normalize(pred_answer) == _normalize(str(gold)):
        return True
    pred_number, gold_number = _fraction_value(pred_answer), _fraction_value(str(gold))
    return pred_number is not None and gold_number is not None and pred_number == gold_number


def row_problem(row: dict[str, Any]) -> str:
    for key in ("problem", "query", "question", "prompt"):
        if row.get(key):
            return str(row[key])
    raise KeyError("Row has no problem/query/question/prompt field")


def row_gold(row: dict[str, Any]) -> str:
    for key in ("gold", "answer", "gold_answer", "target"):
        if row.get(key) is not None:
            value = str(row[key])
            if key == "answer" and "####" in value:
                value = value.rsplit("####", 1)[1].strip()
            return value
    raise KeyError("Row has no gold/answer/gold_answer/target field")


def response_from_row(row: dict[str, Any]) -> str:
    for key in ("final_response", "response", "prediction", "output"):
        if row.get(key):
            return str(row[key])
    values = row.get("model_responses")
    if isinstance(values, list) and values:
        return str(values[0])
    answers = row.get("model_answers")
    if isinstance(answers, list) and answers:
        return str(answers[0])
    return ""
