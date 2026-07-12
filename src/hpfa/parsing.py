from __future__ import annotations

import json
import re
from typing import Any


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    starts = [m.start() for m in re.finditer(r"\\boxed\s*\{", text)]
    for start in reversed(starts):
        brace = text.find("{", start)
        depth = 1
        for index in range(brace + 1, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[brace + 1 : index].strip()
    match = re.search(r"####\s*([^\n]+)", text)
    return match.group(1).strip() if match else ""


def extract_code(text: str) -> str:
    blocks = re.findall(r"<code>(.*?)</code>", text or "", flags=re.I | re.S)
    if blocks:
        return blocks[-1].strip()
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text or "", flags=re.I | re.S)
    return blocks[-1].strip() if blocks else ""


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating prose or a fenced wrapper."""
    text = (text or "").strip()
    candidates = [text]
    candidates.extend(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.I | re.S))
    left, right = text.find("{"), text.rfind("}")
    if left >= 0 and right > left:
        candidates.append(text[left : right + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Model output does not contain a valid JSON object")
