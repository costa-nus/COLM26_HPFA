from __future__ import annotations

from hpfa.tasks.base import TaskAdapter
from hpfa.tasks.code import CodeTask
from hpfa.tasks.math import MathTask

TASK_NAMES = ("math", "code")


def get_task(name: str) -> TaskAdapter:
    tasks: dict[str, TaskAdapter] = {
        "math": MathTask(),
        "code": CodeTask(),
    }
    try:
        return tasks[name]
    except KeyError as exc:
        raise ValueError(f"Unknown task {name!r}; choose from {TASK_NAMES}") from exc
