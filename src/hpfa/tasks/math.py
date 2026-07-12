from __future__ import annotations

from hpfa.grading import math_correct, row_gold, row_problem
from hpfa.parsing import extract_last_boxed
from hpfa.prompts import MATH_SOLVE
from hpfa.tasks.base import TaskAdapter


class MathTask(TaskAdapter):
    name = "math"

    def problem(self, row: dict) -> str:
        return row_problem(row)

    def gold(self, row: dict) -> str:
        return row_gold(row)

    def solve_prompt(self, row: dict) -> str:
        return MATH_SOLVE.format(problem=self.problem(row))

    def extract_answer(self, response: str) -> str:
        return extract_last_boxed(response)

    def is_correct(
        self,
        response: str,
        row: dict,
        *,
        allow_local_code_execution: bool = False,
    ) -> bool:
        return math_correct(response, self.gold(row))

