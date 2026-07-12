from __future__ import annotations

import re

from hpfa.code_grading import run_pytest, test_source
from hpfa.grading import row_problem
from hpfa.parsing import extract_code
from hpfa.prompts import CODE_SOLVE, MBPP_CODE_SOLVE
from hpfa.tasks.base import TaskAdapter


class CodeTask(TaskAdapter):
    name = "code"

    @staticmethod
    def _required_names(row: dict) -> list[str]:
        match = re.search(
            r"^\s*from\s+solution\s+import\s+([^\n]+)",
            test_source(row),
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if not match:
            return []
        names = []
        for item in match.group(1).strip().strip("()").split(","):
            name = item.strip().split(" as ", 1)[0].strip()
            if name.isidentifier():
                names.append(name)
        return names

    def problem(self, row: dict) -> str:
        return row_problem(row)

    def gold(self, row: dict) -> str:
        return ""

    def solve_prompt(self, row: dict) -> str:
        # MBPP task descriptions often omit the required callable name.  The
        # benchmark's tests declare that public API explicitly, so expose the
        # import contract without exposing assertions or expected outputs.
        if str(row.get("question_id", "")).startswith("MBPP_"):
            api_section = ""
            names = self._required_names(row)
            if names:
                required = ", ".join(names)
                api_section = (
                    "\n### Required API (grading — must match exactly)\n"
                    "The test harness will load your code as a module named `solution` and execute:\n\n"
                    f"`from solution import {required}`\n\n"
                    "You **must** define **every** name above at the top level of your code "
                    "(same spelling and capitalization). Do not rename them or hide them "
                    "inside other functions only. You may add private helpers with other names if needed.\n\n"
                )
            return MBPP_CODE_SOLVE.format(
                problem=self.problem(row), api_section=api_section
            )
        return CODE_SOLVE.format(problem=self.problem(row))

    def extract_answer(self, response: str) -> str:
        return extract_code(response)

    def is_correct(
        self,
        response: str,
        row: dict,
        *,
        allow_local_code_execution: bool = False,
    ) -> bool:
        return run_pytest(
            response,
            test_source(row),
            allow_local_execution=allow_local_code_execution,
        ).passed

    def public_fields(self, row: dict) -> dict:
        return {"test": test_source(row)}

    def repair_guidance(self, row: dict) -> str:
        names = self._required_names(row)
        if not names:
            return ""
        return (
            "The corrected program must define these names at module scope exactly: "
            + ", ".join(names)
            + "."
        )
