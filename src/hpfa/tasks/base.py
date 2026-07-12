from __future__ import annotations

from abc import ABC, abstractmethod


class TaskAdapter(ABC):
    """Task-specific prompts, output extraction, and correctness oracle."""

    name: str

    @abstractmethod
    def problem(self, row: dict) -> str: ...

    @abstractmethod
    def gold(self, row: dict) -> str: ...

    @abstractmethod
    def solve_prompt(self, row: dict) -> str: ...

    @abstractmethod
    def extract_answer(self, response: str) -> str: ...

    @abstractmethod
    def is_correct(
        self,
        response: str,
        row: dict,
        *,
        allow_local_code_execution: bool = False,
    ) -> bool: ...

    def public_fields(self, row: dict) -> dict:
        """Fields needed by later synthesis stages."""
        return {}

    def repair_guidance(self, row: dict) -> str:
        """Optional row-specific constraints for repair and verification prompts."""
        return ""
