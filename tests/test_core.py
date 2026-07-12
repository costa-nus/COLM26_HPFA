from types import SimpleNamespace

import pytest

import hpfa.code_grading as code_grading
from hpfa.client import Generation
from hpfa.evaluation.run import evaluate_one, failed_trajectory, parse_confidence
from hpfa.evaluation.score import score_rows
from hpfa.grading import math_correct, row_gold
from hpfa.parsing import extract_json_object, extract_last_boxed
from hpfa.synthesis.build_hypergraphs import validate_graph
from hpfa.synthesis.localize import candidates
from hpfa.tasks import get_task
from scripts.prepare_mbpp import pytest_source


def test_extract_nested_boxed():
    assert extract_last_boxed(r"work \boxed{\frac{1}{2}}") == r"\frac{1}{2}"


def test_json_from_fence():
    assert extract_json_object('text ```json\n{"x": 1}\n```')["x"] == 1


def test_basic_math_grading():
    assert math_correct(r"Therefore \boxed{\frac{1}{2}}", "0.5")
    assert not math_correct(r"Therefore \boxed{3}", "4")


def test_official_gsm8k_answer_format():
    row = {"answer": "Compute the total.\n#### 18"}
    assert row_gold(row) == "18"
    assert math_correct(r"Therefore \boxed{18}", row_gold(row))


def test_graph_validation_and_localization():
    record = {
        "steps": [
            {"node_id": "S1", "trajectory_ids": ["T+", "T-"], "text": "shared", "is_last_step": False},
            {"node_id": "S2", "trajectory_ids": ["T+"], "text": "right", "is_last_step": True},
            {"node_id": "S3", "trajectory_ids": ["T-"], "text": "wrong", "is_last_step": True},
        ],
        "dependencies": [
            {"from": ["S1"], "to": ["S2"]},
            {"from": ["S1"], "to": ["S3"]},
        ],
    }
    normalized = validate_graph(record)
    assert candidates(normalized) == [normalized["steps"][2]]


def test_task_registry():
    assert get_task("math").name == "math"
    assert get_task("code").name == "code"


def test_mbpp_prompt_declares_required_api_without_test_cases():
    prompt = get_task("code").solve_prompt(
        {
            "question_id": "MBPP_1",
            "question": "Write a function.",
            "test": (
                "from solution import Pair, solve\n\n"
                "def test_hidden():\n    assert solve(Pair()) == 1"
            ),
        }
    )
    assert "from solution import Pair, solve" in prompt
    assert "test_hidden" not in prompt
    assert prompt.index("from solution import Pair, solve") < prompt.index("### Task")
    assert prompt.rstrip().endswith("/no_think")
    guidance = get_task("code").repair_guidance(
        {
            "question": "Write a function.",
            "test": "from solution import Pair, solve\n\ndef test_hidden():\n    assert False",
        }
    )
    assert "Pair, solve" in guidance
    assert "test_hidden" not in guidance


def test_mbpp_required_test_prefixed_api_is_not_collected():
    source = pytest_source(
        "def test_three_equal(x, y, z): return 0",
        "",
        ["assert test_three_equal(1, 2, 3) == 0"],
    )
    assert "test_three_equal.__test__ = False" in source


def test_docker_infrastructure_failure_is_not_scored_as_wrong(monkeypatch):
    monkeypatch.setattr(code_grading.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(
        code_grading.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=125, stdout="", stderr="docker daemon unavailable"
        ),
    )
    with pytest.raises(RuntimeError, match="Docker sandbox failed"):
        code_grading.run_pytest(
            "<code>\ndef solve(): return 1\n</code>",
            "from solution import solve\n\ndef test_solve(): assert solve() == 1",
        )


def test_confidence_parsing():
    assert parse_confidence("I am fairly confident.\n0.85") == 0.85
    assert parse_confidence("Confidence: 70%") == 0.7
    assert parse_confidence("not available") is None


def test_failed_trajectory_input_formats():
    assert failed_trajectory({"negative": {"response": "bad"}}) == "bad"
    assert failed_trajectory({"failed_response": "also bad"}) == "also bad"
    with pytest.raises(KeyError, match="failed trajectory"):
        failed_trajectory({"problem": "missing"})


def test_score_rows_separates_task_and_repair_metrics():
    report = score_rows(
        [
            {
                "initial_correct": True,
                "final_correct": False,
                "repair_triggered": True,
                "protocol": "task",
            },
            {
                "initial_correct": False,
                "final_correct": True,
                "repair_triggered": True,
                "protocol": "task",
            },
            {
                "initial_correct": False,
                "final_correct": False,
                "repair_triggered": False,
                "protocol": "task",
            },
        ]
    )
    assert report["initial_correct"] == 1
    assert report["correct"] == 1
    assert report["recovered_failures"] == 1
    assert report["failure_recovery_rate"] == 0.5
    assert report["regressed_correct_answers"] == 1


def test_score_rows_supports_graph_verification_outputs():
    report = score_rows([{"verified": True}, {"verified": False}])
    assert report["metric"] == "counterfactual_verification_rate"
    assert report["correct"] == 1
    assert report["accuracy"] == 0.5


class _FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)

    def generate(self, *args, **kwargs):
        return [Generation(next(self.responses))]


def test_task_protocol_uses_confidence_gate_not_answer_oracle():
    # The initial answer is correct, but low confidence must still trigger repair.
    base = _FakeClient(
        [
            r"Initially \boxed{4}",
            "I am unsure.\n0.2",
            r"Repaired incorrectly: \boxed{5}",
        ]
    )
    attributor = _FakeClient(
        ['{"error_step":"Step 1","error_type":"test","analysis":"check it"}']
    )
    result = evaluate_one(
        {"id": "x", "problem": "2+2?", "gold": "4"},
        base,
        attributor,
        "hpfa",
        "task",
        128,
        0.0,
        0.99,
        "math",
        False,
    )
    assert result["initial_correct"] is True
    assert result["repair_triggered"] is True
    assert result["final_correct"] is False
    assert result["regressed"] is True


def test_repair_protocol_starts_from_supplied_failure():
    base = _FakeClient([r"Corrected: \boxed{4}"])
    attributor = _FakeClient(
        ['{"error_step":"Step 1","error_type":"arithmetic","analysis":"2+2 is 4"}']
    )
    result = evaluate_one(
        {
            "id": "x",
            "query": "2+2?",
            "gold_answer": "4",
            "negative": {"response": r"Wrong: \boxed{5}"},
        },
        base,
        attributor,
        "hpfa",
        "repair",
        128,
        0.0,
        0.99,
        "math",
        False,
    )
    assert result["initial_response"] == r"Wrong: \boxed{5}"
    assert result["repair_triggered"] is True
    assert result["repair_success"] is True
    assert result["final_correct"] is True
