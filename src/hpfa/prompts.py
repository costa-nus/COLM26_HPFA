from __future__ import annotations

import json


MATH_SOLVE = """/no_think
Solve the following mathematical problem. Give a concise step-by-step solution and put the final answer in \\boxed{{}}.

Problem:
{problem}
"""

CODE_SOLVE = """You are an expert Python programmer. Solve the following programming task with a correct, runnable Python solution.

### Task
{problem}

### Output format (required)
1. You may briefly reason outside the tags if needed.
2. Put your **final, complete solution** (the full Python code the grader should run) inside **exactly one** pair of tags:
<code>
# your complete code here
</code>
3. Use the literal tag names `<code>` and `</code>` (lowercase). Do not use markdown fences instead of these tags for the final code.
4. The code inside `<code>...</code>` must be self-contained as much as the task allows.
5. If the task names a function or class (e.g. `def maximum_product_of_three(...)`), you **must** define that exact name in your code so `from solution import <that name>` succeeds—do not rename, omit, or only define helpers with different names.

Your answer:
 /no_think"""

MBPP_CODE_SOLVE = """You are an expert Python programmer. Solve the following MBPP-style programming task with a correct, runnable Python solution.
{api_section}
### Task
{problem}

### Output format (required)
1. You may briefly reason outside the tags if needed.
2. Put your **final, complete solution** (the full Python code the grader should run) inside **exactly one** pair of tags:
<code>
# your complete code here
</code>
3. Use the literal tag names `<code>` and `</code>` (lowercase). Do not use markdown fences instead of these tags for the final code.
4. The code inside `<code>...</code>` must be self-contained as much as the task allows.
5. Do **not** use `from typing import str` (use built-in `str`). Avoid defining top-level names starting with `test_` except the required API above—pytest may treat them as tests.

Your answer:
 /no_think"""

TASK_GRAPH_GUIDANCE = {
    "math": "Focus on mathematical claims, transformations, and calculations.",
    "code": "Treat reasoning, code design, implementation decisions, and observed test behavior as atomic steps.",
}

TASK_REPAIR_GUIDANCE = {
    "math": "Return the final mathematical answer in the required format.",
    "code": "Return a complete corrected program inside <code>...</code>.",
}

HYPERGRAPH_SYSTEM = """You construct a dependency hypergraph by aligning one successful and one failed reasoning trajectory.

Perform three operations:
1. Atomize both trajectories. Each node must contain one logical move, computation, claim, tool action, or output.
2. Merge semantically equivalent steps. A shared node lists both trajectory IDs; a divergent node lists one.
3. Extract dependencies. Use one hyperedge with multiple source nodes when all sources are jointly required.

Return strict JSON only:
{
  "steps": [
    {"node_id": "S1", "trajectory_ids": ["T+", "T-"], "text": "...", "is_last_step": false}
  ],
  "dependencies": [
    {"from": ["S1", "S2"], "to": ["S3"]}
  ]
}

Requirements:
- node_id values are unique and ordered S1, S2, ...;
- every dependency endpoint exists in steps;
- the final prediction of each trajectory is represented and marked is_last_step=true;
- dependencies point from prerequisites to conclusions;
- do not add facts absent from the trajectories.

Few-shot example:
Input trajectories: T1 says a right triangle with legs 3 and 4 uses the Pythagorean theorem and obtains 5. T2 incorrectly adds the legs and obtains 7.
Output:
{
  "steps": [
    {"node_id":"S1","trajectory_ids":["T1","T2"],"text":"Identify the triangle as a right triangle","is_last_step":false},
    {"node_id":"S2","trajectory_ids":["T1"],"text":"Apply the Pythagorean theorem","is_last_step":false},
    {"node_id":"S3","trajectory_ids":["T1"],"text":"Compute 3 squared equals 9","is_last_step":false},
    {"node_id":"S4","trajectory_ids":["T1"],"text":"Compute 4 squared equals 16","is_last_step":false},
    {"node_id":"S5","trajectory_ids":["T1"],"text":"Add 9 and 16 to get 25","is_last_step":false},
    {"node_id":"S6","trajectory_ids":["T1"],"text":"Conclude the hypotenuse is 5","is_last_step":true},
    {"node_id":"S7","trajectory_ids":["T2"],"text":"Assume the hypotenuse equals the sum of the legs","is_last_step":false},
    {"node_id":"S8","trajectory_ids":["T2"],"text":"Compute 3 plus 4 equals 7","is_last_step":true}
  ],
  "dependencies": [
    {"from":["S1"],"to":["S2"]},
    {"from":["S2"],"to":["S3"]},
    {"from":["S2"],"to":["S4"]},
    {"from":["S3","S4"],"to":["S5"]},
    {"from":["S5"],"to":["S6"]},
    {"from":["S1"],"to":["S7"]},
    {"from":["S7"],"to":["S8"]}
  ]
}
"""


def hypergraph_user(query: str, positive: dict, negative: dict) -> str:
    instance = {
        "query": query,
        "trajectories": [
            {
                "id": "T1",
                "is_correct": True,
                "response": positive.get("response", ""),
                "answer": positive.get("answer", ""),
            },
            {
                "id": "T2",
                "is_correct": False,
                "response": negative.get("response", ""),
                "answer": negative.get("answer", ""),
            },
        ],
    }
    return "Construct the hypergraph for this instance:\n" + json.dumps(
        instance, ensure_ascii=False, indent=2
    )


ATTRIBUTOR_SYSTEM = """/no_think
You are a reasoning failure attributor. Given a problem and an incorrect solution, identify the earliest erroneous step whose correction can recover the solution.

Return strict JSON only:
{"error_step": "the exact step label or a short verbatim span", "error_type": "...", "analysis": "a concise description of the mistake"}
"""


def attribution_user(problem: str, failed: str) -> str:
    return f"PROBLEM:\n{problem}\n\nINCORRECT SOLUTION:\n{failed}"


CONFIDENCE_SYSTEM = """/no_think
Assess whether the proposed solution is fully correct, including both its reasoning and final answer.

Reply in exactly two parts:
1. One short sentence stating your confidence.
2. On the final line, a single number in [0, 1], where 1 means completely certain.
Do not put a label or any other text on the final line.
"""


def confidence_user(problem: str, solution: str) -> str:
    return f"PROBLEM:\n{problem}\n\nPROPOSED SOLUTION:\n{solution}"


REPAIR_SYSTEM = """/no_think
Use the failure diagnosis to solve the task again. Do not trust the previous answer. Check the diagnosed step, then produce a complete corrected solution. For math, put the final answer in \\boxed{}. For code, put the complete program in <code>...</code>.
"""


def repair_user(problem: str, failed: str, diagnosis: dict) -> str:
    return (
        f"PROBLEM:\n{problem}\n\nPREVIOUS INCORRECT SOLUTION:\n{failed}\n\n"
        "FAILURE DIAGNOSIS:\n" + json.dumps(diagnosis, ensure_ascii=False)
    )


COUNTERFACTUAL_SYSTEM = """/no_think
Rewrite the failed solution beginning at the supplied candidate root cause. Keep the valid prefix, repair the candidate mistake, and re-sample all downstream reasoning. Do not mention a reference answer. Return a complete solution with the required final-answer format.
"""


def counterfactual_user(problem: str, failed: str, candidate: str) -> str:
    return f"PROBLEM:\n{problem}\n\nFAILED SOLUTION:\n{failed}\n\nCANDIDATE ROOT CAUSE:\n{candidate}"
