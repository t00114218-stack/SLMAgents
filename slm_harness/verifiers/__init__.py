"""
Plane 7: Deterministic Verifiers, AST Validators, Sandboxed Execution & Auto-Healing Feedback Loops.
"""

from .code_healer import (
    apply_search_replace_patches,
    apply_whitespace_tolerant_replace,
    find_js_runtime_issues,
    find_js_undefined_functions,
    heal_workspace_surgically,
    is_valid_unittest_module,
    parse_search_replace_blocks,
    parse_unittest_counts,
    upsert_class_methods_in_python,
)
from .code_sql_json import (
    VerificationOutcome,
    extract_code_block,
    extract_sql_query,
    verify_and_execute_sql,
    verify_json_output,
    verify_python_code,
)
from .grounding_math import (
    try_deterministic_math_solve,
    verify_or_solve_sympy,
    verify_rag_citations,
)
from .stream_guard import StreamDegenerationGuard
from .ui_canvas_critic import UiInspectionReport, inspect_built_app_ui

__all__ = [
    "StreamDegenerationGuard",
    "UiInspectionReport",
    "VerificationOutcome",
    "apply_search_replace_patches",
    "apply_whitespace_tolerant_replace",
    "extract_code_block",
    "extract_sql_query",
    "find_js_runtime_issues",
    "find_js_undefined_functions",
    "heal_workspace_surgically",
    "inspect_built_app_ui",
    "parse_search_replace_blocks",
    "try_deterministic_math_solve",
    "verify_and_execute_sql",
    "verify_json_output",
    "verify_or_solve_sympy",
    "verify_python_code",
    "verify_rag_citations",
]
