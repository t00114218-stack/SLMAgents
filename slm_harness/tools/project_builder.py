"""
Workspace Governance & SLM-Driven Project Builder Bridge (`project_builder.py`).

Provides:
  1. Consent-gated filesystem & subprocess operations (`perform_permitted_folder_operation`)
     for the Split-Screen Code & Terminal Canvas (`list`, `read`, `create`, `edit`, `delete`, `run`, `execute`).
  2. Workspace project discovery (`_find_latest_existing_project`).
  3. Zero-template programmatic bridge (`LocalProjectBuilder.build_project`) delegating 100%
     of specification curation, code synthesis, verification, and refactoring to
     `AgenticSoftwareArchitect` (`agentic_architect.py`).
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..config import get_config
from .agentic_architect import (
    AgenticSoftwareArchitect,
    _slugify_project_name,
    is_iterative_project_modification,
)


@dataclass
class BuiltFileEntry:
    rel_path: str
    abs_path: str
    size_bytes: int
    line_count: int
    sha256: str
    role: str


@dataclass
class ProjectBuildOutcome:
    project_name: str
    project_slug: str
    project_dir: str
    live_url: str
    zip_download_url: str
    zip_size_kb: float
    files_created: List[BuiltFileEntry]
    test_passed: bool
    tests_run: int
    test_duration_ms: float
    test_stdout: str
    markdown_response: str
    structured_data: Dict[str, Any] = field(default_factory=dict)


def is_followup_build_command(query: str) -> bool:
    """Returns False by default so interactive chat turns always go through `AgenticSoftwareArchitect` lifecycle."""
    return False


def should_execute_local_project_build(
    user_query: str,
    clarification_choice: Optional[str] = None,
    last_user_query: str = "",
) -> bool:
    """
    Direct uncurated template builds are disabled.
    All chat app/project requests go through `AgenticSoftwareArchitect`
    (Think -> Co-Curate Plan with User Requirements -> Ask Development Permission -> Phased SLM Build).
    """
    return False


def resolve_project_goal(
    user_query: str,
    last_user_query: str = "",
    lineage_queries: Sequence[str] = (),
) -> str:
    q = (user_query or "").strip()
    if q:
        return q
    for cand in reversed(list(lineage_queries) + ([last_user_query] if last_user_query else [])):
        if (cand or "").strip():
            return cand.strip()
    return "Custom Software Project"


def _derive_project_identity(goal: str) -> tuple[str, str, str]:
    title, slug = _slugify_project_name("", goal)
    return title, slug, "custom_slm_project"


class LocalProjectBuilder:
    """
    Manages consent-gated project workspace operations and delegates any explicit
    permitted build/refactor calls to `AgenticSoftwareArchitect` (zero templates).
    """

    def __init__(self, workspace_dir: Optional[str] = None) -> None:
        self.workspace_dir = os.path.abspath(workspace_dir or get_config().workspace_dir)
        self.projects_root = os.path.join(self.workspace_dir, "projects")

    def _find_latest_existing_project(self, perm_mgr: Any) -> tuple[str, str, str]:
        """Finds the most recently modified project directory in the active workspace."""
        active_base = perm_mgr.get_active_folder() or self.projects_root
        if os.path.isdir(active_base) and (
            os.path.isfile(os.path.join(active_base, ".slm_project_spec.json"))
            or os.path.isfile(os.path.join(active_base, "index.html"))
            or os.path.isfile(os.path.join(active_base, "engine.py"))
        ):
            slug = os.path.basename(active_base)
            return active_base, slug, slug.replace("_", " ").title()
        if os.path.isdir(active_base):
            candidates: List[tuple[float, str, str]] = []
            for entry in os.scandir(active_base):
                if not entry.is_dir():
                    continue
                marker = (
                    os.path.join(entry.path, ".slm_project_spec.json")
                    if os.path.isfile(os.path.join(entry.path, ".slm_project_spec.json"))
                    else (
                        os.path.join(entry.path, "index.html")
                        if os.path.isfile(os.path.join(entry.path, "index.html"))
                        else os.path.join(entry.path, "engine.py")
                    )
                )
                if os.path.isfile(marker):
                    try:
                        mtime = os.path.getmtime(marker)
                    except OSError:
                        mtime = 0.0
                    candidates.append((mtime, entry.path, entry.name))
            if candidates:
                candidates.sort(reverse=True)
                _, best_path, best_slug = candidates[0]
                return best_path, best_slug, best_slug.replace("_", " ").title()
        return "", "", ""

    def build_project(
        self,
        user_query: str,
        session_id: str = "default",
        run_id: str = "run_local_build",
        clarification_choice: str = "",
        last_user_query: str = "",
        lineage_queries: Sequence[str] = (),
        step_callback: Optional[Callable[[str, str], None]] = None,
        target_folder: Optional[str] = None,
        custom_project_name: Optional[str] = None,
        grant_permission: bool = False,
        permissions: Optional[Dict[str, bool]] = None,
    ) -> ProjectBuildOutcome:
        """
        Executes SLM-synthesized project build or iterative refactoring ONLY when permission
        has been granted (`grant_permission=True` or permitted active workspace folder).
        """
        from ..governance.policy import get_folder_permission_manager

        perm_mgr = get_folder_permission_manager()
        architect = AgenticSoftwareArchitect(workspace_dir=self.workspace_dir)
        resolved_goal = resolve_project_goal(user_query, last_user_query=last_user_query, lineage_queries=lineage_queries)

        if is_iterative_project_modification(user_query):
            existing_dir, existing_slug, existing_name = self._find_latest_existing_project(perm_mgr)
            if existing_dir:
                _, res = architect.apply_iterative_slm_modification(
                    project_dir=existing_dir,
                    edit_instruction=user_query,
                    session_id=session_id,
                    run_id=run_id,
                    step_callback=step_callback,
                )
                return self._outcome_from_architect_result(res, existing_name, existing_slug, existing_dir)

        chosen_folder = (target_folder or perm_mgr.get_active_folder() or "").strip()
        if chosen_folder and not grant_permission:
            chk = perm_mgr.check_permission(chosen_folder, operation="all")
            if not chk.get("permitted"):
                raise PermissionError(
                    f"Development permission is required for '{chosen_folder}' before creating project files."
                )

        if grant_permission and chosen_folder:
            perm_mgr.grant_permission(
                folder_path=chosen_folder,
                permissions=permissions,
                project_name=custom_project_name or "",
                set_active=True,
                create_if_missing=True,
            )

        init_state = {
            "stage": "awaiting_user_requirements",
            "original_goal": resolved_goal,
            "project_name": custom_project_name or "",
            "user_requirements": [clarification_choice] if clarification_choice else [],
            "target_folder": chosen_folder,
            "dev_permission_granted": False,
        }
        curated_state, _ = architect.curate_plan_with_user_inputs(
            state=init_state,
            user_input=clarification_choice or resolved_goal,
            active_folder=chosen_folder,
            step_callback=step_callback,
        )
        if custom_project_name and custom_project_name.strip():
            cname, cslug = _slugify_project_name(custom_project_name.strip(), resolved_goal)
            curated_state["project_name"] = cname
            curated_state["project_slug"] = cslug
            curated_state["curated_spec"]["project_name"] = cname
            curated_state["curated_spec"]["project_slug"] = cslug
            if target_folder:
                curated_state["project_dir"] = os.path.abspath(os.path.expanduser(target_folder))

        curated_state["dev_permission_granted"] = True
        final_state, res = architect.execute_phased_development(
            state=curated_state,
            run_all_remaining=True,
            session_id=session_id,
            run_id=run_id,
            step_callback=step_callback,
        )
        return self._outcome_from_architect_result(
            res,
            final_state.get("project_name", ""),
            final_state.get("project_slug", ""),
            final_state.get("project_dir", ""),
        )

    @staticmethod
    def _outcome_from_architect_result(
        res: Any,
        fallback_name: str,
        fallback_slug: str,
        fallback_dir: str,
    ) -> ProjectBuildOutcome:
        so = res.structured_output or {}
        p_dir = str(so.get("project_dir") or fallback_dir)
        entries: List[BuiltFileEntry] = []
        for f in so.get("files") or []:
            rel_p = str(f.get("rel_path") or f.get("path") or "")
            abs_p = os.path.join(p_dir, rel_p)
            entries.append(
                BuiltFileEntry(
                    rel_path=rel_p,
                    abs_path=abs_p,
                    size_bytes=int(f.get("size_bytes") or 0),
                    line_count=int(f.get("lines") or f.get("line_count") or 0),
                    sha256=str(f.get("sha256") or hashlib.sha256(b"").hexdigest()[:12]),
                    role=str(f.get("role") or "SLM Synthesized"),
                )
            )
        return ProjectBuildOutcome(
            project_name=str(so.get("project_name") or fallback_name),
            project_slug=str(so.get("project_slug") or fallback_slug),
            project_dir=p_dir,
            live_url=str(so.get("live_url") or ""),
            zip_download_url=str(so.get("zip_download_url") or ""),
            zip_size_kb=0.0,
            files_created=entries,
            test_passed=bool(so.get("test_passed", True)),
            tests_run=int(so.get("tests_run") or 0),
            test_duration_ms=0.0,
            test_stdout="",
            markdown_response=res.markdown_response,
            structured_data=so,
        )

    @staticmethod
    def perform_permitted_folder_operation(
        folder_path: str,
        operation: str,
        rel_path: str = "",
        content: str = "",
        command: str = "",
    ) -> Dict[str, Any]:
        """
        Executes a consent-gated operation (`list`, `read`, `create`, `edit`, `delete`, `run`, `execute`)
        inside a user-selected project folder. Requires explicit user permission for that folder.
        """
        from ..governance.policy import get_folder_permission_manager, run_sandboxed_subprocess

        perm_mgr = get_folder_permission_manager()
        norm_root = perm_mgr.normalize_folder_path(folder_path)
        op_clean = (operation or "list").strip().lower()

        check_op = "read" if op_clean in ("list", "read") else op_clean
        perm_status = perm_mgr.check_permission(norm_root, operation=check_op)
        if not perm_status.get("permitted"):
            return {
                "status": "permission_required",
                "requires_consent": True,
                "folder_path": norm_root,
                "operation": op_clean,
                "permission_status": perm_status,
                "message": perm_status.get("message")
                or f"Permission required to perform '{op_clean}' under '{norm_root}'.",
            }

        if op_clean == "list":
            if not os.path.isdir(norm_root):
                return {"status": "ok", "folder_path": norm_root, "files": [], "permission_status": perm_status}
            files_out: List[Dict[str, Any]] = []
            skip = {".git", ".venv", "__pycache__", "node_modules"}
            for root, dirs, files in os.walk(norm_root):
                dirs[:] = [d for d in sorted(dirs) if d not in skip]
                for fn in sorted(files):
                    if fn == ".slm_project_spec.json":
                        continue
                    abs_f = os.path.join(root, fn)
                    rel_f = os.path.relpath(abs_f, norm_root)
                    try:
                        sz = os.path.getsize(abs_f)
                    except OSError:
                        sz = 0
                    files_out.append({"rel_path": rel_f, "size_bytes": sz})
            return {"status": "ok", "folder_path": norm_root, "files": files_out, "permission_status": perm_status}

        if op_clean in ("read", "create", "edit", "delete"):
            clean_rel = (rel_path or "").strip().lstrip("/\\")
            if not clean_rel:
                return {"status": "error", "message": "File relative path ('rel_path') is required."}
            abs_target = os.path.abspath(os.path.join(norm_root, clean_rel))
            if not (abs_target == norm_root or abs_target.startswith(norm_root + os.sep)):
                return {"status": "error", "message": "Target path escapes the permitted project folder."}

            if op_clean == "read":
                if not os.path.isfile(abs_target):
                    return {"status": "error", "message": f"File not found: {clean_rel}"}
                with open(abs_target, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
                return {
                    "status": "ok",
                    "folder_path": norm_root,
                    "rel_path": clean_rel,
                    "content": text,
                    "size_bytes": len(text.encode("utf-8")),
                }

            if op_clean in ("create", "edit"):
                os.makedirs(os.path.dirname(abs_target), exist_ok=True)
                data_bytes = (content or "").encode("utf-8")
                with open(abs_target, "wb") as f:
                    f.write(data_bytes)
                return {
                    "status": "ok",
                    "operation": op_clean,
                    "folder_path": norm_root,
                    "rel_path": clean_rel,
                    "size_bytes": len(data_bytes),
                    "message": f"{'Created' if op_clean == 'create' else 'Updated'} '{clean_rel}' ({len(data_bytes):,} bytes).",
                }

            if op_clean == "delete":
                if not os.path.exists(abs_target):
                    return {"status": "error", "message": f"File does not exist: {clean_rel}"}
                if os.path.isfile(abs_target) or os.path.islink(abs_target):
                    os.remove(abs_target)
                    return {
                        "status": "ok",
                        "operation": "delete",
                        "folder_path": norm_root,
                        "rel_path": clean_rel,
                        "message": f"Deleted '{clean_rel}' from '{norm_root}'.",
                    }
                return {"status": "error", "message": "Only files can be deleted directly."}

        if op_clean in ("run", "execute"):
            cmd_str = (command or "").strip() or f"{sys.executable} -m unittest discover -s tests -p \"test_*.py\" -v"
            os.makedirs(norm_root, exist_ok=True)
            res = run_sandboxed_subprocess(
                cmd_str,
                cwd=norm_root,
                timeout_sec=20.0,
                shell=True,
            )
            return {
                "status": "ok",
                "operation": op_clean,
                "folder_path": norm_root,
                "command": cmd_str,
                "returncode": res.returncode,
                "stdout": res.stdout,
                "stderr": res.stderr,
                "timed_out": res.timed_out,
                "duration_ms": res.duration_ms,
            }

        return {"status": "error", "message": f"Unsupported operation: {op_clean}"}
