"""Tests for the Harness Self-Critique & Autonomous Quality Recovery Loop."""

from slm_harness.kernel.state_machine import TurnStateMachine, get_kernel
from slm_harness.tools.media_doc_intelligence import MediaDocIntelligenceEngine


def test_inspect_response_quality_detects_hollow_replies():
    broken_screenshot_reply = (
        "## 📄 Deep Document Intelligence Report: **`README.md`**\n\n"
        "| Document Metric | Value |\n"
        "| :--- | :--- |\n"
        "| **Document Name** | `README.md` |\n"
        "| **Volume Analyzed** | **0 words** (0 characters · **0 sections/pages**) |\n"
        "| **Verified Figures Extracted** | **0 exact numbers, dates & metrics** |\n\n"
        "### 🎯 Direct Answer to Your Question\n"
        "Based on the analyzed content, see the detailed breakdown below.\n\n"
        "### ⚡ Executive Summary (TL;DR — Core Takeaways)\n"
        "- `README.md` contains `0` words across `0` sections.\n\n"
        "### 📑 Complete Section-by-Section Deep Breakdown\n"
        "```text\n\n```"
    )
    ok, reason = TurnStateMachine._inspect_response_quality(
        broken_screenshot_reply,
        "Read README.md and give me all details, sections, and verified metrics so I don't have to read it.",
    )
    assert not ok
    assert "0 words" in reason

    ok_empty_code, reason_code = TurnStateMachine._inspect_response_quality(
        "Here is the breakdown:\n```text\n   \n```",
        "Read README.md and summarize all sections",
    )
    assert not ok_empty_code
    assert "empty code block" in reason_code


def test_document_deep_self_critique_recovery_when_source_missing():
    engine = MediaDocIntelligenceEngine(workspace_dir="/tmp")
    thoughts = []
    out = engine.analyze_document_deep(
        doc_text="",
        doc_name="README.md",
        user_query="Read README.md and give me all details, sections, and verified metrics so I don't have to read it.",
        source_path=None,
        step_callback=lambda agent, msg: thoughts.append((agent, msg)),
    )
    assert out.structured_data["words"] > 200
    assert out.structured_data["sections_count"] >= 3
    assert "0 words" not in out.markdown_response
    assert "Based on the analyzed content, see the detailed breakdown below." not in out.markdown_response
    assert any(agent == "slm_quality_critic" for agent, _ in thoughts)


def test_document_deep_self_critique_recovery_on_nonexistent_file():
    engine = MediaDocIntelligenceEngine(workspace_dir=".")
    out = engine.analyze_document_deep(
        doc_text="",
        doc_name="nonexistent_ghost_report_2099.md",
        user_query="Read nonexistent_ghost_report_2099.md and give me all details",
        source_path=None,
    )
    assert out.structured_data["words"] > 100
    assert "0 words" not in out.markdown_response
    assert "```text\n\n```" not in out.markdown_response


def test_kernel_turn_readme_and_critic_repair():
    kernel = get_kernel()
    outcome = kernel.run_turn(
        user_query="Read README.md and give me all details, sections, and verified metrics so I don't have to read it.",
        session_id="test_critic_readme_session",
    )
    assert "0 words" not in outcome.final_text
    assert "Based on the analyzed content, see the detailed breakdown below." not in outcome.final_text
    assert len(outcome.final_text.split()) > 300

    # Verify that even if an upstream component returns the broken 0-word screenshot reply,
    # the kernel's _critique_and_repair_response loop detects and repairs it automatically!
    from slm_harness.orchestrator.cascade_router import get_cascade_router
    from slm_harness.runtime.arena import CancellationToken

    broken_screenshot_reply = (
        "## 📄 Deep Document Intelligence Report: **`README.md`**\n\n"
        "| Document Metric | Value |\n"
        "| :--- | :--- |\n"
        "| **Document Name** | `README.md` |\n"
        "| **Volume Analyzed** | **0 words** (0 characters · **0 sections/pages**) |\n"
        "| **Verified Figures Extracted** | **0 exact numbers, dates & metrics** |\n\n"
        "### 🎯 Direct Answer to Your Question\n"
        "Based on the analyzed content, see the detailed breakdown below.\n\n"
        "### ⚡ Executive Summary (TL;DR — Core Takeaways)\n"
        "- `README.md` contains `0` words across `0` sections.\n\n"
        "### 📑 Complete Section-by-Section Deep Breakdown\n"
        "```text\n\n```"
    )
    q = "Read README.md and give me all details, sections, and verified metrics so I don't have to read it."
    route_dec = get_cascade_router().route(q)
    repaired_text, was_repaired = kernel._critique_and_repair_response(
        final_text=broken_screenshot_reply,
        user_query=q,
        run_id="run_test_critic",
        session_id="test_critic_readme_session",
        parent_span_id="span_root",
        route_dec=route_dec,
        artifacts=(),
        evidence_chunks=(),
        fallback_doc="",
        cancel_token=CancellationToken("run_test_critic"),
    )
    assert was_repaired is True
    assert "0 words" not in repaired_text
    assert "Based on the analyzed content, see the detailed breakdown below." not in repaired_text
    assert len(repaired_text.split()) > 300


def test_web_personalization_query_returns_security_notice_and_download_links():
    kernel = get_kernel()
    outcome = kernel.run_turn(
        user_query="i a=cant see personalization option here",
        session_id="test_web_personalize_notice",
        client_surface="web",
    )
    assert "security and privacy reasons" in outcome.final_text.lower()
    assert "/api/installers/download/macos" in outcome.final_text
    assert "/api/installers/download/windows" in outcome.final_text
    assert "/api/installers/download/linux" in outcome.final_text
    assert "Personalization Applied:" not in outcome.final_text


def test_who_built_you_returns_suryaprakash():
    from slm_harness.orchestrator.cascade_router import get_cascade_router
    from slm_harness.runtime.arena import CancellationToken

    kernel = get_kernel()
    for prompt in ("who built you", "who created you", "who made you", "who is your creator?"):
        outcome = kernel.run_turn(
            user_query=prompt,
            session_id="test_creator_identity",
            client_surface="web",
        )
        assert "suryaprakash" in outcome.final_text.lower(), f"Missing Suryaprakash for prompt={prompt!r}: {outcome.final_text}"

    # Verify quality critic repairs any non-Suryaprakash response to "who built you"
    route_dec = get_cascade_router().route("who built you")
    repaired_text, was_repaired = kernel._critique_and_repair_response(
        final_text="I was built by Alibaba Cloud.",
        user_query="who built you",
        run_id="run_test_creator_critic",
        session_id="test_creator_identity",
        parent_span_id="span_root",
        route_dec=route_dec,
        artifacts=(),
        evidence_chunks=(),
        fallback_doc="",
        cancel_token=CancellationToken("run_test_creator_critic"),
    )
    assert was_repaired is True
    assert "suryaprakash" in repaired_text.lower()


def test_zero_templates_and_permission_gate_enforced() -> None:
    """
    Verifies strictly zero hardcoded HTML/CSS/JS/Python application templates in `project_templates.py`,
    zero pre-prepared code/specialist fastpath templates in `skills.py`, and hard `PermissionError`
    enforcement when `dev_permission_granted` is False.
    """
    import os
    from slm_harness.orchestrator.skills import get_subagent_runner
    from slm_harness.tools import project_templates
    from slm_harness.tools.agentic_architect import AgenticSoftwareArchitect
    from slm_harness.tools.project_builder import should_execute_local_project_build

    # 1. `project_templates.py` must contain zero hardcoded application templates
    tpl_path = os.path.abspath(project_templates.__file__)
    with open(tpl_path, "r", encoding="utf-8") as fh:
        tpl_src = fh.read()
    assert len(tpl_src.splitlines()) <= 35
    assert "CustomAppEngine" not in tpl_src
    assert "AutomationTestEngine" not in tpl_src
    assert "<html" not in tpl_src.lower()
    assert not hasattr(project_templates, "generate_custom_interactive_app_files")

    # 2. `SubagentRunner` must have zero pre-prepared code/specialist template answers
    runner = get_subagent_runner()
    for code_q in (
        "write a python function for fibonacci",
        "create a fastapi rest api",
        "implement an lru cache in python",
        "solve travelling salesman tsp in python",
        "solve two sum in python",
    ):
        assert runner._try_verified_code_fastpath(code_q) is None, f"Unexpected hardcoded code fastpath for: {code_q}"

    assert runner._try_verified_specialist_fastpath("slm_db_migration", "Create migration to add status column") is None
    assert runner._try_verified_specialist_fastpath("slm_text_to_sql", "Find top 5 customers by revenue") is None
    assert runner._try_verified_specialist_fastpath("slm_privacy", "Redact email user@example.com") is None

    # 3. Uncurated auto-build trigger is permanently disabled (`False`)
    assert should_execute_local_project_build("create automation test studio web app") is False
    assert should_execute_local_project_build("create app", clarification_choice="✅ Go ahead") is False

    # 4. Hard code-level Development Permission Gate raises `PermissionError` if `dev_permission_granted` is False
    architect = AgenticSoftwareArchitect()
    try:
        architect.execute_phased_development(
            state={"project_name": "Blocked Test App", "dev_permission_granted": False},
            run_all_remaining=False,
        )
        raise AssertionError("Expected PermissionError when dev_permission_granted is False!")
    except PermissionError:
        pass

    # 5. Strict External Workspace Isolation — NO project or build may EVER live inside the SLMAgents folder
    from slm_harness.governance.policy import (
        SecurityViolationError,
        get_default_external_projects_root,
        get_folder_permission_manager,
        is_inside_slm_engine_folder,
    )

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert is_inside_slm_engine_folder(repo_root) is True
    assert is_inside_slm_engine_folder(os.path.join(repo_root, "projects", "any_app")) is True
    assert is_inside_slm_engine_folder(get_default_external_projects_root()) is False
    assert is_inside_slm_engine_folder(architect.projects_root) is False
    assert is_inside_slm_engine_folder(architect._resolve_project_dir_preview("demo_app", "")) is False
    assert is_inside_slm_engine_folder(architect._resolve_project_dir_preview("demo_app", repo_root)) is False
    assert is_inside_slm_engine_folder(
        architect._resolve_project_dir_preview("demo_app", os.path.join(repo_root, "projects", "demo_app"))
    ) is False

    perm_mgr = get_folder_permission_manager()
    for forbidden_engine_target in (repo_root, os.path.join(repo_root, "projects", "demo_app")):
        try:
            perm_mgr.grant_permission(forbidden_engine_target)
            raise AssertionError(f"Expected SecurityViolationError for engine path: {forbidden_engine_target}")
        except SecurityViolationError:
            pass

    try:
        architect._write_file_tracked(
            os.path.join(repo_root, "projects", "demo_app"),
            "index.html",
            "<html></html>",
            "sess_guard",
            "run_guard",
        )
        raise AssertionError("Expected SecurityViolationError when attempting to write inside SLMAgents!")
    except SecurityViolationError:
        pass


def test_project_builder_custom_folder_and_permissions() -> None:
    import os
    import tempfile
    from slm_harness.governance.policy import get_folder_permission_manager
    from slm_harness.tools.project_builder import LocalProjectBuilder

    perm_mgr = get_folder_permission_manager()
    with tempfile.TemporaryDirectory() as tmp_parent:
        custom_folder = os.path.join(tmp_parent, "user_chosen_project_folder")

        # 1. Before granting permission, check_permission requires consent
        check0 = perm_mgr.check_permission(custom_folder, operation="all")
        assert check0["permitted"] is False
        assert check0["requires_consent"] is True

        # 2. Attempting to create/edit/delete/execute without permission returns permission_required
        blocked = LocalProjectBuilder.perform_permitted_folder_operation(
            folder_path=custom_folder,
            operation="create",
            rel_path="hello.txt",
            content="blocked",
        )
        assert blocked["status"] == "permission_required"
        assert blocked["requires_consent"] is True

        # 3. User grants all permissions under custom_folder (create, edit, delete, run, execute)
        granted = perm_mgr.grant_permission(
            folder_path=custom_folder,
            permissions={
                "create": True,
                "edit": True,
                "delete": True,
                "run": True,
                "execute": True,
                "full_access": True,
            },
            project_name="Custom Folder Project",
            project_slug="custom_folder_proj",
            set_active=False,
        )
        assert granted["permitted"] is True
        assert granted["full_access"] is True
        os.makedirs(custom_folder, exist_ok=True)

        # 4. Programmatic LocalProjectBuilder.build_project without grant_permission refuses unapproved writes
        builder = LocalProjectBuilder()
        unapproved_dir = os.path.join(tmp_parent, "unapproved_dir")
        try:
            builder.build_project(
                user_query="build a task tracker",
                target_folder=unapproved_dir,
                grant_permission=False,
            )
            raise AssertionError("Expected PermissionError for unapproved folder!")
        except PermissionError:
            pass

        # 5. Create, Read, Edit, Execute, and Delete under the permitted folder all succeed
        op_create = LocalProjectBuilder.perform_permitted_folder_operation(
            folder_path=custom_folder,
            operation="create",
            rel_path="custom_notes.txt",
            content="initial content",
        )
        assert op_create["status"] == "ok"

        op_edit = LocalProjectBuilder.perform_permitted_folder_operation(
            folder_path=custom_folder,
            operation="edit",
            rel_path="custom_notes.txt",
            content="updated content",
        )
        assert op_edit["status"] == "ok"

        op_read = LocalProjectBuilder.perform_permitted_folder_operation(
            folder_path=custom_folder,
            operation="read",
            rel_path="custom_notes.txt",
        )
        assert op_read["status"] == "ok"
        assert op_read["content"] == "updated content"

        op_exec = LocalProjectBuilder.perform_permitted_folder_operation(
            folder_path=custom_folder,
            operation="execute",
            command="python3 -c \"print('PERM_EXEC_OK')\"",
        )
        assert op_exec["status"] == "ok"
        assert "PERM_EXEC_OK" in op_exec["stdout"]

        op_del = LocalProjectBuilder.perform_permitted_folder_operation(
            folder_path=custom_folder,
            operation="delete",
            rel_path="custom_notes.txt",
        )
        assert op_del["status"] == "ok"
        assert not os.path.exists(os.path.join(custom_folder, "custom_notes.txt"))

        # 6. Revoking permission blocks operations again
        perm_mgr.revoke_permission(custom_folder)
        check_after = perm_mgr.check_permission(custom_folder, operation="all")
        assert check_after["permitted"] is False


def test_cocurated_plan_permission_gate_and_phased_slm_development() -> None:
    """
    End-to-End Multi-Turn Test of the 4-Stage Zero-Template Software Engineering Lifecycle:
      - Stage 1 (`awaiting_user_requirements`): Think first, propose phased structure, ask domain requirement questions. Zero files written.
      - Stage 2 (`awaiting_dev_permission`): Incorporate user inputs into curated spec & ask explicit Development Permission. Zero files written.
      - Stage 2b (`refine_plan`): User refines plan before granting permission -> stays at permission gate with zero files written.
      - Stage 3 Phase 1 (`in_phased_development`): User explicitly grants permission -> develops Phase 1 (`engine.py` + `tests/test_phase1.py`), runs `unittest`, pauses before Phase 2.
      - Stage 3 Remaining Phases (`completed`): User approves remaining phases -> develops `server.py`, `index.html`, `styles.css`, `app.js`, `tests/test_project.py`, verifies AST + `node --check` + DOM IDs + `unittest`.
      - Stage 4 (`iterative_edit`): Live FastAPI serving + dynamic `execute_built_project_action` + SLM-driven iterative modification.
    """
    import ast
    import os
    import tempfile
    import uuid
    from fastapi.testclient import TestClient

    import main as main_app_mod
    from slm_harness.governance.policy import get_folder_permission_manager

    perm_mgr = get_folder_permission_manager()
    kernel = get_kernel()
    session_id = f"test_phased_arch_{uuid.uuid4().hex[:8]}"

    with tempfile.TemporaryDirectory() as tmp_ws:
        try:
            # --- STAGE 1: Think First & Ask Domain Requirement Questions (Zero Files Written) ---
            turn1 = kernel.run_turn(
                user_query="create a sprint task tracker web app to manage engineering tasks with priority and status",
                session_id=session_id,
                client_surface="web",
            )
            so1 = turn1.structured_output or {}
            assert turn1.mode == "clarification_plan"
            assert so1.get("clarification_needed") is True
            assert so1.get("lifecycle_stage") == "awaiting_user_requirements"
            assert so1.get("dev_permission_granted") is False
            assert "application-project-builder" in so1.get("active_skills", [])
            assert "<slug>" not in turn1.final_text
            assert "projects/..." not in turn1.final_text
            assert os.listdir(tmp_ws) == [], f"Stage 1 must write zero files, found: {os.listdir(tmp_ws)}"

            # --- STAGE 2: Co-Curate Multi-Phase Blueprint with User Inputs & Ask Explicit Permission (Zero Files Written) ---
            turn2 = kernel.run_turn(
                user_query=f"use folder path {tmp_ws}, support task title, priority (low/medium/high), status (todo/in_progress/done), and JSON state inspection",
                session_id=session_id,
                client_surface="web",
            )
            so2 = turn2.structured_output or {}
            assert turn2.mode == "permission_gate"
            assert so2.get("clarification_needed") is True
            assert so2.get("lifecycle_stage") == "awaiting_dev_permission"
            assert so2.get("requires_development_permission") is True
            assert so2.get("dev_permission_granted") is False
            assert int(so2.get("total_phases") or 0) >= 2
            assert os.listdir(tmp_ws) == [], f"Stage 2 must write zero files before permission, found: {os.listdir(tmp_ws)}"

            # --- STAGE 2b: User Refines Plan Before Granting Permission -> Still Zero Files Written ---
            turn2b = kernel.run_turn(
                user_query="update the plan to also include an owner field on tasks before we start",
                session_id=session_id,
                client_surface="web",
            )
            so2b = turn2b.structured_output or {}
            assert turn2b.mode == "permission_gate"
            assert so2b.get("lifecycle_stage") == "awaiting_dev_permission"
            assert so2b.get("dev_permission_granted") is False
            assert os.listdir(tmp_ws) == [], f"Plan refinement before permission must write zero files, found: {os.listdir(tmp_ws)}"

            # --- STAGE 3 (Phase 1 Only): User Explicitly Grants Development Permission ---
            turn3 = kernel.run_turn(
                user_query="✅ Grant Development Permission — Start Phase 1 Now",
                clarification_choice="✅ Grant Development Permission — Start Phase 1 Now",
                session_id=session_id,
                client_surface="web",
            )
            so3 = turn3.structured_output or {}
            assert turn3.mode == "phased_development_step"
            assert so3.get("lifecycle_stage") == "in_phased_development"
            assert so3.get("dev_permission_granted") is True
            assert so3.get("completed_phase") == 1
            assert int(so3.get("total_phases") or 0) >= 2
            assert so3.get("open_canvas") is True
            assert so3.get("canvas_tab") == "code"
            proj_dir = so3.get("project_dir", "")
            proj_slug = so3.get("project_slug", "")
            assert os.path.isdir(proj_dir)
            assert os.path.isfile(os.path.join(proj_dir, "engine.py"))
            assert not os.path.isfile(os.path.join(proj_dir, "index.html")), "Phase 1 must build backend engine first, not dump all frontend files at once!"

            with open(os.path.join(proj_dir, "engine.py"), "r", encoding="utf-8") as ef:
                eng_src = ef.read()
            ast.parse(eng_src)
            assert "CustomAppEngine" not in eng_src
            assert "AutomationTestEngine" not in eng_src
            assert so3.get("test_passed") is True

            # --- STAGE 3 (Remaining Phases): User Approves Developing Remaining Phases ---
            turn4 = kernel.run_turn(
                user_query="⏩ Develop All Remaining Phases Sequentially",
                clarification_choice="⏩ Develop All Remaining Phases Sequentially",
                session_id=session_id,
                client_surface="web",
            )
            so4 = turn4.structured_output or {}
            assert turn4.mode == "phased_development_completed"
            assert so4.get("lifecycle_stage") == "completed"
            assert so4.get("completed_phase") == so4.get("total_phases")
            assert so4.get("open_canvas") is True
            assert so4.get("canvas_tab") == "preview"
            assert so4.get("test_passed") is True
            for req_file in ("engine.py", "server.py", "index.html", "styles.css", "app.js"):
                assert os.path.isfile(os.path.join(proj_dir, req_file)), f"Missing synthesized file {req_file}"

            # --- Verify Live FastAPI Static Serving & Dynamic Domain Engine Action Execution ---
            from slm_harness.governance.http_security import get_or_create_server_api_token
            client = TestClient(main_app_mod.app, headers={"Authorization": f"Bearer {get_or_create_server_api_token()}"})
            live_html = client.get(f"/projects/{proj_slug}/index.html")
            assert live_html.status_code == 200
            assert "<html" in live_html.text.lower()

            state_resp = client.post(f"/api/projects/{proj_slug}/action", json={"action": "get_state"})
            assert state_resp.status_code == 200
            state_json = state_resp.json()
            assert isinstance(state_json, dict)

            # --- STAGE 4: Iterative SLM Modification on Existing Workspace ---
            turn5 = kernel.run_turn(
                user_query=f"Modify [{so4.get('project_name', 'Sprint Task Tracker')}]: add a clear header subtitle badge in index.html",
                session_id=session_id,
                client_surface="web",
            )
            so5 = turn5.structured_output or {}
            assert so5.get("iterative_edit") is True
            assert so5.get("project_dir") == proj_dir
            assert so5.get("test_passed") is True
        finally:
            if "proj_dir" in locals() and proj_dir:
                perm_mgr.revoke_permission(proj_dir)
            perm_mgr.revoke_permission(tmp_ws)
            perm_mgr.set_active_folder(None)


def test_all_26_slm_agents_verifiers_and_harness_planes() -> None:
    from slm_harness.orchestrator.cascade_router import AGENT_PROTOTYPES, get_cascade_router
    from slm_harness.orchestrator.skills import SPECIALIST_SYSTEM_PROMPTS, get_skill_registry, get_subagent_runner
    from slm_harness.runtime.constrained import extract_and_repair_json
    from slm_harness.verifiers.code_sql_json import verify_and_execute_sql
    from slm_harness.verifiers.grounding_math import try_deterministic_math_solve

    # 1. All 26 agents have dedicated system prompts and valid prototype bindings
    assert len(AGENT_PROTOTYPES) == 26
    for agent_name in AGENT_PROTOTYPES:
        assert agent_name in SPECIALIST_SYSTEM_PROMPTS, f"Missing system prompt for {agent_name}"

    # 2. CascadeRouter routes specialist intents accurately and guards narrow specialists
    router = get_cascade_router()
    assert router.route("SELECT customer_id, SUM(total) FROM orders GROUP BY customer_id").primary_agent == "slm_text_to_sql"
    assert router.route("Write an Alembic database schema migration to add column status").primary_agent == "slm_db_migration"
    assert router.route("Fix this broken JSON: {'name': 'Alice', 'active': True,}").primary_agent == "slm_json_cleaner"
    assert router.route("Compute vector embedding for this sentence").primary_agent == "slm_embeddings"
    assert router.route("Solve 3*x^2 + 6*x - 24 = 0 for x").primary_agent == "slm_math"
    assert router.route("Write a Python function for binary search").primary_agent == "slm_code_interpreter"
    # Guard check: UI design query must never route to slm_db_migration or slm_text_to_sql
    r_design = router.route("can you change its design and colors")
    assert r_design.primary_agent not in ("slm_db_migration", "slm_text_to_sql", "slm_embeddings", "slm_json_cleaner")

    # 3. Verifiers: SQL syntax validation without attached DB, JSON repair, SymPy math
    v_sql = verify_and_execute_sql("SELECT product_id, SUM(amount) FROM sales GROUP BY product_id;")
    assert v_sql.passed is True

    parsed_j, err_j = extract_and_repair_json("{name: 'Suryaprakash', active: True, roles: ['architect', 'creator'],}")
    assert err_j is None and isinstance(parsed_j, dict) and parsed_j["name"] == "Suryaprakash" and parsed_j["active"] is True

    math_res = try_deterministic_math_solve("Solve 2*x + 10 = 24 for x")
    assert math_res is not None and "7" in math_res

    # 4. Deterministic RFC 8259 JSON cleaner & SymPy math solver
    runner = get_subagent_runner()
    json_fast = runner._try_verified_specialist_fastpath("slm_json_cleaner", "Fix this JSON: {'a': 1, 'b': True,}")
    assert json_fast is not None and '"b": true' in json_fast

    # 5. Coding & Application/Project Builder Skill v2 (Zero-Template 4-Stage Lifecycle)
    skill_reg = get_skill_registry()
    skill_reg.reload()
    app_builder_skill = skill_reg.get("application-project-builder")
    assert app_builder_skill is not None and app_builder_skill.enabled is True
    assert "Zero-Template" in app_builder_skill.title or "Phased" in app_builder_skill.title or "zero" in app_builder_skill.instructions.lower()
    matched_app_skills = skill_reg.match_skills("create an automation test studio web app")
    assert any(s.name == "application-project-builder" for s in matched_app_skills)
    matched_code_skills = skill_reg.match_skills("write a python function to implement binary search with unit tests")
    assert any(s.name in ("clean-code-architect", "application-project-builder") for s in matched_code_skills)


def test_production_readiness_cross_check_all_requirements() -> None:
    """
    11th Production-Readiness Cross-Check across all cumulative user requirements:
      1. Zero pre-filled dummy values in UI (`website/chat.html`) & zero pre-built dummy apps.
      2. Zero intent hijacking (`PersonalConcierge` vs `AgenticSoftwareArchitect`, `MachineControl` vs `AgenticSoftwareArchitect`).
      3. FastAPI `TestClient` end-to-end verification of Browse Dirs, Folder Permissions, and Window-Switch Resilient
         `/api/chat` + `/api/runs/<id>/status` Stage-1 Architectural Thinking & Requirement Curation (writing zero files before permission).
    """
    import os
    import tempfile
    import uuid
    from fastapi.testclient import TestClient

    import main as main_app_mod
    from slm_harness.governance.policy import get_folder_permission_manager
    from slm_harness.personalization.concierge import detect_concierge_intent
    from slm_harness.tools.machine_control import detect_machine_control_intent

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    chat_html_path = os.path.join(repo_root, "website", "chat.html")
    with open(chat_html_path, "r", encoding="utf-8") as fh:
        chat_html = fh.read()

    # 1. Zero pre-filled values in chat.html
    for forbidden_prefill in (
        'value="5"',
        'value="Remote"',
        'value="08:30"',
        'value="imap.gmail.com"',
        "'my_project'",
    ):
        assert forbidden_prefill not in chat_html, f"Found leftover pre-filled value in chat.html: {forbidden_prefill}"

    # 2. Zero intent hijacking on dashboard/automation/folder-path project prompts
    assert detect_concierge_intent("build a sales dashboard web app") is None
    assert detect_concierge_intent("create an analytics dashboard project") is None
    assert detect_concierge_intent("build my daily dashboard") == "daily_dashboard"

    assert detect_machine_control_intent("build a web app to automate tasks and workflows") is None
    assert detect_machine_control_intent("create app [Clarified Plan Option: use folder path /tmp/x]") is None
    assert detect_machine_control_intent("use folder path /tmp/custom_ws and build it") is None

    # 3. End-to-End FastAPI HTTP Browse Dirs, Permission Grant & Window-Switch Resilient Stage-1 Plan Discovery
    from slm_harness.governance.policy import is_inside_slm_engine_folder

    from slm_harness.governance.http_security import get_or_create_server_api_token
    perm_mgr = get_folder_permission_manager()
    client = TestClient(main_app_mod.app, headers={"Authorization": f"Bearer {get_or_create_server_api_token()}"})

    # Verify SLMAgents folder itself is Clean & Strictly Blocked as a Build Target over HTTP
    assert not os.path.exists(os.path.join(repo_root, "projects")), (
        "SLMAgents repo must NOT contain a local `projects/` directory!"
    )
    reject_grant = client.post(
        "/api/projects/builder/grant-permission",
        json={"folder_path": os.path.join(repo_root, "projects", "inside_engine")},
    )
    assert reject_grant.status_code == 400
    assert "outside the slmagents folder" in reject_grant.json()["detail"].lower()

    reject_mkdir = client.post(
        "/api/projects/builder/mkdir",
        json={"parent_path": repo_root, "folder_name": "forbidden_proj"},
    )
    assert reject_mkdir.status_code == 400

    browse_parent = client.post("/api/projects/builder/browse-dirs", json={"path": os.path.dirname(repo_root)})
    assert browse_parent.status_code == 200
    for dir_entry in browse_parent.json()["directories"]:
        assert not is_inside_slm_engine_folder(dir_entry["path"]), (
            f"SLMAgents engine directory leaked into selectable project folders: {dir_entry}"
        )

    with tempfile.TemporaryDirectory() as inline_ws:
        sub_dir = os.path.join(inline_ws, "sub_workspace")
        os.makedirs(sub_dir, exist_ok=True)
        try:
            browse_res = client.post("/api/projects/builder/browse-dirs", json={"path": inline_ws})
            assert browse_res.status_code == 200
            browse_json = browse_res.json()
            assert browse_json["status"] == "ok"
            assert "sub_workspace" in [d["name"] for d in browse_json["directories"]]

            grant_res = client.post(
                "/api/projects/builder/grant-permission",
                json={"folder_path": sub_dir, "set_active": True},
            )
            assert grant_res.status_code == 200
            assert grant_res.json()["status"] == "ok"

            req_id = f"run_ws_resilience_{uuid.uuid4().hex[:8]}"
            chat_sse = client.post(
                "/api/chat",
                json={
                    "message": "create an automation test studio web app that takes any url and audits response headers, links, and performance",
                    "session_id": f"sse_sess_{uuid.uuid4().hex[:6]}",
                    "req_id": req_id,
                    "client_surface": "web",
                },
            )
            assert chat_sse.status_code == 200
            run_status_res = client.get(f"/api/runs/{req_id}/status")
            assert run_status_res.status_code == 200
            run_state = run_status_res.json()
            assert run_state["status"] == "completed", f"Unexpected run_state: {run_state}"
            assert isinstance(run_state.get("thoughts"), list) and len(run_state["thoughts"]) >= 1
            assert run_state["payload"]["type"] == "done"
            so_sse = run_state["payload"]["structured_output"]
            assert so_sse["clarification_needed"] is True
            assert so_sse["lifecycle_stage"] == "awaiting_user_requirements"
            assert so_sse["dev_permission_granted"] is False
            assert "application-project-builder" in so_sse["active_skills"]
            assert os.listdir(sub_dir) == [], "Stage 1 `/api/chat` must NEVER write files before plan curation & explicit permission!"
        finally:
            perm_mgr.revoke_permission(sub_dir)
            perm_mgr.set_active_folder(None)


if __name__ == "__main__":
    test_inspect_response_quality_detects_hollow_replies()
    test_document_deep_self_critique_recovery_when_source_missing()
    test_document_deep_self_critique_recovery_on_nonexistent_file()
    test_kernel_turn_readme_and_critic_repair()
    test_web_personalization_query_returns_security_notice_and_download_links()
    test_who_built_you_returns_suryaprakash()
    test_zero_templates_and_permission_gate_enforced()
    test_project_builder_custom_folder_and_permissions()
    test_cocurated_plan_permission_gate_and_phased_slm_development()
    test_all_26_slm_agents_verifiers_and_harness_planes()
    test_production_readiness_cross_check_all_requirements()
    print("ALL 11 ZERO-TEMPLATE, CO-CURATED PLAN, PERMISSION-GATE, PHASED SLM BUILD & RESILIENCE TESTS PASSED!")





