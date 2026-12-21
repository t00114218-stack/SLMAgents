"""
Deep Requirement Thinking & Vertical-Slice Specification Engine (`requirement_reasoner.py`).

Prevents shallow, literal, UI-only or stubbed implementations by reasoning through every user
request across the complete vertical engineering slice BEFORE code generation or refactoring:
  1. Surface Symptom -> Complete End-to-End User Outcome Expansion
  2. Capability Archetype Detection (Binary/Text File Ingestion, Search/Filter/Sort, CRUD Persistence,
     Analytics/Chart/Recommendation Sync, Export/Download, Theme/UX Hygiene, Custom Domain Logic)
  3. Existing Workspace Trap & Contradiction Pre-Scan (competing event listeners, `readAsText` on
     binary files, `Unsupported file format` alerts, `// In a real app...` stubs, shadowed Python methods,
     disconnected client/server state)
  4. Concrete Cross-Layer Implementation Contract & Acceptance Checklist
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass
class RequirementThinkingPlan:
    raw_request: str
    true_user_outcome: str
    capabilities: List[str] = field(default_factory=list)
    requested_file_formats: List[str] = field(default_factory=list)
    workspace_traps: List[str] = field(default_factory=list)
    vertical_slice_contract: List[str] = field(default_factory=list)
    acceptance_criteria: List[str] = field(default_factory=list)
    thought_headline: str = ""

    def to_prompt_block(self) -> str:
        lines: List[str] = [
            "=== END-TO-END REQUIREMENT THINKING & VERTICAL-SLICE CONTRACT (MANDATORY) ===",
            f"True User Outcome: {self.true_user_outcome}",
        ]
        if self.capabilities:
            lines.append(f"Active Capability Slices: {', '.join(self.capabilities)}")
        if self.workspace_traps:
            lines.append("\nEXISTING WORKSPACE TRAPS YOU MUST ELIMINATE:")
            for trap in self.workspace_traps:
                lines.append(f"- [TRAP TO FIX] {trap}")
        if self.vertical_slice_contract:
            lines.append("\nFULL-STACK IMPLEMENTATION REQUIREMENTS (DO NOT STOP AT UI SELECTION):")
            for idx, rule in enumerate(self.vertical_slice_contract, 1):
                lines.append(f"{idx}. {rule}")
        if self.acceptance_criteria:
            lines.append("\nEND-TO-END ACCEPTANCE CRITERIA (ALL MUST HOLD):")
            for ac in self.acceptance_criteria:
                lines.append(f"- [ACCEPTANCE] {ac}")
        lines.append("=== END REQUIREMENT CONTRACT ===")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Workspace Contradiction, Stub & Shadowed-Method Detectors
# ---------------------------------------------------------------------------

_STUB_COMMENT_RE = re.compile(
    r"(?:"
    r"in\s+a\s+real\s+(?:app(?:lication)?|implementation|world|system)"
    r"|for\s+now,?\s+(?:we(?:'ll|\s+will)?\s+)?(?:just\s+)?(?:simulate|log\s+it|mock|skip|placeholder)"
    r"|would\s+require\s+integration\s+with\s+libraries"
    r"|todo:\s*implement"
    r"|placeholder\s+for\s+(?:actual|real)\s+parsing"
    r")",
    re.IGNORECASE,
)

_BINARY_EXTS = (".pdf", ".xlsx", ".xls", ".docx", ".doc", ".pptx", ".png", ".jpg", ".jpeg", ".webp")


def find_duplicate_python_class_methods(py_code: str, rel_path: str = "server.py") -> List[str]:
    """Detects duplicate `def <method>` definitions inside the same Python class where later defs shadow earlier ones."""
    issues: List[str] = []
    if not py_code or not py_code.strip():
        return issues
    try:
        tree = ast.parse(py_code, filename=rel_path)
    except SyntaxError:
        return issues
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            seen: Dict[str, int] = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name in seen:
                        issues.append(
                            f"`{rel_path}` class `{node.name}` defines duplicate `{item.name}()` at line {seen[item.name]} "
                            f"and line {item.lineno} (the second silently overwrites the first — merge into one method)."
                        )
                    else:
                        seen[item.name] = item.lineno
    return issues


def extract_accepted_file_extensions(html_code: str, user_request: str = "") -> List[str]:
    """Extracts normalized extensions (`.pdf`, `.csv`, `.json`, `.xlsx`, etc.) from `<input accept=...>` + user prompt."""
    exts: List[str] = []
    for m in re.finditer(r'\baccept\s*=\s*["\']([^"\']+)["\']', html_code or "", re.IGNORECASE):
        for tok in m.group(1).split(","):
            t = tok.strip().lower()
            if t.startswith(".") and t not in exts:
                exts.append(t)
            elif "pdf" in t and ".pdf" not in exts:
                exts.append(".pdf")
            elif "csv" in t and ".csv" not in exts:
                exts.append(".csv")
            elif "json" in t and ".json" not in exts:
                exts.append(".json")
            elif ("excel" in t or "spreadsheet" in t) and ".xlsx" not in exts:
                exts.append(".xlsx")

    req_l = (user_request or "").lower()
    format_keywords = [
        (r"\bpdfs?\b|\.pdf\b", ".pdf"),
        (r"\bcsvs?\b|\.csv\b", ".csv"),
        (r"\bjsons?\b|\.json\b", ".json"),
        (r"\b(?:excel|xlsx|xls|spreadsheets?)\b", ".xlsx"),
        (r"\b(?:docx|word\s+docs?)\b", ".docx"),
        (r"\b(?:tsv)\b", ".tsv"),
        (r"\b(?:receipt\s+images?|screenshots?|png|jpg|jpeg)\b", ".png"),
    ]
    for pat, ext in format_keywords:
        if re.search(pat, req_l) and ext not in exts:
            exts.append(ext)
    return exts


def find_stub_and_contradiction_issues(
    all_files: Dict[str, str],
    user_instruction: str = "",
) -> List[str]:
    """
    Deterministically detects "immature" partial implementations across HTML, JS, and Python:
      1. Placeholder/simulation stubs (`In a real implementation...`, `For now, just log it...`)
      2. Shadowed duplicate class methods in Python (`def do_POST` defined twice)
      3. HTML `<input accept=".pdf,...">` vs JS `Unsupported file format` / `readAsText` binary file corruption
      4. Competing duplicate upload event listeners where an older handler triggers blocking `alert(...)`
    """
    issues: List[str] = []
    html_combined = "\n".join(v for k, v in sorted(all_files.items()) if k.lower().endswith(".html"))
    html_only_exts = extract_accepted_file_extensions(html_combined, "")
    req_only_exts = extract_accepted_file_extensions("", user_instruction)
    accepted_exts = extract_accepted_file_extensions(html_combined, user_instruction)
    needs_binary = any(ext in _BINARY_EXTS for ext in accepted_exts)

    if req_only_exts and re.search(r'type\s*=\s*["\']file["\']', html_combined, re.I) and html_only_exts:
        missing_in_html = [e for e in req_only_exts if e not in html_only_exts]
        if missing_in_html:
            issues.append(
                f"HTML `<input type=\"file\" accept=\"...\">` omits requested format(s) `{missing_in_html}` (currently `{html_only_exts}`)."
            )

    for rel_p, content in sorted(all_files.items()):
        if not content:
            continue
        if rel_p.endswith(".py") and not rel_p.startswith("tests/"):
            issues.extend(find_duplicate_python_class_methods(content, rel_p))

        if rel_p.endswith((".js", ".py")) and not rel_p.startswith("tests/"):
            m_stub = _STUB_COMMENT_RE.search(content)
            if m_stub:
                issues.append(
                    f"`{rel_p}` contains unimplemented simulation/stub logic (`{m_stub.group(0)[:70]}`) — "
                    "replace all simulated `console.log`/`print` placeholders with real end-to-end processing!"
                )

        if rel_p.endswith(".js"):
            # Check HTML `<input type="file">` vs JS support coherence
            has_file_input = bool(re.search(r'type\s*=\s*["\']file["\']', html_combined, re.I))
            if has_file_input and accepted_exts:
                # Check if JS rejects an extension advertised in `accept="..."` or requested by user
                for m_unsup in re.finditer(
                    r'(?:alert|showNotification|throw\s+new\s+Error)\s*\(\s*["\'`]([^"\'`]*unsupported\s+file[^"\'`]*)["\'`]',
                    content,
                    re.IGNORECASE,
                ):
                    msg_txt = m_unsup.group(1)
                    for ext in accepted_exts:
                        ext_word = ext.lstrip(".").upper()
                        # If `.pdf` is accepted in HTML, yet JS says "Please upload a CSV or JSON file" (omitting PDF) -> contradiction!
                        if ext_word not in msg_txt.upper() and any(
                            other in msg_txt.upper() for other in ("CSV", "JSON", "TXT", "XML")
                        ):
                            issues.append(
                                f"`{rel_p}` rejects `{ext}` files (`{msg_txt}`) even though `{ext}` is required/accepted in HTML! "
                                f"Support `{ext}` end-to-end via Base64 `POST API_URL` `{{action: 'parse_file', filename, content_base64}}`."
                            )
                            break

                if needs_binary:
                    uses_binary_safe = any(
                        tok in content for tok in ("readAsDataURL", "arrayBuffer", "FormData", "parse_file", "/api/upload")
                    )
                    if not uses_binary_safe:
                        issues.append(
                            f"`{rel_p}` lacks binary-safe `readAsDataURL` + `parse_file` ingestion for `{[e for e in accepted_exts if e in _BINARY_EXTS]}` "
                            "(`FileReader.readAsText` or local-only stubs cannot process binary PDF/XLSX/DOCX files!)."
                        )

                # Check for split-brain upload handlers: e.g. `change` on file input + `click` on upload button with blocking `alert`
                has_change_upload = bool(
                    re.search(r"addEventListener\s*\(\s*['\"]change['\"][\s\S]{0,400}?\.files", content)
                )
                has_click_read_text = bool(
                    re.search(r"addEventListener\s*\(\s*['\"]click['\"][\s\S]{0,800}?readAsText", content)
                )
                if has_change_upload and has_click_read_text:
                    issues.append(
                        f"`{rel_p}` defines two conflicting file-upload handlers (`change` listener AND legacy `click` `readAsText` listener) — "
                        "unify into ONE end-to-end handler that processes all accepted file formats!"
                    )

            # Check blocking `alert("Unsupported...")` or `alert("Error...")` UX anti-pattern
            if re.search(r'\balert\s*\(\s*["\'`][^"\'`]*(?:unsupported|error|invalid|failed)', content, re.I):
                issues.append(
                    f"`{rel_p}` uses blocking browser `alert()` for file/input errors — use non-blocking inline `showNotification(..., 'error')` banner and reset loading state cleanly."
                )

    # Check for dead / unwired interactive HTML controls (`<button>`, `<input>`, `<select>`) across the app
    js_combined = "\n".join(v for k, v in sorted(all_files.items()) if k.lower().endswith(".js"))
    if html_combined and js_combined:
        unwired_ctrls = find_unwired_interactive_html_controls(html_combined, js_combined)
        if unwired_ctrls:
            desc_list = [f"{c['tag']}#{c['id'] or '?'} ({c['label']})" for c in unwired_ctrls[:6]]
            issues.append(
                f"HTML defines interactive control(s) {desc_list} with ZERO event handlers or references in JS — "
                "wire every interactive button/input/select end-to-end in `app.js`!"
            )

    # Check JS <-> engine.py payload key alignment
    from .codebase_intel import check_cross_layer_payload_alignment

    for pl_err in check_cross_layer_payload_alignment(all_files):
        if pl_err not in issues:
            issues.append(pl_err)

    return issues


def find_unwired_interactive_html_controls(html_code: str, js_code: str) -> List[Dict[str, str]]:
    """
    Detects dead/unwired `<button>`, `<input>`, and `<select>` controls in `html_code` that have
    zero event bindings or ID/selector references in `js_code` (or inline `<script>`).
    """
    if not html_code:
        return []
    inline_scripts = "\n".join(re.findall(r"<script\b[^>]*>([\s\S]*?)</script\s*>", html_code, flags=re.I))
    combined_js = f"{js_code or ''}\n{inline_scripts}"
    if not combined_js.strip():
        return []

    clean_html = re.sub(r"<!--[\s\S]*?-->|<script\b[^>]*>[\s\S]*?</script\s*>", "", html_code, flags=re.I)

    # Identify `<form>` blocks that already have submit handlers in JS so their child inputs/buttons aren't flagged
    wired_form_spans: List[Tuple[int, int]] = []
    generic_form_wired = bool(re.search(r"querySelector(?:All)?\s*\(\s*['\"]form\b", combined_js))
    for m_form in re.finditer(r"<form\b([^>]*)>([\s\S]*?)</form\s*>", clean_html, flags=re.I):
        f_attrs = m_form.group(1)
        m_fid = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', f_attrs, re.I)
        if generic_form_wired or "onsubmit=" in f_attrs.lower() or (m_fid and m_fid.group(1) in combined_js):
            wired_form_spans.append((m_form.start(), m_form.end()))

    def _inside_wired_form(pos: int) -> bool:
        return any(st <= pos <= en for st, en in wired_form_spans)

    unwired: List[Dict[str, str]] = []
    # 1. Check `<button ...>label</button>`
    for m_btn in re.finditer(r"<button\b([^>]*)>([\s\S]*?)</button\s*>", clean_html, flags=re.I):
        if _inside_wired_form(m_btn.start()):
            continue
        attrs = m_btn.group(1)
        if re.search(r"\bon(?:click|mousedown|pointerdown)\s*=", attrs, re.I):
            continue
        lbl = re.sub(r"<[^>]+>", "", m_btn.group(2)).strip()
        m_id = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        m_cls = re.search(r'\bclass\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        btn_id = m_id.group(1).strip() if m_id else ""
        if btn_id and re.search(rf"['\"#]{re.escape(btn_id)}['\"\b]", combined_js):
            continue
        if m_cls and any(
            c and re.search(rf"\.{re.escape(c)}\b|['\"]{re.escape(c)}['\"]", combined_js)
            for c in m_cls.group(1).split()
        ):
            continue
        if not btn_id and re.search(r"querySelectorAll\s*\(\s*['\"]button['\"]\s*\)", combined_js):
            continue
        unwired.append({"tag": "button", "id": btn_id, "type": "button", "label": lbl[:60] or btn_id or "Button"})

    # 2. Check standalone `<input ...>` and `<select ...>` controls (search boxes, filters, dropdowns, toggles)
    for m_inp in re.finditer(r"<(input|select)\b([^>]*)/?>", clean_html, flags=re.I):
        if _inside_wired_form(m_inp.start()):
            continue
        tag = m_inp.group(1).lower()
        attrs = m_inp.group(2)
        if re.search(r"\bon(?:input|change|keyup|keydown|click)\s*=", attrs, re.I):
            continue
        m_type = re.search(r'\btype\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        itype = (m_type.group(1).lower().strip() if m_type else ("select" if tag == "select" else "text"))
        if itype == "hidden":
            continue
        m_id = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        m_ph = re.search(r'\bplaceholder\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        m_cls = re.search(r'\bclass\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        inp_id = m_id.group(1).strip() if m_id else ""
        if inp_id and re.search(rf"['\"#]{re.escape(inp_id)}['\"\b]", combined_js):
            continue
        if m_cls and any(
            c and re.search(rf"\.{re.escape(c)}\b|['\"]{re.escape(c)}['\"]", combined_js)
            for c in m_cls.group(1).split()
        ):
            continue
        if re.search(rf"input\[type=['\"]?{re.escape(itype)}['\"]?\]|querySelector(?:All)?\s*\(\s*['\"][^'\"]*{tag}", combined_js):
            continue
        label_hint = (m_ph.group(1).strip() if m_ph else "") or inp_id or f"{tag}:{itype}"
        unwired.append({"tag": tag, "id": inp_id, "type": itype, "label": label_hint[:60]})

    return unwired


# ---------------------------------------------------------------------------
# Deep Requirement Reasoner
# ---------------------------------------------------------------------------

def is_capability_or_behavior_request(text: str) -> bool:
    """
    Broad intent detector recognizing BOTH explicit `add/create` requests AND symptom/capability
    requests like `'unable to choose pdfs in the app'`, `'pdf is not supporting'`, `'allow editing'`,
    `'filter transactions'`, `'dark mode'`, `'export csv'`, etc.
    """
    q = (text or "").strip()
    if not q:
        return False
    # Pure visual/blank-screen only reports without any specific feature/file/control capability
    if re.match(r"^(?:ui\s+is\s+blank(?:\s+screen)?(?:\s+now)?|it\s+is\s+still\s+blank|body\s+is\s+still\s+empty[\s.]*ui\s+is\s+still\s+blank)$", q, re.I):
        return False
    return bool(
        re.search(
            r"\b(?:add|create|include|implement|introduce|support(?:ing)?|allow|enable|make\s+it|let\s+me|"
            r"unable\s+to|cannot|can't|doesn't|does\s+not|not\s+allow(?:ed|ing)?|not\s+support(?:ed|ing)?|"
            r"choose|select|upload|import|export|download|parse|process|extract|pdf|pdfs|csv|json|xlsx|excel|docx|"
            r"filter|search|sort|edit|update|delete|remove|rename|replace|convert|refactor|redesign|restyle|"
            r"chart|graph|recommend|categoriz|calculate|theme|dark\s+mode|light\s+mode|toggle|persist|sqlite|storage|"
            r"tab|tabs|modal|sidebar|drawer|shortcut|keyboard|drag|drop|notification|toast|currency|timer|counter|auth|login)\b",
            q,
            re.IGNORECASE,
        )
    )


def analyze_requirement_deeply(
    *,
    user_request: str,
    project_name: str = "Application",
    project_slug: str = "custom_app",
    existing_files: Optional[Dict[str, str]] = None,
    curated_spec: Optional[Dict[str, Any]] = None,
    canvas_observations: Optional[Sequence[str]] = None,
) -> RequirementThinkingPlan:
    """
    Synthesizes a comprehensive `RequirementThinkingPlan` thinking through all implicit downstream
    layers of `user_request` so the harness implements the COMPLETE workflow, not just surface UI.
    """
    req = (user_request or "").strip()
    req_l = req.lower()
    files = existing_files or {}
    html_blob = "\n".join(v for k, v in sorted(files.items()) if k.lower().endswith(".html"))
    eng_code = files.get("engine.py", "")

    exts = extract_accepted_file_extensions(html_blob, req)
    traps = find_stub_and_contradiction_issues(files, req) if files else []

    capabilities: List[str] = []
    contract: List[str] = []
    acceptance: List[str] = []

    # Detect engine action verbs if `engine.py` exists so client-to-engine wiring is exact
    engine_verbs: List[str] = []
    for m_act in re.finditer(r"action\s*==\s*['\"]([A-Za-z0-9_]+)['\"]", eng_code):
        v = m_act.group(1)
        if v not in engine_verbs:
            engine_verbs.append(v)

    # 1. File / Document / Statement Ingestion Slice (PDF, Excel, DOCX, CSV, JSON, Image OCR)
    file_intent = bool(
        exts
        or re.search(
            r"\b(?:file|files|upload|import|pdf|pdfs|csv|json|xlsx|excel|spreadsheet|docx|statement|receipt|attach|choose\s+files?)\b",
            req_l,
        )
    )
    if file_intent:
        capabilities.append("end_to_end_file_ingestion_and_domain_processing")
        if not exts:
            exts = [".pdf", ".csv", ".json", ".xlsx"]
        elif ".pdf" in req_l and ".pdf" not in exts:
            exts.insert(0, ".pdf")
        for std_ext in (".csv", ".json"):
            if std_ext not in exts:
                exts.append(std_ext)
        accept_attr = ",".join(exts)
        contract.extend([
            f"UI Picker (`index.html`): Set `<input type=\"file\" accept=\"{accept_attr}\">` so users can select `{accept_attr}` files cleanly.",
            "Transport & Parsing (`app.js` -> Harness Built-in File Parser): NEVER call `FileReader.readAsText()` on binary formats (`.pdf`, `.xlsx`, `.docx`, images) and NEVER show `alert('Unsupported file format...')`! Read files via `FileReader.readAsDataURL(file)` and `POST` to `API_URL` with `JSON.stringify({ action: 'parse_file', filename: file.name, mime_type: file.type, content_base64: dataUrl })`, which returns `{ status: 'ok', transactions: [...], records: [...], tables: [...], text: '...' }` for PDFs (including multi-column/scanned bank statements), XLSX, DOCX, CSV, TSV, JSON, and images!",
            f"Domain Engine Synchronization (`app.js` -> `{engine_verbs or ['get_state']}`): Feed the extracted `transactions` / `records` directly into the backend domain engine actions via `POST API_URL` (e.g., categorize records AND generate recommendations/analytics), persist state, and render ALL views (records list/table, KPI/balance totals, category & trend charts, and recommendations)!",
            "Single Unified Event Flow & Loading Hygiene: Attach ONE unified upload flow (clicking `#uploadBtn` processes selected `#transactionFile.files`, and selecting files updates filename feedback or auto-processes without duplicate conflicting listeners), always hide `#loading` inside `finally`, and display clear status/record counts via non-blocking `showNotification(...)` instead of `window.alert()`.",
        ])
        acceptance.extend([
            f"Selecting and uploading any `{accept_attr}` file (especially a binary `.pdf` bank statement) extracts real records with ZERO `'Unsupported file format'` alerts.",
            "Extracted records immediately populate the list/table, totals/KPIs, charts, AND domain recommendations.",
            "`#loading` indicator always hides when processing finishes or errors.",
        ])

    # 2. Search / Filter / Sort Slice
    if re.search(r"\b(?:search|filter|sort|query|find|category\s+filter|date\s+range)\b", req_l):
        capabilities.append("live_search_filter_sort")
        contract.extend([
            "Wire live `input` / `change` listeners on search/filter/sort controls so displayed records, summary totals, and charts dynamically reflect the filtered view without losing underlying master state.",
            "Render a clear empty-match message when zero items match the active filter, and restore all items when cleared.",
        ])
        acceptance.append("Typing in search or changing filter/sort immediately updates visible items and summary counts.")

    # 3. CRUD / Item Entry / Edit / Delete Slice
    if re.search(r"\b(?:add\s+(?:item|entry|transaction|record|task|expense)|edit|rename|delete|remove|clear\s+all|manual\s+entry)\b", req_l):
        capabilities.append("stateful_crud_mutations")
        contract.extend([
            "Persist create/edit/delete mutations through `POST API_URL` to `engine.py` (never ephemeral DOM-only edits that vanish on refresh) and re-render all dependent KPIs, charts, and recommendations.",
            "Validate required form fields inline with non-blocking feedback and clear form inputs (`value=\"\"`) after successful submission.",
        ])
        acceptance.append("Adding, editing, or deleting an entry updates both backend `get_state` and all UI panels/charts.")

    # 4. Export / Report Download Slice
    if re.search(r"\b(?:export|download\s+(?:csv|json|markdown|md|report)|save\s+report)\b", req_l):
        capabilities.append("client_report_export")
        contract.append(
            "Implement real client-side `Blob` + `URL.createObjectURL` download generating a well-formatted CSV/JSON/Markdown summary from current processed state (never a dead button or stub)."
        )
        acceptance.append("Clicking Export triggers a real downloadable file containing current processed data.")

    # 5. Theme / Visual Redesign / Responsive Layout Slice
    if re.search(r"\b(?:dark\s*mode|light\s*mode|theme\s*toggle|theme|redesign|restyle|color\s*scheme|palette|modern\s+ui|minimalist|glassmorphism|responsive|mobile)\b", req_l):
        capabilities.append("theme_and_visual_system")
        contract.extend([
            "Use CSS custom properties (`:root` + `[data-theme='dark']` / `[data-theme='light']` or `.dark-mode`) for consistent background, surface, border, primary text, muted text, and accent contrast.",
            "If a theme toggle is requested, wire a clickable toggle button in `index.html` + `app.js` that updates `document.documentElement.dataset.theme` (or `document.body.classList`) and persists preference in `localStorage`.",
        ])
        acceptance.append("UI renders with crisp contrast and zero horizontal overflow on both desktop (1280px) and mobile (390px).")

    # 6. Persistence / SQLite / LocalStorage Slice
    if re.search(r"\b(?:persist|persistence|sqlite|database|survive\s+reload|save\s+to\s+disk|local\s*storage|localstorage)\b", req_l):
        capabilities.append("durable_local_persistence")
        contract.extend([
            "Persist domain state cleanly using Python stdlib `sqlite3` (or JSON file inside the project directory) with `CREATE TABLE IF NOT EXISTS` / atomic saves so data survives reload while still starting empty (`[]`/`{}`) on a fresh workspace.",
            "Ensure unit tests can run cleanly against isolated/in-memory or temporary DB paths without polluting shared state across test methods.",
        ])
        acceptance.append("Mutations persist across `get_state` / restart while fresh instances remain empty and deterministic in tests.")

    # 7. Multi-View Tabs / Navigation / Modals / Interactive UX Slice
    if re.search(r"\b(?:tab|tabs|sidebar|navbar|modal|dialog|drawer|keyboard\s+shortcut|shortcuts|collapsible|pagination|drag\s+and\s+drop|kanban)\b", req_l):
        capabilities.append("interactive_navigation_and_ux")
        contract.append(
            "Wire every tab/modal/sidebar/shortcut trigger cleanly in `app.js` with accessible `aria-*` / active class toggles, visible focus styling, and clean initial view state (no permanently blocking overlays)."
        )
        acceptance.append("All navigation tabs, modals, or interactive view controls switch cleanly with zero JS runtime errors.")

    # 8. Universal Engineering Completeness Rules (Always Active!)
    if not capabilities:
        capabilities.append("full_vertical_feature_delivery")

    contract.extend([
        "ZERO STUBS OR PLACEHOLDERS: Never write `// In a real implementation...`, `// For now, simulate...`, empty `console.log` branches, or duplicate shadowed Python class methods (`def do_POST` twice).",
        "Keep HTML inputs empty at initial load (`value=\"\"`), maintain exact DOM `id` parity between `index.html` and `app.js`, and preserve 100% compatibility with existing `unittest` contracts in `tests/`.",
    ])
    acceptance.append("All automated unit tests (`unittest`) AND live headless Chromium UI + functional interaction probes pass with 0 console/network/dialog errors.")

    # Synthesize human-clear outcome statement
    if file_intent and ".pdf" in exts:
        outcome = (
            f"Enable complete end-to-end selection, binary upload, local OCR/table/statement parsing, domain categorization, "
            f"chart visualization, and recommendation generation for `{', '.join(exts)}` files (including real PDF statements) in {project_name} — "
            "eliminating any CSV/JSON-only blocks or simulated stubs."
        )
    else:
        outcome = (
            f"Deliver a complete, production-grade vertical implementation of \"{req}\" in {project_name} across "
            "HTML controls, JS state/event handlers, backend Python domain logic, dependent charts/KPIs, and automated verification."
        )

    headline = f"Planning implementation for {project_name} ({len(capabilities)} capability area{'s' if len(capabilities) != 1 else ''})..."
    return RequirementThinkingPlan(
        raw_request=req,
        true_user_outcome=outcome,
        capabilities=capabilities,
        requested_file_formats=exts,
        workspace_traps=traps,
        vertical_slice_contract=contract,
        acceptance_criteria=acceptance,
        thought_headline=headline,
    )
