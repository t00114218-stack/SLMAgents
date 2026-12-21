"""
Codebase Intelligence, AST Symbol/Contract Extractor, Cross-Layer Coherence Verifier & Diff Engine
(`codebase_intel.py`).

Gives local Small Language Models coding-agent-grade visibility over any project workspace without
blowing token budgets or losing file middles:
  1. Python AST Contract Extraction (`engine.py` classes, `__init__` state, `handle_action` verbs,
     exact input payload keys read, and exact returned dict keys).
  2. HTTP Server Route & Static Serving Inspection (`server.py` / `app.py`).
  3. HTML DOM / Form / Control / Asset / CSS Class Map (`index.html`).
  4. CSS Custom Properties, Theme Selectors & Component Rules (`styles.css`).
  5. JavaScript State, Functions, DOM Refs, Event Listeners & API Calls (`app.js`).
  6. Cross-Layer Coherence Checks (JS payload keys vs Engine expected keys, unwired controls, query strings).
  7. Unified Diff & Line Delta Generator for human-readable coding-agent change reports.
"""

from __future__ import annotations

import ast
import difflib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Python AST Engine & Server Contract Extraction
# ---------------------------------------------------------------------------

def _collect_dict_keys_from_node(node: ast.AST) -> List[str]:
    """Collects literal string keys from an `ast.Dict` or return statements inside an AST subtree."""
    keys: List[str] = []
    if isinstance(node, ast.Dict):
        for k in node.keys:
            if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value not in keys:
                keys.append(k.value)
        return keys
    for sub in ast.walk(node):
        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
            for k in sub.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value not in keys:
                    keys.append(k.value)
    return keys


def _collect_payload_keys_from_branch(
    stmts: Sequence[ast.stmt],
    payload_var_names: Set[str],
    class_methods: Dict[str, ast.FunctionDef],
) -> Tuple[List[str], List[str], List[str]]:
    """
    Walks a `handle_action` branch body and extracts:
      - `input_keys`: keys read via `payload.get('k')` or `payload['k']`
      - `return_keys`: literal dict keys returned directly or via called `self.<helper>(...)`
      - `helpers_called`: names of `self.<method>()` invoked inside this branch
    """
    input_keys: List[str] = []
    return_keys: List[str] = []
    helpers_called: List[str] = []

    def _scan_nodes(nodes: Sequence[ast.AST]) -> None:
        for st in nodes:
            for sub in ast.walk(st):
                # payload.get('key') or data.get('key')
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in payload_var_names
                    and sub.args
                    and isinstance(sub.args[0], ast.Constant)
                    and isinstance(sub.args[0].value, str)
                ):
                    k = sub.args[0].value
                    if k != "action" and k not in input_keys:
                        input_keys.append(k)
                # payload['key']
                elif (
                    isinstance(sub, ast.Subscript)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id in payload_var_names
                    and isinstance(sub.slice, ast.Constant)
                    and isinstance(sub.slice.value, str)
                ):
                    k = sub.slice.value
                    if k != "action" and k not in input_keys:
                        input_keys.append(k)
                # Direct `return {...}`
                elif isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                    for rk in _collect_dict_keys_from_node(sub.value):
                        if rk not in return_keys:
                            return_keys.append(rk)
                # Helper call `self._foo(...)`
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "self"
                    and sub.func.attr != "handle_action"
                ):
                    hname = sub.func.attr
                    if hname not in helpers_called:
                        helpers_called.append(hname)

    _scan_nodes(stmts)

    # Also inspect called helper methods (1 level deep) for additional payload reads & return keys
    for hname in helpers_called:
        h_node = class_methods.get(hname)
        if h_node is None:
            continue
        h_param_names = {a.arg for a in h_node.args.args if a.arg != "self"}
        for rk in _collect_dict_keys_from_node(h_node):
            if rk not in return_keys:
                return_keys.append(rk)
        for sub in ast.walk(h_node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "get"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in (h_param_names | payload_var_names)
                and sub.args
                and isinstance(sub.args[0], ast.Constant)
                and isinstance(sub.args[0].value, str)
            ):
                k = sub.args[0].value
                if k != "action" and k not in input_keys:
                    input_keys.append(k)
        # Include positional parameter names when method isn't taking a raw `payload`/`data` dict
        for p_arg in h_node.args.args:
            if p_arg.arg not in ("self", "payload", "data", "req", "body") and p_arg.arg not in input_keys:
                if "params" in input_keys or not input_keys:
                    input_keys.append(p_arg.arg)

    return input_keys, return_keys, helpers_called


def _extract_action_names_from_test(test_node: ast.AST) -> List[str]:
    """Extracts action string literal(s) tested in `if action == 'x':` or `if action in ('x', 'y'):`."""
    names: List[str] = []
    if isinstance(test_node, ast.Compare):
        for comp in test_node.comparators:
            if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                if comp.value != "action" and comp.value not in names:
                    names.append(comp.value)
            elif isinstance(comp, (ast.Tuple, ast.List, ast.Set)):
                for elt in comp.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        if elt.value != "action" and elt.value not in names:
                            names.append(elt.value)
    elif isinstance(test_node, ast.BoolOp):
        for val in test_node.values:
            for nm in _extract_action_names_from_test(val):
                if nm not in names:
                    names.append(nm)
    return names


def extract_python_engine_contract(code: str, rel_path: str = "engine.py") -> Dict[str, Any]:
    """
    Extracts exact Python AST metadata from `engine.py` (or any backend module):
    classes, `__init__` state fields, methods with signatures, and every `handle_action` action
    with its exact input keys and returned dictionary keys.
    """
    result: Dict[str, Any] = {
        "file": rel_path,
        "syntax_ok": False,
        "classes": [],
        "functions": [],
        "state_attrs": [],
        "actions": [],
        "imports": [],
    }
    if not (code or "").strip():
        return result
    try:
        tree = ast.parse(code, filename=rel_path)
        result["syntax_ok"] = True
    except SyntaxError as exc:
        result["syntax_error"] = f"line {exc.lineno}: {exc.msg}"
        return result

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                result["imports"].append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            result["imports"].append(node.module)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args_sig = [a.arg for a in node.args.args]
            result["functions"].append(f"{node.name}({', '.join(args_sig)})")
        elif isinstance(node, ast.ClassDef):
            cls_methods: Dict[str, ast.FunctionDef] = {}
            method_sigs: List[str] = []
            state_attrs: List[str] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if isinstance(item, ast.FunctionDef):
                        cls_methods[item.name] = item
                    args_sig = [a.arg for a in item.args.args]
                    method_sigs.append(f"{item.name}({', '.join(args_sig)})")
                    if item.name == "__init__":
                        for sub in ast.walk(item):
                            if (
                                isinstance(sub, ast.Attribute)
                                and isinstance(sub.value, ast.Name)
                                and sub.value.id == "self"
                                and isinstance(sub.ctx, ast.Store)
                                and sub.attr not in state_attrs
                            ):
                                state_attrs.append(sub.attr)

            result["classes"].append({"name": node.name, "methods": method_sigs, "state_attrs": state_attrs})
            for sa in state_attrs:
                if sa not in result["state_attrs"]:
                    result["state_attrs"].append(sa)

            ha_node = cls_methods.get("handle_action")
            if ha_node is not None:
                payload_vars: Set[str] = {"payload", "data", "body", "req"}
                for arg in ha_node.args.args:
                    if arg.arg != "self":
                        payload_vars.add(arg.arg)
                # Detect aliases like `data = payload or {}`
                for sub in ha_node.body:
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                        src_seg = ast.get_source_segment(code, sub.value) or ""
                        if any(pv in src_seg for pv in list(payload_vars)):
                            payload_vars.add(sub.targets[0].id)

                actions_seen: Dict[str, Dict[str, Any]] = {}

                def _walk_if_chain(if_node: ast.If) -> None:
                    act_names = _extract_action_names_from_test(if_node.test)
                    if act_names:
                        # Exclude nested `if` branches only when inspecting top-level action dispatch
                        in_keys, ret_keys, helpers = _collect_payload_keys_from_branch(
                            if_node.body, payload_vars, cls_methods
                        )
                        for aname in act_names:
                            if aname not in actions_seen:
                                actions_seen[aname] = {
                                    "action": aname,
                                    "input_keys": in_keys,
                                    "return_keys": ret_keys,
                                    "helpers": helpers,
                                }
                    for ostmt in if_node.orelse:
                        if isinstance(ostmt, ast.If):
                            _walk_if_chain(ostmt)

                for stmt in ha_node.body:
                    if isinstance(stmt, ast.If):
                        _walk_if_chain(stmt)
                    elif isinstance(stmt, ast.Try):
                        for tstmt in stmt.body:
                            if isinstance(tstmt, ast.If):
                                _walk_if_chain(tstmt)
                    # Dict dispatch table: `handlers = {'add': self._add, ...}`
                    elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict):
                        for k_n, v_n in zip(stmt.value.keys, stmt.value.values):
                            if isinstance(k_n, ast.Constant) and isinstance(k_n.value, str):
                                aname = k_n.value
                                h_list: List[str] = []
                                ret_k: List[str] = []
                                in_k: List[str] = []
                                if isinstance(v_n, ast.Attribute) and isinstance(v_n.value, ast.Name) and v_n.value.id == "self":
                                    h_list.append(v_n.attr)
                                    h_fn = cls_methods.get(v_n.attr)
                                    if h_fn is not None:
                                        in_k, ret_k, _ = _collect_payload_keys_from_branch(
                                            h_fn.body, payload_vars | {a.arg for a in h_fn.args.args}, cls_methods
                                        )
                                if aname not in actions_seen:
                                    actions_seen[aname] = {
                                        "action": aname,
                                        "input_keys": in_k,
                                        "return_keys": ret_k,
                                        "helpers": h_list,
                                    }

                result["actions"].extend(actions_seen.values())

    # Module-level handle_action fallback
    if not result["actions"]:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "handle_action":
                payload_vars = {a.arg for a in node.args.args} | {"payload", "data"}
                for stmt in node.body:
                    if isinstance(stmt, ast.If):
                        for aname in _extract_action_names_from_test(stmt.test):
                            in_k, ret_k, _ = _collect_payload_keys_from_branch(stmt.body, payload_vars, {})
                            result["actions"].append(
                                {"action": aname, "input_keys": in_k, "return_keys": ret_k, "helpers": []}
                            )

    return result


def extract_server_contract(code: str, rel_path: str = "server.py") -> Dict[str, Any]:
    """Inspects `server.py` routes, query-string handling, and server style."""
    if not (code or "").strip():
        return {"file": rel_path, "present": False}
    routes = sorted(set(re.findall(r"""['"](/[A-Za-z0-9_./:\-<>]*)['"]""", code)))
    api_routes = [r for r in routes if r.startswith("/api/")]
    uses_urlparse = bool(re.search(r"\burlparse\b|\bsplit\s*\(\s*['\"]\?['\"]", code))
    has_main_guard = bool(re.search(r"""if\s+__name__\s*==\s*['"]__main__['"]\s*:""", code))
    uses_flask = bool(re.search(r"^\s*(?:from\s+flask\b|import\s+flask\b)", code, re.M))
    uses_stdlib = bool(re.search(r"\bBaseHTTPRequestHandler\b|\bSimpleHTTPRequestHandler\b", code))
    return {
        "file": rel_path,
        "present": True,
        "framework": "flask" if uses_flask else ("stdlib_http" if uses_stdlib else "custom"),
        "api_routes": api_routes[:16],
        "uses_urlparse": uses_urlparse,
        "has_main_guard": has_main_guard,
    }


# ---------------------------------------------------------------------------
# 2. HTML, CSS & JavaScript Structural Extractors
# ---------------------------------------------------------------------------

def extract_html_ui_map(html_code: str, rel_path: str = "index.html") -> Dict[str, Any]:
    """Extracts DOM IDs, forms, interactive controls, sections, CSS classes, and linked local assets."""
    if not (html_code or "").strip():
        return {"file": rel_path, "present": False}

    clean = re.sub(r"<!--[\s\S]*?-->|<script\b[^>]*>[\s\S]*?</script\s*>", "", html_code, flags=re.I)
    m_title = re.search(r"<title\b[^>]*>([\s\S]*?)</title\s*>", clean, re.I)
    title = re.sub(r"\s+", " ", m_title.group(1)).strip() if m_title else ""

    dom_ids = sorted(set(re.findall(r'\bid\s*=\s*["\']([^"\']+)["\']', clean)))
    classes: List[str] = []
    seen_cls: Set[str] = set()
    for m_cls in re.finditer(r'\bclass\s*=\s*["\']([^"\']+)["\']', clean):
        for c in m_cls.group(1).split():
            if c and c not in seen_cls:
                seen_cls.add(c)
                classes.append(c)

    controls: List[Dict[str, str]] = []
    for m_btn in re.finditer(r"<button\b([^>]*)>([\s\S]*?)</button\s*>", clean, re.I):
        attrs = m_btn.group(1)
        m_id = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        lbl = re.sub(r"<[^>]+>", "", m_btn.group(2)).strip()[:50]
        controls.append({"tag": "button", "id": m_id.group(1) if m_id else "", "label": lbl})
    for m_inp in re.finditer(r"<(input|select|textarea)\b([^>]*)/?>", clean, re.I):
        tag = m_inp.group(1).lower()
        attrs = m_inp.group(2)
        m_id = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        m_t = re.search(r'\btype\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        m_ph = re.search(r'\bplaceholder\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        itype = m_t.group(1).lower() if m_t else tag
        if itype == "hidden":
            continue
        controls.append({
            "tag": tag,
            "type": itype,
            "id": m_id.group(1) if m_id else "",
            "label": (m_ph.group(1)[:50] if m_ph else ""),
        })

    headings = [
        re.sub(r"<[^>]+>", "", h).strip()[:60]
        for h in re.findall(r"<h[1-3]\b[^>]*>([\s\S]*?)</h[1-3]\s*>", clean, re.I)
    ]
    canvases = re.findall(r"<canvas\b[^>]*\bid\s*=\s*[\"']([^\"']+)[\"']", clean, re.I)
    assets = re.findall(r'(?:<link\b[^>]*\bhref|<script\b[^>]*\bsrc)\s*=\s*["\']([^"\']+)["\']', html_code, re.I)

    return {
        "file": rel_path,
        "present": True,
        "title": title,
        "headings": [h for h in headings if h][:10],
        "dom_ids": dom_ids,
        "controls": controls[:30],
        "canvases": canvases,
        "classes": classes[:45],
        "assets": assets,
    }


def extract_css_summary(css_code: str, rel_path: str = "styles.css") -> Dict[str, Any]:
    """Extracts CSS custom properties, theme selectors, and primary class/ID selectors."""
    if not (css_code or "").strip():
        return {"file": rel_path, "present": False}
    vars_found = sorted(set(re.findall(r"(--[A-Za-z0-9_\-]+)\s*:", css_code)))
    has_dark_theme = bool(re.search(r"data-theme\s*=\s*['\"]?(?:dark|light)|\.dark-mode|\.light-mode|prefers-color-scheme", css_code, re.I))
    selectors = []
    seen_sel: Set[str] = set()
    for m in re.finditer(r"(?:^|\n)\s*([.#@][A-Za-z0-9_\-:\[\]= \"'(),>+~]{1,48})\s*\{", css_code):
        sel = m.group(1).strip()
        if sel not in seen_sel:
            seen_sel.add(sel)
            selectors.append(sel)
    return {
        "file": rel_path,
        "present": True,
        "custom_vars": vars_found[:20],
        "has_theme_switching": has_dark_theme,
        "top_selectors": selectors[:35],
    }


def extract_js_behavior_map(js_code: str, rel_path: str = "app.js") -> Dict[str, Any]:
    """
    Extracts JS functions, state variables, DOM IDs referenced, event bindings, and every
    backend action dispatch `{ action: '...', key1: ..., key2: ... }` with its literal keys!
    """
    if not (js_code or "").strip():
        return {"file": rel_path, "present": False}

    functions: List[str] = []
    seen_fn: Set[str] = set()
    for m in re.finditer(r"\b(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]*)\)", js_code):
        sig = f"{m.group(1)}({m.group(2).strip()[:40]})"
        if m.group(1) not in seen_fn:
            seen_fn.add(m.group(1))
            functions.append(sig)
    for m in re.finditer(r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?\(([^)]*)\)\s*=>", js_code):
        sig = f"{m.group(1)}({m.group(2).strip()[:40]})"
        if m.group(1) not in seen_fn:
            seen_fn.add(m.group(1))
            functions.append(sig)

    dom_refs = sorted(
        set(re.findall(r"""getElementById\(\s*['"]([^'"]+)['"]\s*\)""", js_code))
        | set(re.findall(r"""querySelector\(\s*['"]#([A-Za-z0-9_\-]+)['"]\s*\)""", js_code))
    )

    # Extract `{ action: 'foo', bar: ..., baz }` object literals sent to backend
    dispatched_actions: List[Dict[str, Any]] = []
    seen_act_keys: Set[Tuple[str, Tuple[str, ...]]] = set()
    for m_obj in re.finditer(
        r"\{[^{}]{0,420}?(?:\baction|['\"]action['\"])\s*:\s*['\"]([A-Za-z0-9_\-]{2,40})['\"][^{}]{0,420}?\}",
        js_code,
        re.DOTALL,
    ):
        obj_txt = m_obj.group(0)
        act_name = m_obj.group(1)
        # Extract top-level property names from the object literal
        keys_found: List[str] = []
        # Key: value pairs (`foo: bar` or `'foo': bar`)
        for km in re.finditer(r"""(?:[{,]\s*)(?:['"]([A-Za-z0-9_\-]+)['"]|([A-Za-z_$][A-Za-z0-9_$]*))\s*(?::|(?=[,}]))""", obj_txt):
            k = (km.group(1) or km.group(2) or "").strip()
            if k and k != "action" and k not in keys_found:
                keys_found.append(k)
        sig_t = (act_name, tuple(sorted(keys_found)))
        if sig_t not in seen_act_keys:
            seen_act_keys.add(sig_t)
            dispatched_actions.append({"action": act_name, "payload_keys": keys_found})

    # Also capture `callAction('foo', { ... })` helper patterns
    for m_ca in re.finditer(r"""\b(?:callAction|apiAction|sendAction)\(\s*['"]([A-Za-z0-9_\-]{2,40})['"]""", js_code):
        an = m_ca.group(1)
        if not any(d["action"] == an for d in dispatched_actions):
            dispatched_actions.append({"action": an, "payload_keys": []})

    events_bound = sorted(set(re.findall(r"""addEventListener\(\s*['"]([A-Za-z]+)['"]""", js_code)))

    return {
        "file": rel_path,
        "present": True,
        "has_api_url": bool(re.search(r"\bAPI_URL\b", js_code)),
        "functions": functions[:30],
        "dom_refs": dom_refs,
        "events_bound": events_bound,
        "dispatched_actions": dispatched_actions,
    }


def extract_test_map(files_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Extracts test files, test classes, and `def test_*` methods."""
    tests_info: List[Dict[str, Any]] = []
    for rel_p in sorted(files_map.keys()):
        if not rel_p.endswith(".py"):
            continue
        if not (rel_p.startswith("tests/") or os.path.basename(rel_p).startswith("test_")):
            continue
        src = files_map[rel_p] or ""
        methods: List[str] = []
        try:
            tree = ast.parse(src, filename=rel_p)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    methods.append(node.name)
        except SyntaxError:
            methods = re.findall(r"\bdef\s+(test_[A-Za-z0-9_]+)\s*\(", src)
        tests_info.append({"file": rel_p, "tests": methods})
    return tests_info


# ---------------------------------------------------------------------------
# 3. Unified ProjectArchitectureMap & Cross-Layer Contract Verifier
# ---------------------------------------------------------------------------

@dataclass
class ProjectArchitectureMap:
    project_name: str
    project_slug: str
    files_summary: List[Dict[str, Any]] = field(default_factory=list)
    engine_contracts: List[Dict[str, Any]] = field(default_factory=list)
    server_contract: Dict[str, Any] = field(default_factory=dict)
    html_maps: List[Dict[str, Any]] = field(default_factory=list)
    css_maps: List[Dict[str, Any]] = field(default_factory=list)
    js_maps: List[Dict[str, Any]] = field(default_factory=list)
    tests_map: List[Dict[str, Any]] = field(default_factory=list)
    recent_history: List[str] = field(default_factory=list)

    def all_engine_actions(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for ec in self.engine_contracts:
            for act in ec.get("actions") or []:
                aname = act.get("action")
                if aname and aname not in out:
                    out[aname] = act
        return out

    def all_html_dom_ids(self) -> List[str]:
        ids: Set[str] = set()
        for hm in self.html_maps:
            ids.update(hm.get("dom_ids") or [])
        return sorted(ids)

    def all_html_classes(self) -> List[str]:
        out: List[str] = []
        seen: Set[str] = set()
        for hm in self.html_maps:
            for c in hm.get("classes") or []:
                if c not in seen:
                    seen.add(c)
                    out.append(c)
        return out

    def to_architect_brief(self, max_chars: int = 3800) -> str:
        """
        Renders a crystal-clear, token-efficient architectural blueprint of the ENTIRE workspace
        so 4B/8B SLMs never guess action names, payload keys, response keys, or DOM IDs.
        """
        lines: List[str] = [
            f"=== CODEBASE ARCHITECTURE MAP: {self.project_name} (`{self.project_slug}`) ===",
            "Files on disk: "
            + ", ".join(f"`{f['path']}` ({f['lines']}L)" for f in self.files_summary[:25]),
        ]

        for ec in self.engine_contracts:
            if not ec.get("classes") and not ec.get("actions"):
                continue
            cls_desc = ", ".join(
                f"{c['name']} [state: {', '.join(c['state_attrs'][:8]) or 'none'}]"
                for c in ec.get("classes", [])
            )
            lines.append(f"\n[Backend `{ec['file']}`] {cls_desc}")
            acts = ec.get("actions") or []
            if acts:
                lines.append("  Exact `handle_action` Contract:")
                for a in acts[:16]:
                    ik = ", ".join(a.get("input_keys") or []) or "(none)"
                    rk = ", ".join(a.get("return_keys") or []) or "dict"
                    lines.append(f"  - action='{a['action']}' | reads keys: [{ik}] -> returns keys: [{rk}]")

        if self.server_contract.get("present"):
            sc = self.server_contract
            lines.append(
                f"\n[Server `{sc['file']}`] framework={sc['framework']}, "
                f"routes={sc.get('api_routes')}, urlparse={sc.get('uses_urlparse')}, main_guard={sc.get('has_main_guard')}"
            )

        for hm in self.html_maps:
            if not hm.get("present"):
                continue
            lines.append(f"\n[HTML `{hm['file']}`] title='{hm.get('title', '')}'")
            if hm.get("dom_ids"):
                lines.append(f"  Exact DOM IDs ({len(hm['dom_ids'])}): {hm['dom_ids']}")
            ctrls = hm.get("controls") or []
            if ctrls:
                c_fmt = ", ".join(
                    f"{c['tag']}#{c['id'] or '?'}({c.get('type') or c.get('label') or ''})"
                    for c in ctrls[:18]
                )
                lines.append(f"  Interactive Controls: {c_fmt}")
            if hm.get("classes"):
                lines.append(f"  CSS Classes Used: {', '.join(hm['classes'][:25])}")

        for cm in self.css_maps:
            if not cm.get("present"):
                continue
            lines.append(
                f"\n[CSS `{cm['file']}`] theme_switch={cm.get('has_theme_switching')}, "
                f"vars={cm.get('custom_vars', [])[:10]}"
            )

        for jm in self.js_maps:
            if not jm.get("present"):
                continue
            lines.append(f"\n[JS `{jm['file']}`] functions={jm.get('functions', [])[:16]}")
            if jm.get("dispatched_actions"):
                da_str = ", ".join(
                    f"{d['action']}({','.join(d.get('payload_keys') or [])})"
                    for d in jm["dispatched_actions"][:12]
                )
                lines.append(f"  Backend Actions Dispatched: {da_str}")

        if self.tests_map:
            t_str = "; ".join(f"`{t['file']}`: {t['tests'][:6]}" for t in self.tests_map[:6])
            lines.append(f"\n[Tests] {t_str}")

        if self.recent_history:
            lines.append("\n[Recent User Modifications]")
            for rh in self.recent_history[-4:]:
                lines.append(f"  - {rh}")

        lines.append("=== END CODEBASE MAP ===")
        joined = "\n".join(lines)
        return joined[:max_chars]


def build_project_architecture_map(
    files_map: Dict[str, str],
    project_name: str = "Custom App",
    project_slug: str = "custom_app",
    saved_spec: Optional[Dict[str, Any]] = None,
) -> ProjectArchitectureMap:
    """Builds a complete lossless `ProjectArchitectureMap` from the workspace files on disk."""
    files_summary: List[Dict[str, Any]] = []
    engine_contracts: List[Dict[str, Any]] = []
    server_contract: Dict[str, Any] = {}
    html_maps: List[Dict[str, Any]] = []
    css_maps: List[Dict[str, Any]] = []
    js_maps: List[Dict[str, Any]] = []

    for rel_p in sorted((files_map or {}).keys()):
        txt = files_map[rel_p] or ""
        files_summary.append({
            "path": rel_p,
            "lines": txt.count("\n") + 1,
            "chars": len(txt),
        })
        low = rel_p.lower()
        base = os.path.basename(low)
        if low.endswith(".py") and not rel_p.startswith("tests/") and not base.startswith("test_"):
            if base in ("server.py", "app.py"):
                server_contract = extract_server_contract(txt, rel_p)
            else:
                engine_contracts.append(extract_python_engine_contract(txt, rel_p))
        elif low.endswith(".html"):
            html_maps.append(extract_html_ui_map(txt, rel_p))
        elif low.endswith(".css"):
            css_maps.append(extract_css_summary(txt, rel_p))
        elif low.endswith(".js"):
            js_maps.append(extract_js_behavior_map(txt, rel_p))

    recent_history: List[str] = []
    if isinstance(saved_spec, dict):
        for item in (saved_spec.get("modification_history") or [])[-5:]:
            if isinstance(item, dict) and item.get("instruction"):
                cf = ", ".join(item.get("changed_files") or [])
                recent_history.append(f"{str(item['instruction'])[:120]} (files: {cf or 'none'})")

    return ProjectArchitectureMap(
        project_name=project_name,
        project_slug=project_slug,
        files_summary=files_summary,
        engine_contracts=engine_contracts,
        server_contract=server_contract,
        html_maps=html_maps,
        css_maps=css_maps,
        js_maps=js_maps,
        tests_map=extract_test_map(files_map or {}),
        recent_history=recent_history,
    )


def check_cross_layer_payload_alignment(files_map: Dict[str, str]) -> List[str]:
    """
    Detects subtle JS <-> `engine.py` payload key mismatches where `app.js` sends keys that
    `engine.py` never reads for that action (a top silent bug in SLM-built apps!).
    """
    issues: List[str] = []
    eng_code = (files_map or {}).get("engine.py", "")
    if not eng_code.strip():
        return issues

    eng_contract = extract_python_engine_contract(eng_code, "engine.py")
    action_map = {a["action"]: a for a in eng_contract.get("actions") or [] if a.get("action")}
    if not action_map:
        return issues

    builtin_actions = {"get_state", "health", "ping", "parse_file", "ingest_file", "extract_file", "upload_file"}

    for rel_p, js_code in sorted((files_map or {}).items()):
        if not rel_p.lower().endswith(".js") or not (js_code or "").strip():
            continue
        jmap = extract_js_behavior_map(js_code, rel_p)
        for disp in jmap.get("dispatched_actions") or []:
            act = disp.get("action", "")
            sent_keys = [k for k in (disp.get("payload_keys") or []) if k != "action"]
            if not act or act in builtin_actions or act not in action_map:
                continue
            expected_keys = list(action_map[act].get("input_keys") or [])
            # Only flag when BOTH sides explicitly enumerate concrete keys (not generic `params` or empty)
            if not sent_keys or not expected_keys or "params" in expected_keys or "params" in sent_keys:
                continue
            exp_set = set(expected_keys)
            sent_set = set(sent_keys)
            # If ZERO overlap between keys JS sends and keys engine.py reads -> definite contract mismatch!
            if not (exp_set & sent_set):
                issues.append(
                    f"Cross-layer payload mismatch for action `{act}`: `{rel_p}` sends keys {sorted(sent_set)}, "
                    f"but `engine.py` reads keys {sorted(exp_set)} — align frontend payload keys with `engine.py`!"
                )
    return issues


# ---------------------------------------------------------------------------
# 4. Line-Numbered File Formatter & Unified Diff Summary
# ---------------------------------------------------------------------------

def format_file_with_line_numbers(content: str, max_chars: int = 12000) -> str:
    """Formats a source file verbatim with line numbers (`1 | ...`) up to `max_chars`."""
    raw = content or ""
    lines = raw.splitlines()
    if len(raw) <= max_chars:
        return "\n".join(f"{i:>4} | {ln}" for i, ln in enumerate(lines, 1))

    # Smart head+tail window preserving 70% head / 30% tail with exact line numbers
    head_budget = int(max_chars * 0.68)
    tail_budget = max(800, max_chars - head_budget - 80)
    head_out: List[str] = []
    used = 0
    for i, ln in enumerate(lines, 1):
        row = f"{i:>4} | {ln}"
        if used + len(row) + 1 > head_budget and head_out:
            break
        head_out.append(row)
        used += len(row) + 1

    tail_out: List[str] = []
    used_t = 0
    total_n = len(lines)
    for rev_idx in range(total_n, len(head_out), -1):
        row = f"{rev_idx:>4} | {lines[rev_idx - 1]}"
        if used_t + len(row) + 1 > tail_budget and tail_out:
            break
        tail_out.append(row)
        used_t += len(row) + 1
    tail_out.reverse()
    omitted = total_n - len(head_out) - len(tail_out)
    return "\n".join(head_out) + f"\n     | ... ({omitted} middle lines omitted) ...\n" + "\n".join(tail_out)


def compute_workspace_diff_summary(
    before_files: Dict[str, str],
    after_files: Dict[str, str],
    changed_paths: Sequence[str],
    max_diff_lines_per_file: int = 36,
) -> Dict[str, Any]:
    """
    Computes exact `+added / -removed` counts and clean unified diffs across modified/created/deleted files.
    """
    per_file: List[Dict[str, Any]] = []
    total_added = 0
    total_removed = 0
    diff_blocks: List[str] = []

    for rel_p in sorted(set(changed_paths)):
        old_txt = before_files.get(rel_p)
        new_txt = after_files.get(rel_p)
        if old_txt is None and new_txt is not None:
            status = "created"
            new_lns = new_txt.splitlines()
            added = len(new_lns)
            removed = 0
            if new_lns:
                created_diff = [f"--- /dev/null", f"+++ b/{rel_p}", f"@@ -0,0 +1,{len(new_lns)} @@"] + [
                    f"+{ln}" for ln in new_lns[:max_diff_lines_per_file]
                ]
                if len(new_lns) > max_diff_lines_per_file:
                    created_diff.append(f"... (+{len(new_lns) - max_diff_lines_per_file} more lines)")
                diff_blocks.append("\n".join(created_diff))
        elif old_txt is not None and new_txt is None:
            status = "deleted"
            old_lns = old_txt.splitlines()
            added = 0
            removed = len(old_lns)
            if old_lns:
                del_diff = [f"--- a/{rel_p}", f"+++ /dev/null", f"@@ -1,{len(old_lns)} +0,0 @@"] + [
                    f"-{ln}" for ln in old_lns[:max_diff_lines_per_file]
                ]
                if len(old_lns) > max_diff_lines_per_file:
                    del_diff.append(f"... (+{len(old_lns) - max_diff_lines_per_file} more lines)")
                diff_blocks.append("\n".join(del_diff))
        else:
            status = "modified"
            diff_lns = list(
                difflib.unified_diff(
                    (old_txt or "").splitlines(),
                    (new_txt or "").splitlines(),
                    fromfile=f"a/{rel_p}",
                    tofile=f"b/{rel_p}",
                    n=2,
                    lineterm="",
                )
            )
            added = sum(1 for ln in diff_lns if ln.startswith("+") and not ln.startswith("+++"))
            removed = sum(1 for ln in diff_lns if ln.startswith("-") and not ln.startswith("---"))
            if diff_lns:
                snippet = "\n".join(diff_lns[:max_diff_lines_per_file])
                if len(diff_lns) > max_diff_lines_per_file:
                    snippet += f"\n... (+{len(diff_lns) - max_diff_lines_per_file} more diff lines)"
                diff_blocks.append(snippet)

        total_added += added
        total_removed += removed
        per_file.append({
            "path": rel_p,
            "status": status,
            "added": added,
            "removed": removed,
        })

    return {
        "files": per_file,
        "total_added": total_added,
        "total_removed": total_removed,
        "unified_diff": "\n\n".join(diff_blocks)[:4800],
    }
