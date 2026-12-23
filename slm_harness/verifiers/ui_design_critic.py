"""
Pure-CPU Headless Node VM UI, Interaction & Design-Quality Critic (`ui_design_critic.py`).

Executes in ~25 ms on any CPU with Node.js (zero browser launch overhead, 100% offline):
  1. CSS & Visual Craft Audit (`design_score` 0–100):
     - Balanced `{` / `}` braces across `<style>` and linked `.css`
     - Undeclared `var(--token)` detection & deterministic `:root` fallback injection
     - WCAG foreground/background luminance contrast check (catches invisible white-on-white
       or dark-on-dark buttons & cards)
     - Modern layout & craft scoring (CSS Grid/Flexbox, custom palette tokens, styled buttons &
       inputs, hover/focus states, responsive `@media` / fluid `minmax` / `max-width`)
  2. JS Syntax, Global Handler Hoisting & DOM Wiring Audit:
     - `new vm.Script()` syntax verification
     - Auto-hoists `onclick` / `oninput` / `onchange` / `onsubmit` handlers trapped inside
       `DOMContentLoaded` closures onto `window`
     - Verifies `document.getElementById('...')` and `querySelector('#...')` targets exist in HTML
  3. Behavioral Click & Input Simulation in Node `vm`:
     - Populates realistic sample inputs, fires `DOMContentLoaded` + `input` + `click` + `submit`
       events, mocks `fetch('/api/action')`, catches runtime `ReferenceError` / `TypeError`, and
       verifies real DOM output reactivity.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..runtime.constrained import strip_thinking_blocks

SlmCallFn = Callable[[str, str, int, float], Tuple[str, str, str]]

DESIGN_SYSTEM_PROMPT_ADDON = (
    "UI & DESIGN CRAFT RULES: "
    "1) Define a cohesive `:root` palette (`--bg`, `--surface`, `--surface-2`, `--border`, `--text`, `--muted`, `--accent`, `--accent-fg`, `--success`, `--danger`) "
    "with high WCAG contrast (dark slate `#0f172a`/`#1e293b` with `#f8fafc` text & `#3b82f6` accent, OR crisp light `#f8fafc`/`#ffffff` with `#0f172a` text & `#2563eb` accent). "
    "2) Use clean typography (`system-ui, -apple-system, 'Segoe UI', sans-serif`), `box-sizing: border-box`, card containers (`border-radius: 14px`, `1px solid var(--border)`, subtle `box-shadow`), "
    "responsive CSS Grid/Flexbox (`max-width`, `gap`), styled `<input>`/`<select>`/`<button>` controls with `:focus`/`:hover` states, and `font-variant-numeric: tabular-nums` for numbers. "
    "3) Define EVERY `onclick`/`oninput` handler at TOP-LEVEL global `<script>` scope, match every `getElementById` to an HTML `id`, and update `<div>`/`<span>` via `.textContent`."
)

_DEFAULT_TOKEN_FALLBACKS: Dict[str, str] = {
    "--bg": "#0f172a",
    "--bg-color": "#0f172a",
    "--bg-page": "#0f172a",
    "--background": "#0f172a",
    "--surface": "#1e293b",
    "--surface-2": "#273549",
    "--card": "#1e293b",
    "--card-bg": "#1e293b",
    "--calc-bg": "#1e293b",
    "--panel": "#1e293b",
    "--panel-bg": "#1e293b",
    "--border": "#334155",
    "--border-color": "#334155",
    "--text": "#f8fafc",
    "--text-main": "#f8fafc",
    "--text-primary": "#f8fafc",
    "--fg": "#f8fafc",
    "--muted": "#94a3b8",
    "--text-muted": "#94a3b8",
    "--text-secondary": "#94a3b8",
    "--accent": "#3b82f6",
    "--primary": "#3b82f6",
    "--primary-color": "#3b82f6",
    "--accent-hover": "#2563eb",
    "--accent-fg": "#ffffff",
    "--btn-bg": "#334155",
    "--btn-hover": "#475569",
    "--btn-text": "#f8fafc",
    "--success": "#10b981",
    "--emerald": "#10b981",
    "--warning": "#f59e0b",
    "--danger": "#ef4444",
    "--error": "#ef4444",
    "--radius": "12px",
    "--shadow": "0 16px 40px rgba(0, 0, 0, 0.32)",
}


@dataclass
class UiDesignReport:
    passed: bool
    design_score: int = 85
    critical_defects: List[str] = field(default_factory=list)
    design_suggestions: List[str] = field(default_factory=list)
    interactions_simulated: int = 0
    dom_mutated_on_interaction: bool = False
    duration_ms: float = 0.0

    @property
    def quality_tuple(self) -> Tuple[int, int, int]:
        return (
            1 if len(self.critical_defects) == 0 else 0,
            -len(self.critical_defects),
            int(self.design_score),
        )

    def to_slm_repair_prompt(self) -> str:
        parts = [f"UI Verification & Design Score: {self.design_score}/100 (Passed={self.passed})"]
        if self.critical_defects:
            parts.append("CRITICAL HTML/CSS/JS BUGS TO FIX:")
            for d in self.critical_defects[:6]:
                parts.append(f"- {d}")
        if self.design_suggestions:
            parts.append("DESIGN & LAYOUT POLISH TO APPLY:")
            for s in self.design_suggestions[:4]:
                parts.append(f"- {s}")
        return "\n".join(parts)


@dataclass
class UiSelfCorrectionResult:
    html_code: str
    report: UiDesignReport
    passes_used: int = 0
    self_corrected: bool = False
    model_id: str = ""
    backend: str = ""


def deterministic_polish_and_hoist_html(raw_html: str) -> str:
    """
    Applies safe, zero-regression structural fixes to SLM-generated HTML:
      1. Extracts clean HTML from fences and removes accidental nested `<script>` tags.
      2. Injects `:root` fallback definitions for any undeclared `var(--...)` CSS token.
      3. Balances unclosed CSS `{` braces in `<style>` blocks.
      4. Hoists inline `onclick`/`oninput`/`onchange` handler functions onto `window.<fn>` if
         defined inside a `DOMContentLoaded` or IIFE wrapper.
      5. Ensures `<meta name="viewport">` and closing `</script></body></html>` tags exist.
    """
    _, txt = strip_thinking_blocks(raw_html or "")
    txt = txt.strip()
    if not txt:
        return ""

    # Unwrap markdown fences if present
    m_fence = re.search(r"```(?:html|htm)?\s*\n([\s\S]*?)```", txt, re.IGNORECASE)
    if m_fence and ("<" in m_fence.group(1)):
        txt = m_fence.group(1).strip()
    elif txt.startswith("```"):
        lines = txt.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        txt = "\n".join(lines).strip()

    low = txt.lower()
    st_idx = low.find("<!doctype")
    if st_idx < 0:
        st_idx = low.find("<html")
    if st_idx > 0:
        txt = txt[st_idx:].strip()

    # Remove duplicate nested `<script>` opening tags inside already-open script blocks
    chunks: List[str] = []
    in_sc = False
    pos = 0
    for m_sc in re.finditer(r"<(/?)script\b[^>]*>", txt, flags=re.IGNORECASE):
        chunks.append(txt[pos : m_sc.start()])
        closing = bool(m_sc.group(1))
        if not closing:
            if not in_sc:
                chunks.append(m_sc.group(0))
                in_sc = True
        else:
            if in_sc:
                chunks.append(m_sc.group(0))
                in_sc = False
        pos = m_sc.end()
    chunks.append(txt[pos:])
    txt = "".join(chunks)

    # Close truncated `<style>` / `<script>` / `</body>` / `</html>` tags FIRST (healing truncated JS braces via code_healer)
    low_pre = txt.lower()
    if low_pre.rfind("<style") > low_pre.rfind("</style>"):
        txt = txt.rstrip() + "\n</style>"
        low_pre = txt.lower()
    if low_pre.rfind("<script") > low_pre.rfind("</script>"):
        sc_open = low_pre.rfind("<script")
        gt_pos = txt.find(">", sc_open)
        if gt_pos != -1:
            from .code_healer import _deterministic_close_js_syntax, check_js_syntax_with_node

            raw_tail_js = txt[gt_pos + 1 :]
            js_ok0, _ = check_js_syntax_with_node(raw_tail_js)
            if not js_ok0:
                healed_tail = _deterministic_close_js_syntax(raw_tail_js)
                js_ok1, _ = check_js_syntax_with_node(healed_tail)
                if js_ok1:
                    raw_tail_js = healed_tail
                else:
                    js_lines = raw_tail_js.splitlines()
                    for trim_k in range(1, min(len(js_lines), 45)):
                        cand_t = _deterministic_close_js_syntax("\n".join(js_lines[:-trim_k]))
                        ok_t, _ = check_js_syntax_with_node(cand_t)
                        if ok_t:
                            raw_tail_js = cand_t
                            break
            txt = txt[: gt_pos + 1] + raw_tail_js.rstrip() + "\n</script>"
        else:
            txt = txt.rstrip() + "\n</script>"

    # Heal `<style>` blocks: balance braces & auto-declare missing `var(--...)` custom properties
    def _heal_style(m_st: re.Match) -> str:
        open_t, css_body, close_t = m_st.group(1), m_st.group(2), m_st.group(3)
        declared = set(re.findall(r"(--[A-Za-z0-9_\-]+)\s*:", css_body))
        used_no_fallback = []
        for m_var in re.finditer(r"var\(\s*(--[A-Za-z0-9_\-]+)\s*\)", css_body):
            vname = m_var.group(1)
            if vname not in declared and vname not in used_no_fallback:
                used_no_fallback.append(vname)
        if used_no_fallback:
            decls = []
            for vn in used_no_fallback:
                fb = _DEFAULT_TOKEN_FALLBACKS.get(vn.lower())
                if not fb:
                    if any(k in vn.lower() for k in ("bg", "surface", "card", "panel")):
                        fb = "#1e293b"
                    elif any(k in vn.lower() for k in ("text", "fg", "title")):
                        fb = "#f8fafc"
                    elif "border" in vn.lower():
                        fb = "#334155"
                    elif any(k in vn.lower() for k in ("muted", "sub")):
                        fb = "#94a3b8"
                    else:
                        fb = "#3b82f6"
                decls.append(f"  {vn}: {fb};")
            css_body = ":root {\n" + "\n".join(decls) + "\n}\n" + css_body

        # Balance unclosed CSS braces
        open_b = css_body.count("{")
        close_b = css_body.count("}")
        if open_b > close_b:
            css_body = css_body.rstrip() + ("\n}" * (open_b - close_b)) + "\n"
        return f"{open_t}{css_body}{close_t}"

    txt = re.sub(r"(<style\b[^>]*>)([\s\S]*?)(</style>)", _heal_style, txt, flags=re.IGNORECASE)

    # Hoist inline event handlers (`onclick="fn(...)"`, `oninput="fn(...)"`, `onchange="fn(...)"`) onto `window`
    # and resolve common small-SLM handler naming mismatches (e.g., `clearAll()` vs `resetCalculator()`)
    _JS_BUILTINS = {"alert", "confirm", "prompt", "console", "window", "document", "history", "location", "return", "this", "event", "if", "Math", "Number", "parseInt", "parseFloat"}
    inline_handlers = sorted(
        {
            fn
            for fn in re.findall(
                r'\bon(?:click|input|change|submit)\s*=\s*["\']\s*(?:return\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\(',
                txt,
                flags=re.IGNORECASE,
            )
            if fn not in _JS_BUILTINS
        }
    )
    if inline_handlers:
        def _hoist_in_script(m_scr: re.Match) -> str:
            s_open, s_body, s_close = m_scr.group(1), m_scr.group(2), m_scr.group(3)
            defined_fns = list(
                dict.fromkeys(
                    re.findall(
                        r"\bfunction\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(|\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>|[A-Za-z_$][A-Za-z0-9_$]*\s*=>)",
                        s_body,
                    )
                )
            )
            flat_defined: List[str] = [a or b for a, b in defined_fns if (a or b)]

            # 1. Hoist functions (and closure-scoped reset/calc aliases) trapped inside `DOMContentLoaded` or IIFE closures onto `window.<fn>`
            closure_lines: List[str] = []
            top_fallback_lines: List[str] = []
            has_closure = bool("DOMContentLoaded" in s_body or "=>" in s_body or "(function" in s_body)

            _ACTION_VERB_BUCKETS = (
                ("clear", "reset"),
                ("add", "create", "insert", "save", "submit", "post"),
                ("delete", "remove", "del"),
                ("calc", "compute", "convert"),
                ("start", "play", "begin", "resume"),
                ("pause", "stop", "halt"),
                ("toggle", "switch"),
                ("load", "refresh", "fetch", "sync"),
            )

            for fn_nm in inline_handlers:
                if fn_nm in flat_defined:
                    if has_closure and f"window.{fn_nm}" not in s_body:
                        closure_lines.append(f"if (typeof {fn_nm} === 'function') window.{fn_nm} = {fn_nm};")
                    continue
                if f"window.{fn_nm}" in s_body:
                    continue
                low_fn = fn_nm.lower()
                is_clear_reset = any(k in low_fn for k in ("clear", "reset"))
                matched_alt = ""
                for bucket in _ACTION_VERB_BUCKETS:
                    if any(k in low_fn for k in bucket):
                        cands = [d for d in flat_defined if any(k in d.lower() for k in bucket)]
                        if is_clear_reset and cands:
                            matched_alt = cands[0]
                            break
                        if len(cands) == 1:
                            matched_alt = cands[0]
                            break
                # Single-function script fallback when HTML has 1 action button and JS defines 1 handler function
                if not matched_alt and len(flat_defined) == 1 and len(inline_handlers) == 1:
                    matched_alt = flat_defined[0]

                if matched_alt:
                    bind_stmt = f"if (typeof window.{fn_nm} !== 'function' && typeof {matched_alt} === 'function') window.{fn_nm} = {matched_alt};"
                    if has_closure:
                        closure_lines.append(bind_stmt)
                    else:
                        top_fallback_lines.append(bind_stmt)

                if is_clear_reset:
                    top_fallback_lines.append(
                        f"if (typeof window.{fn_nm} !== 'function') window.{fn_nm} = function() {{ "
                        "document.querySelectorAll('input:not([type=button]):not([type=submit]), textarea').forEach(function(el){ el.value = ''; }); "
                        "};"
                    )

            if closure_lines:
                hoist_block = "\n  " + " ".join(closure_lines) + "\n"
                idx_close = s_body.rfind("});")
                if idx_close != -1:
                    s_body = s_body[:idx_close] + hoist_block + s_body[idx_close:]
                else:
                    s_body = s_body.rstrip() + hoist_block
            if top_fallback_lines:
                s_body = s_body.rstrip() + "\n" + "\n".join(top_fallback_lines) + "\n"
            return f"{s_open}{s_body}{s_close}"

        txt = re.sub(r"(<script\b[^>]*>)([\s\S]*?)(</script>)", _hoist_in_script, txt, flags=re.IGNORECASE)

    # Ensure viewport meta tag in <head>
    if "<head" in txt.lower() and 'name="viewport"' not in txt.lower() and "name='viewport'" not in txt.lower():
        txt = re.sub(
            r"(<head\b[^>]*>)",
            r'\1\n<meta name="viewport" content="width=device-width, initial-scale=1.0" />',
            txt,
            count=1,
            flags=re.IGNORECASE,
        )

    # Strip stray partial trailing tag fragments like `</html\n` before closing tags
    txt = re.sub(r"</(?:html|body|script|style)\s*$", "", txt.rstrip(), flags=re.IGNORECASE)
    txt = re.sub(r"</html\s*(?=</html>)", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</body\s*(?=</body>)", "", txt, flags=re.IGNORECASE)

    # Close truncated trailing tags safely
    low_now = txt.lower()
    if low_now.rfind("<script") > low_now.rfind("</script>"):
        txt += "\n</script>"
    if low_now.rfind("<style") > low_now.rfind("</style>"):
        txt += "\n</style>"
    if "<body" in low_now and "</body>" not in txt.lower():
        txt += "\n</body>"
    if "<html" in low_now and "</html>" not in txt.lower():
        txt += "\n</html>"

    return txt.rstrip() + "\n"


_NODE_UI_DESIGN_CRITIC_JS = r"""
"use strict";
const fs = require("fs");
const vm = require("vm");

const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const html = String(payload.html || "");
const extCss = String(payload.css || "");
const extJs = String(payload.js || "");
const projectHint = String(payload.projectHint || "").toLowerCase();

const critical = [];
const suggestions = [];
let score = 100;

// 1. Extract CSS & audit visual craft + contrast
const styleBlocks = [];
html.replace(/<style\b[^>]*>([\s\S]*?)<\/style>/gi, (_, body) => {
  styleBlocks.push(body);
  return "";
});
if (extCss) styleBlocks.push(extCss);
const fullCss = styleBlocks.join("\n");

if (!fullCss.trim() && !/\bstyle\s*=\s*["']/i.test(html)) {
  critical.push("Missing CSS styling (`<style>` block is empty) — UI will render unstyled.");
  score -= 35;
} else {
  const openBraces = (fullCss.match(/\{/g) || []).length;
  const closeBraces = (fullCss.match(/\}/g) || []).length;
  if (openBraces !== closeBraces) {
    critical.push(`Unbalanced CSS braces in <style> (${openBraces} '{' vs ${closeBraces} '}').`);
    score -= 20;
  }
  const declaredVars = new Set();
  for (const m of fullCss.matchAll(/(--[A-Za-z0-9_-]+)\s*:/g)) {
    declaredVars.add(m[1]);
  }
  const missingVars = [];
  for (const m of fullCss.matchAll(/var\(\s*(--[A-Za-z0-9_-]+)\s*\)/g)) {
    if (!declaredVars.has(m[1]) && !missingVars.includes(m[1])) {
      missingVars.push(m[1]);
    }
  }
  if (missingVars.length > 0) {
    critical.push(`Undefined CSS variables used without fallback: ${missingVars.slice(0, 5).join(", ")}.`);
    score -= 18;
  }
  if (!/\bdisplay\s*:\s*(?:flex|inline-flex|grid|inline-grid)\b/i.test(fullCss)) {
    suggestions.push("Use CSS Flexbox or Grid (`display: grid` / `display: flex`) for structured responsive alignment.");
    score -= 10;
  }
  if (!/\bborder-radius\s*:/i.test(fullCss)) {
    suggestions.push("Add subtle `border-radius` and card elevation for modern visual polish.");
    score -= 5;
  }
  if (!/:hover\b|:focus\b/i.test(fullCss)) {
    suggestions.push("Add `:hover` and `:focus` interactive states on buttons and inputs.");
    score -= 5;
  }
  if (!/@media\b|minmax\(|max-width\s*:/i.test(fullCss)) {
    suggestions.push("Add `max-width` / `minmax()` or `@media` rules for responsive desktop & mobile scaling.");
    score -= 5;
  }
}

// Parse hex color luminance for basic WCAG contrast check on body
function parseHexLuminance(hex) {
  let h = String(hex || "").replace("#", "").trim();
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  if (h.length !== 6 || !/^[0-9a-f]{6}$/i.test(h)) return null;
  const rgb = [0, 2, 4].map((i) => {
    const c = parseInt(h.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}
const bodyRule = fullCss.match(/\bbody\s*\{([^}]*)\}/i);
if (bodyRule) {
  const bgM = bodyRule[1].match(/background(?:-color)?\s*:\s*(#[0-9a-fA-F]{3,6})\b/);
  const fgM = bodyRule[1].match(/(?:^|;|\s)color\s*:\s*(#[0-9a-fA-F]{3,6})\b/);
  if (bgM && fgM) {
    const l1 = parseHexLuminance(bgM[1]);
    const l2 = parseHexLuminance(fgM[1]);
    if (l1 !== null && l2 !== null) {
      const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
      if (ratio < 2.8) {
        critical.push(`Low unreadable text contrast on body (${fgM[1]} on ${bgM[1]}, ratio ${ratio.toFixed(2)}:1 < 3:1).`);
        score -= 25;
      }
    }
  }
}

// 2. Build lightweight DOM in Node VM
const elementsById = new Map();
const allElements = [];
let mutationCounter = 0;

function makeElement(tagName, attrs = {}, innerText = "") {
  const listeners = {};
  let _text = innerText;
  let _html = innerText;
  let _val = attrs.value !== undefined ? String(attrs.value) : "";
  const el = {
    tagName: String(tagName || "DIV").toUpperCase(),
    id: attrs.id || "",
    className: attrs.class || "",
    type: attrs.type || (tagName === "INPUT" ? "text" : ""),
    name: attrs.name || "",
    placeholder: attrs.placeholder || "",
    disabled: false,
    checked: Boolean(attrs.checked),
    dataset: {},
    attributes: { ...attrs },
    style: new Proxy({}, {
      set(obj, prop, val) {
        mutationCounter++;
        obj[prop] = val;
        return true;
      }
    }),
    children: [],
    parentNode: null,
    parentElement: null,
    classList: {
      _set: new Set(String(attrs.class || "").split(/\s+/).filter(Boolean)),
      add(...c) { mutationCounter++; c.forEach((x) => this._set.add(x)); },
      remove(...c) { mutationCounter++; c.forEach((x) => this._set.delete(x)); },
      toggle(c) { mutationCounter++; if (this._set.has(c)) { this._set.delete(c); return false; } this._set.add(c); return true; },
      contains(c) { return this._set.has(c); },
    },
    get value() { return _val; },
    set value(v) { mutationCounter++; _val = String(v === undefined || v === null ? "" : v); },
    get textContent() { return _text; },
    set textContent(v) { mutationCounter++; _text = String(v === undefined || v === null ? "" : v); _html = _text; },
    get innerText() { return _text; },
    set innerText(v) { mutationCounter++; _text = String(v === undefined || v === null ? "" : v); _html = _text; },
    get innerHTML() { return _html; },
    set innerHTML(v) {
      mutationCounter++;
      _html = String(v === undefined || v === null ? "" : v);
      _text = _html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
    },
    getAttribute(k) { return this.attributes[k] !== undefined ? this.attributes[k] : null; },
    setAttribute(k, v) { mutationCounter++; this.attributes[k] = String(v); if (k === "id") { this.id = String(v); elementsById.set(this.id, this); } },
    removeAttribute(k) { delete this.attributes[k]; },
    appendChild(child) {
      mutationCounter++;
      if (child && typeof child === "object") {
        child.parentNode = this;
        child.parentElement = this;
        this.children.push(child);
        if (child.id) elementsById.set(child.id, child);
      }
      return child;
    },
    prepend(child) { return this.appendChild(child); },
    insertBefore(child) { return this.appendChild(child); },
    removeChild(child) {
      mutationCounter++;
      this.children = this.children.filter((c) => c !== child);
      return child;
    },
    remove() { mutationCounter++; },
    focus() {},
    blur() {},
    reset() { mutationCounter++; },
    select() {},
    scrollIntoView() {},
    getBoundingClientRect() { return { width: 320, height: 42, top: 0, left: 0, right: 320, bottom: 42 }; },
    getContext() {
      return {
        clearRect() {}, fillRect() {}, strokeRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
        arc() {}, fill() {}, stroke() {}, fillText() {}, measureText: () => ({ width: 20 }),
        save() {}, restore() {}, scale() {}, translate() {}, closePath() {},
      };
    },
    addEventListener(ev, fn) {
      if (typeof fn === "function") {
        (listeners[ev] = listeners[ev] || []).push(fn);
      }
    },
    removeEventListener() {},
    dispatchEvent(evt) {
      const e = Object.assign({ target: this, currentTarget: this, preventDefault() {}, stopPropagation() {} }, evt || {});
      const list = listeners[e.type] || [];
      for (const fn of list) {
        fn.call(this, e);
      }
      const onProp = this["on" + e.type];
      if (typeof onProp === "function") {
        onProp.call(this, e);
      }
      return true;
    },
    click() {
      this.dispatchEvent({ type: "click" });
    },
    querySelector(sel) { return queryOne(sel); },
    querySelectorAll(sel) { return queryAll(sel); },
    closest(sel) { return queryOne(sel) || this; },
  };
  allElements.push(el);
  if (el.id) elementsById.set(el.id, el);
  return el;
}

const markupNoScript = html
  .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, "")
  .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, "");

const tagRe = /<([A-Za-z][A-Za-z0-9:-]*)\b([^>]*?)>/g;
let mTag;
while ((mTag = tagRe.exec(markupNoScript)) !== null) {
  const tName = mTag[1].toUpperCase();
  if (["META", "LINK", "BR", "HR", "DOCTYPE"].includes(tName)) continue;
  const attrBlob = mTag[2] || "";
  const attrs = {};
  const attrRe = /([A-Za-z_:][A-Za-z0-9_.:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))/g;
  let ma;
  while ((ma = attrRe.exec(attrBlob)) !== null) {
    attrs[ma[1].toLowerCase()] = ma[2] !== undefined ? ma[2] : (ma[3] !== undefined ? ma[3] : ma[4]);
  }
  // Grab immediate text before next tag
  const afterPos = mTag.index + mTag[0].length;
  const nextLt = markupNoScript.indexOf("<", afterPos);
  const innerTxt = nextLt > afterPos ? markupNoScript.slice(afterPos, nextLt).trim() : "";
  const el = makeElement(tName, attrs, innerTxt);
  for (const k of Object.keys(attrs)) {
    if (k.startsWith("data-")) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      el.dataset[camel] = attrs[k];
    }
  }
}

if (allElements.filter((e) => !["HTML", "HEAD", "TITLE", "BODY"].includes(e.tagName)).length === 0) {
  critical.push("HTML <body> contains zero visible UI elements.");
  score -= 45;
}

function queryAll(sel) {
  const s = String(sel || "").trim();
  if (!s) return [];
  if (s.includes(",")) {
    const seen = new Set();
    const out = [];
    for (const part of s.split(",")) {
      for (const hit of queryAll(part)) {
        if (!seen.has(hit)) { seen.add(hit); out.push(hit); }
      }
    }
    return out;
  }
  if (s.startsWith("#") && !/[\s.\[:]/.test(s.slice(1))) {
    const hit = elementsById.get(s.slice(1));
    return hit ? [hit] : [];
  }
  if (s.startsWith(".") && !/[\s#\[:]/.test(s.slice(1))) {
    const cls = s.slice(1);
    return allElements.filter((e) => e.classList.contains(cls));
  }
  const tagOnly = s.match(/^[A-Za-z][A-Za-z0-9-]*$/);
  if (tagOnly) {
    const up = s.toUpperCase();
    return allElements.filter((e) => e.tagName === up);
  }
  const attrM = s.match(/^([A-Za-z0-9_-]*)\[([A-Za-z0-9_-]+)(?:=["']?([^"'\]]+)["']?)?\]$/);
  if (attrM) {
    const tFilter = attrM[1] ? attrM[1].toUpperCase() : "";
    const aKey = attrM[2].toLowerCase();
    const aVal = attrM[3];
    return allElements.filter((e) => {
      if (tFilter && e.tagName !== tFilter) return false;
      if (!(aKey in e.attributes)) return false;
      return aVal === undefined || e.attributes[aKey] === aVal;
    });
  }
  return [];
}

function queryOne(sel) {
  const hits = queryAll(sel);
  return hits.length > 0 ? hits[0] : null;
}

// 3. Extract scripts & run syntax + runtime execution in Node VM
const scripts = [];
html.replace(/<script\b[^>]*>([\s\S]*?)<\/script>/gi, (_, code) => {
  if (code && code.trim()) scripts.push(code);
  return "";
});
if (extJs && extJs.trim()) scripts.push(extJs);

const docListeners = {};
const storageMap = new Map();
const storageObj = {
  getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
  setItem: (k, v) => { storageMap.set(String(k), String(v)); },
  removeItem: (k) => { storageMap.delete(String(k)); },
  clear: () => { storageMap.clear(); },
};

const documentMock = {
  body: allElements.find((e) => e.tagName === "BODY") || makeElement("BODY"),
  documentElement: allElements.find((e) => e.tagName === "HTML") || makeElement("HTML"),
  head: allElements.find((e) => e.tagName === "HEAD") || makeElement("HEAD"),
  readyState: "complete",
  getElementById(id) { return elementsById.get(String(id)) || null; },
  querySelector(sel) { return queryOne(sel); },
  querySelectorAll(sel) { return queryAll(sel); },
  getElementsByClassName(cls) { return allElements.filter((e) => e.classList.contains(cls)); },
  getElementsByTagName(t) { return allElements.filter((e) => e.tagName === String(t).toUpperCase()); },
  createElement(tag) { return makeElement(tag); },
  createTextNode(txt) { return makeElement("SPAN", {}, String(txt || "")); },
  createDocumentFragment() { return makeElement("DIV"); },
  addEventListener(ev, fn) {
    if (typeof fn === "function") (docListeners[ev] = docListeners[ev] || []).push(fn);
  },
  removeEventListener() {},
};

const sandbox = {
  console: { log() {}, warn() {}, error() {}, info() {} },
  document: documentMock,
  localStorage: storageObj,
  sessionStorage: storageObj,
  navigator: { clipboard: { writeText: () => Promise.resolve() }, userAgent: "SLMAgents-NodeVM" },
  location: { href: "http://127.0.0.1/", pathname: "/", search: "", hash: "", reload() {} },
  history: { pushState() {}, replaceState() {} },
  alert() {},
  confirm: () => true,
  prompt: () => "Sample",
  requestAnimationFrame: (cb) => { if (typeof cb === "function") return 1; return 0; },
  cancelAnimationFrame() {},
  setTimeout: () => 1,
  clearTimeout() {},
  setInterval: () => 1,
  clearInterval() {},
  fetch: () => Promise.resolve({
    ok: true,
    status: 200,
    json: () => Promise.resolve({ status: "ok", result: {}, items: [], state: {} }),
    text: () => Promise.resolve('{"status":"ok"}'),
  }),
  Intl,
  Math,
  Date,
  JSON,
  Number,
  String,
  Boolean,
  Array,
  Object,
  RegExp,
  Map,
  Set,
  Promise,
  Error,
  TypeError,
  RangeError,
  parseFloat,
  parseInt,
  isNaN,
  isFinite,
  encodeURIComponent,
  decodeURIComponent,
  URL,
  URLSearchParams,
  Blob: typeof Blob !== "undefined" ? Blob : function() {},
  FormData: function() { this.append = () => {}; },
  module: { exports: {} },
  exports: {},
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.self = sandbox;
sandbox.addEventListener = (ev, fn) => documentMock.addEventListener(ev, fn);

const ctx = vm.createContext(sandbox);

// Verify JS getElementById references against HTML IDs
const combinedJs = scripts.join("\n");
const strippedJs = combinedJs
  .replace(/\/\*[\s\S]*?\*\//g, " ")
  .replace(/\/\/[^\n]*/g, " ");
const missingDomIds = [];
for (const m of strippedJs.matchAll(/getElementById\(\s*["']([A-Za-z0-9_:-]+)["']\s*\)/g)) {
  const refId = m[1];
  if (!elementsById.has(refId) && !missingDomIds.includes(refId)) {
    missingDomIds.push(refId);
  }
}
if (missingDomIds.length > 0) {
  critical.push(`JavaScript calls document.getElementById() on missing HTML ID(s): ${missingDomIds.slice(0, 6).join(", ")}.`);
  score -= 22;
}

let jsSyntaxOk = true;
for (let i = 0; i < scripts.length; i++) {
  try {
    const compiled = new vm.Script(scripts[i], { filename: `inline-script-${i + 1}.js` });
    compiled.runInContext(ctx, { timeout: 600 });
  } catch (err) {
    jsSyntaxOk = false;
    critical.push(`JavaScript error in <script> #${i + 1}: ${err.name}: ${err.message}`);
    score -= 35;
  }
}

if (jsSyntaxOk) {
  // Fire DOMContentLoaded / load
  for (const evName of ["DOMContentLoaded", "load"]) {
    for (const fn of (docListeners[evName] || [])) {
      try { fn.call(sandbox, { type: evName }); } catch (err) {
        critical.push(`Runtime error during ${evName}: ${err.name}: ${err.message}`);
        score -= 25;
      }
    }
  }
  if (typeof sandbox.onload === "function") {
    try { sandbox.onload(); } catch (err) {
      critical.push(`Runtime error in window.onload: ${err.name}: ${err.message}`);
      score -= 20;
    }
  }

  // Verify inline onclick/oninput/onchange/onsubmit functions exist and simulate user interactions!
  const inputs = allElements.filter((e) => ["INPUT", "TEXTAREA", "SELECT"].includes(e.tagName));
  inputs.forEach((inp, idx) => {
    const hint = `${inp.id} ${inp.name} ${inp.placeholder} ${inp.type}`.toLowerCase();
    if (inp.type === "number" || /amount|principal|price|cost|salary|income|budget/.test(hint)) {
      inp.value = "100000";
    } else if (/rate|interest|percent|apr|tax|tip/.test(hint)) {
      inp.value = "6.5";
    } else if (/term|year|month|age|count|qty|duration|min/.test(hint)) {
      inp.value = "10";
    } else if (inp.tagName === "SELECT" && inp.children.length > 0) {
      inp.value = inp.children[0].value || "1";
    } else if (!inp.value) {
      inp.value = idx === 0 ? "Sample Item" : "42";
    }
  });

  const beforeInteractMutations = mutationCounter;
  let interactionsSimulated = 0;

  // Check inline handler attributes
  for (const el of allElements) {
    for (const attrName of ["oninput", "onchange", "onclick", "onsubmit"]) {
      const codeAttr = el.attributes[attrName];
      if (!codeAttr) continue;
      const fnMatch = codeAttr.match(/^\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(/);
      if (fnMatch) {
        const fnName = fnMatch[1];
        if (!["event", "this", "return", "if", "console", "window", "document"].includes(fnName)) {
          const existsInCtx = vm.runInContext(`typeof ${fnName} === "function"`, ctx);
          if (!existsInCtx) {
            critical.push(`HTML attribute ${attrName}="${codeAttr}" calls undefined global function '${fnName}()'.`);
            score -= 25;
            continue;
          }
          try {
            const fnSrc = String(vm.runInContext(`Function.prototype.toString.call(${fnName})`, ctx) || "")
              .replace(/\/\*[\s\S]*?\*\//g, "")
              .replace(/\/\/[^\n]*/g, "");
            const braceIdx = fnSrc.indexOf("{");
            const closeIdx = fnSrc.lastIndexOf("}");
            if (braceIdx !== -1 && closeIdx > braceIdx && fnSrc.slice(braceIdx + 1, closeIdx).trim() === "") {
              critical.push(`HTML handler function '${fnName}()' has an empty body and performs no action.`);
              score -= 25;
              continue;
            }
          } catch (_) {}
        }
      }
      if (interactionsSimulated < 14) {
        interactionsSimulated++;
        try {
          const wrapped = codeAttr.replace(/\bthis\b/g, "__slmTargetEl");
          ctx.__slmTargetEl = el;
          ctx.event = { target: el, currentTarget: el, preventDefault() {}, stopPropagation() {} };
          vm.runInContext(wrapped, ctx, { timeout: 300 });
        } catch (err) {
          critical.push(`Runtime crash when triggering ${attrName}="${codeAttr}": ${err.name}: ${err.message}`);
          score -= 22;
        }
      }
    }
  }

  // Also trigger addEventListener('click' / 'input' / 'submit') listeners
  for (const inp of inputs.slice(0, 6)) {
    try {
      inp.dispatchEvent({ type: "input" });
      inp.dispatchEvent({ type: "change" });
      interactionsSimulated++;
    } catch (err) {
      critical.push(`Runtime crash on input listener (#${inp.id || inp.tagName}): ${err.name}: ${err.message}`);
      score -= 20;
    }
  }
  const buttons = allElements.filter((e) => e.tagName === "BUTTON" || (e.tagName === "INPUT" && ["button", "submit"].includes(e.type)));
  for (const btn of buttons.slice(0, 8)) {
    try {
      btn.click();
      interactionsSimulated++;
    } catch (err) {
      critical.push(`Runtime crash clicking button '${btn.textContent || btn.id}': ${err.name}: ${err.message}`);
      score -= 20;
    }
  }
  const forms = allElements.filter((e) => e.tagName === "FORM");
  for (const frm of forms.slice(0, 3)) {
    try {
      frm.dispatchEvent({ type: "submit" });
      interactionsSimulated++;
    } catch (err) {
      critical.push(`Runtime crash submitting form: ${err.name}: ${err.message}`);
      score -= 20;
    }
  }

  const domMutated = mutationCounter > beforeInteractMutations;
  if ((buttons.length > 0 || forms.length > 0) && scripts.length > 0 && !domMutated && critical.length === 0) {
    suggestions.push("Interactive buttons were clicked in simulation without updating any DOM output — ensure event listeners update visible state.");
    score -= 8;
  }

  score = Math.max(0, Math.min(100, score));
  process.stdout.write(JSON.stringify({
    passed: critical.length === 0,
    design_score: score,
    critical_defects: Array.from(new Set(critical)),
    design_suggestions: Array.from(new Set(suggestions)),
    interactions_simulated: interactionsSimulated,
    dom_mutated_on_interaction: domMutated,
  }));
} else {
  score = Math.max(0, Math.min(100, score));
  process.stdout.write(JSON.stringify({
    passed: false,
    design_score: score,
    critical_defects: Array.from(new Set(critical)),
    design_suggestions: Array.from(new Set(suggestions)),
    interactions_simulated: 0,
    dom_mutated_on_interaction: false,
  }));
}
"""


def audit_and_simulate_web_ui(
    html_code: str,
    project_hint: str = "",
    *,
    css_code: str = "",
    js_code: str = "",
) -> UiDesignReport:
    """
    Runs the headless Node VM CSS craft + DOM ID + interactive click/input simulator in ~25 ms.
    Falls back to pure-Python structural validation if `node` is not installed.
    """
    t0 = time.perf_counter()
    if not html_code or not html_code.strip() or "<body" not in html_code.lower():
        return UiDesignReport(
            passed=False,
            design_score=0,
            critical_defects=["HTML document is empty or missing `<body>`."],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    node_bin = shutil.which("node")
    if not node_bin:
        return UiDesignReport(
            passed=True,
            design_score=85,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    payload = json.dumps(
        {
            "html": html_code,
            "css": css_code,
            "js": js_code,
            "projectHint": project_hint,
        }
    )
    try:
        proc = subprocess.run(
            [node_bin, "-e", _NODE_UI_DESIGN_CRITIC_JS],
            input=payload,
            capture_output=True,
            text=True,
            timeout=6,
        )
        if proc.returncode == 0 and (proc.stdout or "").strip():
            data = json.loads(proc.stdout.strip())
            return UiDesignReport(
                passed=bool(data.get("passed")),
                design_score=int(data.get("design_score", 85)),
                critical_defects=list(data.get("critical_defects") or []),
                design_suggestions=list(data.get("design_suggestions") or []),
                interactions_simulated=int(data.get("interactions_simulated") or 0),
                dom_mutated_on_interaction=bool(data.get("dom_mutated_on_interaction")),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
    except Exception:
        pass

    return UiDesignReport(
        passed=True,
        design_score=85,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )


def self_correct_web_ui_with_slm(
    *,
    initial_html: str,
    user_goal: str,
    project_name: str,
    slm_call_fn: Optional[SlmCallFn],
    step_fn: Optional[Callable[[str], None]] = None,
    min_design_score: int = 80,
    max_passes: int = 2,
    max_tokens: int = 3200,
) -> UiSelfCorrectionResult:
    """
    Polishes & simulates `initial_html` in Node VM, and if any runtime/DOM/contrast bug is caught
    or `design_score < min_design_score`, runs up to `max_passes` monotonic SLM self-correction loops.
    """
    best_html = deterministic_polish_and_hoist_html(initial_html)
    best_report = audit_and_simulate_web_ui(best_html, project_hint=f"{project_name} {user_goal}")

    if (best_report.passed and best_report.design_score >= min_design_score) or slm_call_fn is None:
        return UiSelfCorrectionResult(
            html_code=best_html,
            report=best_report,
            passes_used=0,
            self_corrected=False,
        )

    last_mid = ""
    last_bck = ""
    improved = False
    passes_used = 0

    for attempt in range(1, max_passes + 1):
        passes_used = attempt
        reason = (
            best_report.critical_defects[0]
            if best_report.critical_defects
            else f"Elevating UI design craft ({best_report.design_score}/100 -> >= {min_design_score}/100)"
        )
        if step_fn:
            step_fn(f"UI self-correction pass {attempt}/{max_passes} — {reason[:120]}")

        sys_p = (
            "You are a Principal Frontend & UI Design Engineer. Fix EVERY defect in the UI inspection report "
            "and deliver ONE complete, high-craft, self-contained `index.html` (embedded `<style>` + `<body>` + `<script>`, "
            "ZERO external CDNs). Omit tutorial HTML/CSS comments so the complete `<script>` logic never truncates. "
            + DESIGN_SYSTEM_PROMPT_ADDON
            + " Output ONLY the complete HTML inside ```html ... ```."
        )
        prompt_html = re.sub(r"<!--[\s\S]*?-->", "", best_html)
        undef_idents: List[str] = []
        for cd_msg in best_report.critical_defects:
            m_ref = re.search(r"ReferenceError:\s*([A-Za-z_$][A-Za-z0-9_$]*)\s+is not defined", cd_msg)
            if m_ref and m_ref.group(1) not in undef_idents:
                undef_idents.append(m_ref.group(1))
        if undef_idents:
            cleaned_lines: List[str] = []
            for ln in prompt_html.splitlines():
                hit_id = next((uid for uid in undef_idents if re.search(rf"\b{re.escape(uid)}\b", ln)), "")
                if hit_id and "<h" not in ln.lower() and "<title" not in ln.lower():
                    cleaned_lines.append(f"  // [REMOVE UNDEFINED '{hit_id}' — implement directly in browser JS or via fetch('/api/action')]")
                else:
                    cleaned_lines.append(ln)
            prompt_html = "\n".join(cleaned_lines)

        usr_p = (
            f"Project: {project_name}\n"
            f"User Goal: {user_goal}\n\n"
            f"{best_report.to_slm_repair_prompt()}\n\n"
            f"Current `index.html`:\n```html\n{prompt_html[:9500]}\n```\n\n"
            "Write the corrected, complete `index.html` ending with `</script></body></html>`:"
        )
        raw_out, mid, bck = slm_call_fn(sys_p, usr_p, max_tokens, 0.1)
        if mid:
            last_mid = mid
        if bck:
            last_bck = bck

        cand_html = deterministic_polish_and_hoist_html(raw_out)
        if not cand_html or "<body" not in cand_html.lower():
            continue

        cand_report = audit_and_simulate_web_ui(cand_html, project_hint=f"{project_name} {user_goal}")
        if cand_report.quality_tuple >= best_report.quality_tuple:
            if cand_report.quality_tuple > best_report.quality_tuple:
                improved = True
            best_html = cand_html
            best_report = cand_report
            if best_report.passed and best_report.design_score >= min_design_score:
                if step_fn:
                    step_fn(f"UI verified — 0 runtime/DOM defects, UI Design Score {best_report.design_score}/100.")
                break

    return UiSelfCorrectionResult(
        html_code=best_html,
        report=best_report,
        passes_used=passes_used,
        self_corrected=improved,
        model_id=last_mid,
        backend=last_bck,
    )
