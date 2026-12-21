"""
Plane 7 UI Canvas Critic: Headless Real-Browser Rendering, Interaction Probing,
Visual Pixel Telemetry & Iterative Self-Improvement Evaluator (`ui_canvas_critic.py`).

Launches an ephemeral local server mirroring the exact Canvas `/projects/<slug>/`
and `/api/projects/<slug>/action` routing, renders the built app inside headless
Google Chrome / Chromium via Playwright at Desktop (`1280x800`) and Mobile (`390x844`)
viewports, captures console/JS/network errors, tests interactive controls, inspects
layout/overflow/visibility/styling + rendered pixel telemetry, and returns an actionable
`UiInspectionReport` (`score` 0-100, `passed`, `critical_issues`, `suggestions`, `screenshot_path`).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class UiInspectionReport:
    passed: bool
    score: int
    target_score: int = 85
    backend_used: str = "playwright_chromium"
    critical_issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    console_errors: List[str] = field(default_factory=list)
    page_errors: List[str] = field(default_factory=list)
    network_errors: List[str] = field(default_factory=list)
    interactions_tested: int = 0
    interaction_notes: List[str] = field(default_factory=list)
    desktop_metrics: Dict[str, Any] = field(default_factory=dict)
    mobile_metrics: Dict[str, Any] = field(default_factory=dict)
    screenshot_path: str = ""
    visual_summary: str = ""
    canvas_observations: List[str] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "target_score": self.target_score,
            "backend_used": self.backend_used,
            "critical_issues": list(self.critical_issues),
            "suggestions": list(self.suggestions),
            "console_errors": list(self.console_errors),
            "page_errors": list(self.page_errors),
            "network_errors": list(self.network_errors),
            "interactions_tested": self.interactions_tested,
            "interaction_notes": list(self.interaction_notes),
            "desktop_metrics": dict(self.desktop_metrics),
            "mobile_metrics": dict(self.mobile_metrics),
            "screenshot_path": self.screenshot_path,
            "visual_summary": self.visual_summary,
            "canvas_observations": list(self.canvas_observations),
            "duration_ms": round(self.duration_ms, 1),
        }

    def to_slm_feedback(self) -> str:
        lines = [
            f"UI Canvas Inspection Score: {self.score}/100 (Target >= {self.target_score}, Passed={self.passed}, Backend={self.backend_used})",
        ]
        if self.critical_issues:
            lines.append("CRITICAL UI / RUNTIME DEFECTS TO FIX IMMEDIATELY:")
            for item in self.critical_issues:
                lines.append(f"- [CRITICAL] {item}")
        if self.suggestions:
            lines.append("VISUAL, RESPONSIVE & UX POLISH IMPROVEMENTS:")
            for sug in self.suggestions:
                lines.append(f"- [POLISH] {sug}")
        if self.canvas_observations:
            lines.append("LIVE CANVAS IFRAME OBSERVATIONS:")
            for obs in self.canvas_observations:
                lines.append(f"- [CANVAS] {obs}")
        if self.interaction_notes:
            lines.append("INTERACTION PROBE SUMMARY:")
            for note in self.interaction_notes[:6]:
                lines.append(f"- {note}")
        if self.visual_summary:
            lines.append(f"VISUAL PIXEL TELEMETRY: {self.visual_summary}")
        return "\n".join(lines)


def _load_engine_instance(project_dir: str, proj_slug: str) -> Optional[Any]:
    engine_path = os.path.join(project_dir, "engine.py")
    if not os.path.isfile(engine_path):
        return None
    mod_name = f"_ui_critic_{re.sub(r'[^A-Za-z0-9_]', '_', proj_slug)}_{os.getpid()}"
    proj_abs = os.path.abspath(project_dir)
    for k in list(sys.modules.keys()):
        if k == mod_name:
            sys.modules.pop(k, None)
            continue
        m_obj = sys.modules.get(k)
        m_file = getattr(m_obj, "__file__", None) if m_obj else None
        if m_file and os.path.abspath(m_file).startswith(proj_abs + os.sep):
            sys.modules.pop(k, None)

    spec = importlib.util.spec_from_file_location(mod_name, engine_path)
    if not spec or not spec.loader:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    added_path = False
    if proj_abs not in sys.path:
        sys.path.insert(0, proj_abs)
        added_path = True
    try:
        spec.loader.exec_module(mod)
    finally:
        if added_path and proj_abs in sys.path:
            try:
                sys.path.remove(proj_abs)
            except ValueError:
                pass

    candidates = []
    for attr_name, attr_obj in inspect.getmembers(mod, inspect.isclass):
        if getattr(attr_obj, "__module__", "") != mod_name:
            continue
        if callable(getattr(attr_obj, "handle_action", None)):
            prio = 0 if attr_name.lower().endswith(("engine", "service", "controller", "app")) else 1
            candidates.append((prio, attr_name, attr_obj))
    candidates.sort(key=lambda x: (x[0], x[1]))
    for _, _, cls_obj in candidates:
        try:
            return cls_obj()
        except TypeError:
            try:
                return cls_obj(proj_abs)
            except Exception:
                continue
    fn = getattr(mod, "handle_action", None)
    return fn if callable(fn) else None


class _CanvasProjectDispatcher:
    """In-process Canvas HTTP dispatcher replicating `/projects/<slug>/` + `/api/.../action` for Playwright."""

    def __init__(self, project_dir: str, proj_slug: str, html_entry: str) -> None:
        self.project_dir = os.path.abspath(project_dir)
        self.proj_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", proj_slug or "app") or "app"
        self.html_entry = (html_entry or "index.html").lstrip("/")
        self.engine_target = _load_engine_instance(self.project_dir, self.proj_slug)
        self.lock = threading.Lock()
        self.action_errors: List[str] = []
        self.actions_dispatched: List[str] = []

    def dispatch(self, method: str, url_path: str, body_bytes: bytes = b"") -> Tuple[int, str, bytes]:
        req_path = urllib.parse.unquote(url_path or "/")
        m_upper = (method or "GET").upper()

        if m_upper == "GET":
            if req_path == "/api/health":
                raw = json.dumps({"status": "ok", "project_slug": self.proj_slug}).encode("utf-8")
                return 200, "application/json; charset=utf-8", raw

            prefix = f"/projects/{self.proj_slug}/"
            if req_path.startswith(prefix):
                rel = req_path[len(prefix):].lstrip("/") or "index.html"
            elif req_path == f"/projects/{self.proj_slug}":
                rel = self.html_entry or "index.html"
            else:
                rel = req_path.lstrip("/") or self.html_entry or "index.html"

            candidates = [
                os.path.abspath(os.path.join(self.project_dir, rel)),
                os.path.abspath(os.path.join(self.project_dir, os.path.dirname(self.html_entry), rel)),
            ]
            target = ""
            for cand in candidates:
                if (cand == self.project_dir or cand.startswith(self.project_dir + os.sep)) and os.path.isfile(cand):
                    target = cand
                    break
            if not target:
                return 404, "text/plain; charset=utf-8", b"Not Found"

            ext = os.path.splitext(target)[1].lower()
            mime = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".json": "application/json; charset=utf-8",
                ".svg": "image/svg+xml",
                ".png": "image/png",
                ".jpg": "image/jpeg",
            }.get(ext, "application/octet-stream")
            with open(target, "rb") as fh:
                return 200, mime, fh.read()

        if m_upper == "POST":
            parse_routes = (
                f"/api/projects/{self.proj_slug}/parse_file",
                f"/api/projects/{self.proj_slug}/upload",
                "/api/parse_file",
                "/api/upload",
            )
            action_routes = (f"/api/projects/{self.proj_slug}/action", "/api/action")
            if req_path not in parse_routes and req_path not in action_routes:
                return 404, "application/json; charset=utf-8", json.dumps({"status": "error", "message": "Not Found"}).encode("utf-8")
            try:
                body = json.loads((body_bytes or b"{}").decode("utf-8") or "{}")
            except Exception:
                body = {}

            try:
                from ..tools.universal_file_ingestor import handle_builtin_file_parse_payload

                probe_payload = dict(body) if isinstance(body, dict) else {}
                if req_path in parse_routes:
                    probe_payload.setdefault("action", "parse_file")
                builtin_parsed = handle_builtin_file_parse_payload(probe_payload)
                if builtin_parsed is not None:
                    return 200, "application/json; charset=utf-8", json.dumps(builtin_parsed).encode("utf-8")
            except Exception as p_exc:
                if req_path in parse_routes:
                    return 500, "application/json; charset=utf-8", json.dumps({"status": "error", "message": str(p_exc)}).encode("utf-8")

            if self.engine_target is None:
                raw = json.dumps({"status": "error", "message": "engine.py missing or uncallable"}).encode("utf-8")
                return 404, "application/json; charset=utf-8", raw
            try:
                payload_dict = body if isinstance(body, dict) else {}
                act_name = str(payload_dict.get("action") or "get_state")
                with self.lock:
                    if callable(getattr(self.engine_target, "handle_action", None)):
                        res = self.engine_target.handle_action(payload_dict)
                    else:
                        res = self.engine_target(payload_dict)
                    self.actions_dispatched.append(act_name)
                    if isinstance(res, dict) and str(res.get("status") or "").lower() == "error":
                        msg_str = str(res.get("message") or res.get("error") or "unknown error")
                        if re.search(
                            r"\b(?:unknown\s+action|unsupported\s+action|unrecognized|not\s+found|keyerror|typeerror|attributeerror|exception)\b",
                            msg_str,
                            re.IGNORECASE,
                        ):
                            err_line = f"Backend action `{act_name}` returned error: {msg_str[:180]}"
                            if err_line not in self.action_errors:
                                self.action_errors.append(err_line)
                raw = json.dumps(res if isinstance(res, dict) else {"status": "ok", "result": res}).encode("utf-8")
                return 200, "application/json; charset=utf-8", raw
            except Exception as exc:
                err_line = f"Backend action `{str((body or {}).get('action') or 'get_state') if isinstance(body, dict) else 'unknown'}` raised exception: {exc}"
                with self.lock:
                    if err_line not in self.action_errors:
                        self.action_errors.append(err_line)
                raw = json.dumps({"status": "error", "message": str(exc)}).encode("utf-8")
                return 500, "application/json; charset=utf-8", raw

        return 405, "text/plain; charset=utf-8", b"Method Not Allowed"


def _find_chrome_executable() -> Optional[str]:
    mac_candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for path in mac_candidates:
        if os.path.isfile(path):
            return path
    for bin_name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        hit = shutil.which(bin_name)
        if hit:
            return hit
    return None


def _launch_playwright_browser(playwright_obj: Any) -> Any:
    try:
        return playwright_obj.chromium.launch(headless=True)
    except Exception:
        exe = _find_chrome_executable()
        if not exe:
            raise
        try:
            return playwright_obj.chromium.launch(executable_path=exe, headless=True)
        except Exception:
            return playwright_obj.chromium.launch(
                executable_path=exe,
                headless=True,
                args=["--no-sandbox", "--disable-gpu"],
            )


_JS_DOM_AUDIT_SCRIPT = r"""() => {
  const docEl = document.documentElement;
  const body = document.body;
  const bodyText = body ? (body.innerText || '') : '';
  const bodyTrim = bodyText.trim();
  const csBody = body ? window.getComputedStyle(body) : null;
  const vw = window.innerWidth || docEl.clientWidth || 1280;

  let cssRulesCount = 0;
  for (const sheet of Array.from(document.styleSheets || [])) {
    try {
      cssRulesCount += sheet.cssRules ? sheet.cssRules.length : 1;
    } catch (e) {
      cssRulesCount += 1;
    }
  }

  const rootCandidate = document.querySelector('main, #app, #app-shell, .container, .app') || body;
  const rootRect = rootCandidate ? rootCandidate.getBoundingClientRect() : { width: 0, height: 0 };

  const visibleButtons = [];
  const invisibleButtons = [];
  const clippedControls = [];
  const lowContrastControls = [];
  const prefilledInputs = [];
  let visibleInputsCount = 0;
  let styledButtonsCount = 0;
  let styledInputsCount = 0;

  for (const el of Array.from(document.querySelectorAll('button, input, select, textarea, [role="button"]'))) {
    const cs = window.getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') === 0) {
      continue;
    }
    const r = el.getBoundingClientRect();
    const tag = el.tagName.toLowerCase();
    const label = (el.innerText || el.value || el.getAttribute('aria-label') || el.id || tag).trim().slice(0, 40);

    if (r.width <= 1 || r.height <= 1) {
      invisibleButtons.push(label || tag);
      continue;
    }
    const bRad = parseFloat(cs.borderTopLeftRadius || '0') || 0;
    const padX = (parseFloat(cs.paddingLeft || '0') || 0) + (parseFloat(cs.paddingRight || '0') || 0);
    const padY = (parseFloat(cs.paddingTop || '0') || 0) + (parseFloat(cs.paddingBottom || '0') || 0);

    if (tag === 'button' || el.getAttribute('role') === 'button') {
      visibleButtons.push(label || 'button');
      if (bRad >= 4 || padX >= 14 || padY >= 10) {
        styledButtonsCount++;
      }
      if (cs.color && cs.backgroundColor && cs.color === cs.backgroundColor && cs.backgroundColor !== 'rgba(0, 0, 0, 0)') {
        lowContrastControls.push(label);
      }
    }
    if (tag === 'input' || tag === 'select' || tag === 'textarea') {
      const itype = (el.getAttribute('type') || 'text').toLowerCase();
      if (!['hidden', 'submit', 'button', 'reset', 'checkbox', 'radio'].includes(itype)) {
        visibleInputsCount++;
        if (bRad >= 4 || padX >= 10 || padY >= 8) {
          styledInputsCount++;
        }
      }
    }
    if (r.right > vw + 6 || r.left < -6) {
      clippedControls.push(label);
    }
    if (tag === 'input') {
      const itype = (el.getAttribute('type') || 'text').toLowerCase();
      if (!['hidden', 'submit', 'button', 'reset', 'checkbox', 'radio', 'range', 'color'].includes(itype)) {
        if ((el.value || '').trim().length > 0) {
          prefilledInputs.push(el.id || el.name || itype);
        }
      }
    }
  }

  // Visual craftsmanship check: modern grid/flex containers & visually elevated cards/surfaces
  let hasModernLayout = false;
  let hasCardOrSurface = false;
  const bodyBgVal = csBody ? csBody.backgroundColor : '';
  for (const box of Array.from(document.querySelectorAll('main, section, article, header, nav, form, div')).slice(0, 80)) {
    const cs = window.getComputedStyle(box);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    if (cs.display === 'grid' || cs.display === 'inline-grid' || cs.display === 'flex' || cs.display === 'inline-flex') {
      hasModernLayout = true;
    }
    const rad = parseFloat(cs.borderTopLeftRadius || '0') || 0;
    const hasShadow = cs.boxShadow && cs.boxShadow !== 'none';
    const hasBorder = (parseFloat(cs.borderTopWidth || '0') || 0) >= 1 && cs.borderTopStyle !== 'none';
    const distinctBg = cs.backgroundColor && cs.backgroundColor !== 'rgba(0, 0, 0, 0)' && cs.backgroundColor !== bodyBgVal;
    if (rad >= 6 && (hasShadow || hasBorder || distinctBg)) {
      hasCardOrSurface = true;
    }
  }

  const anomalies = [];
  if (/\bundefined\b/i.test(bodyTrim)) anomalies.push("literal 'undefined' rendered in visible UI text");
  if (/\[object Object\]/i.test(bodyTrim)) anomalies.push("literal '[object Object]' rendered in visible UI text");
  if (/\bNaN\b/.test(bodyTrim)) anomalies.push("literal 'NaN' rendered in visible UI text");

  const headingEl = document.querySelector('h1, h2');
  const hFontSize = headingEl ? parseFloat(window.getComputedStyle(headingEl).fontSize || '16') : 0;
  const bodyFontSize = csBody ? parseFloat(csBody.fontSize || '16') : 16;

  return {
    title: (document.title || '').trim(),
    hasHeading: !!headingEl,
    headingFontSize: hFontSize,
    hasMainLandmark: !!document.querySelector('main, [role="main"], header, section'),
    textLength: bodyTrim.length,
    textSnippet: bodyTrim.slice(0, 280),
    scrollWidth: docEl.scrollWidth,
    clientWidth: docEl.clientWidth,
    scrollHeight: docEl.scrollHeight,
    horizontalOverflow: docEl.scrollWidth > docEl.clientWidth + 4,
    rootWidth: Math.round(rootRect.width || 0),
    rootHeight: Math.round(rootRect.height || 0),
    stylesheetCount: (document.styleSheets || []).length,
    cssRulesCount,
    bodyFont: csBody ? csBody.fontFamily : '',
    bodyFontSize,
    bodyBg: csBody ? csBody.backgroundColor : '',
    bodyColor: csBody ? csBody.color : '',
    visibleButtonsCount: visibleButtons.length,
    visibleInputsCount,
    styledButtonsCount,
    styledInputsCount,
    hasModernLayout,
    hasCardOrSurface,
    visibleButtons,
    invisibleButtons,
    clippedControls,
    lowContrastControls,
    prefilledInputs,
    anomalies,
  };
}"""


def _inspect_screenshot_pixels(screenshot_path: str, use_vlm: bool = False) -> Tuple[str, Optional[float]]:
    if not screenshot_path or not os.path.isfile(screenshot_path):
        return "", None
    summary_parts: List[str] = []
    std_val: Optional[float] = None
    try:
        from PIL import Image, ImageStat

        with Image.open(screenshot_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            stat = ImageStat.Stat(rgb)
            mean_b = sum(stat.mean) / 3.0
            std_val = sum(stat.stddev) / 3.0
            summary_parts.append(f"{w}x{h}px brightness={mean_b:.1f}/255 std={std_val:.1f}")
    except Exception:
        pass

    if use_vlm:
        try:
            from ..runtime.model_runtime import get_runtime

            rt = get_runtime()
            vis = rt.analyze_image(
                screenshot_path,
                prompt=(
                    "Evaluate this rendered web application UI screenshot briefly: describe layout clarity, "
                    "alignment, visual hierarchy, overlapping/clipped elements, or missing styling."
                ),
                ocr_only=False,
            )
            ans = str((vis or {}).get("answer") or "").strip()
            if ans:
                summary_parts.append(f"VLM: {ans[:320]}")
        except Exception:
            pass

    return " | ".join(summary_parts), std_val


def _static_fallback_ui_audit(
    project_dir: str,
    html_entry: str,
    target_score: int = 85,
    canvas_observations: Optional[List[str]] = None,
) -> UiInspectionReport:
    """Graceful fallback when headless Chrome/Chromium cannot run on the host."""
    t0 = time.perf_counter()
    html_path = os.path.join(project_dir, html_entry) if html_entry else ""
    html_txt = ""
    if html_path and os.path.isfile(html_path):
        with open(html_path, "r", encoding="utf-8", errors="replace") as fh:
            html_txt = fh.read()
    critical: List[str] = []
    suggestions: List[str] = []
    score = 90
    if not html_txt.strip():
        critical.append("HTML UI entry file is empty or missing.")
        score -= 50
    if "<style" not in html_txt.lower() and ".css" not in html_txt.lower():
        critical.append("No CSS stylesheet or <style> block referenced in HTML.")
        score -= 25
    if "<title" not in html_txt.lower():
        suggestions.append("Add a descriptive <title> tag.")
        score -= 5
    for obs in (canvas_observations or []):
        critical.append(obs)
        score -= 15
    score = max(0, min(100, score))
    return UiInspectionReport(
        passed=(score >= target_score and not critical),
        score=score,
        target_score=target_score,
        backend_used="static_bs4_fallback",
        critical_issues=critical,
        suggestions=suggestions,
        canvas_observations=list(canvas_observations or []),
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


def inspect_built_app_ui(
    project_dir: str,
    proj_slug: str = "custom_app",
    html_entry: str = "index.html",
    target_score: int = 85,
    use_vlm: bool = False,
    canvas_observations: Optional[List[str]] = None,
    user_guidance: str = "",
) -> UiInspectionReport:
    """
    Renders `project_dir`/`html_entry` in a real headless Chromium/Chrome Canvas server,
    captures desktop + mobile layout metrics, tests interactive controls, checks runtime/console/network
    errors, saves `.slm_ui_preview.png`, and returns `UiInspectionReport`.
    """
    t0 = time.perf_counter()
    if not html_entry:
        return UiInspectionReport(
            passed=True,
            score=100,
            target_score=target_score,
            backend_used="no_html_ui",
            duration_ms=0.0,
        )

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return _static_fallback_ui_audit(project_dir, html_entry, target_score, canvas_observations)

    critical: List[str] = []
    suggestions: List[str] = []
    console_errors: List[str] = []
    page_errors: List[str] = []
    network_errors: List[str] = []
    interaction_notes: List[str] = []
    desktop_metrics: Dict[str, Any] = {}
    mobile_metrics: Dict[str, Any] = {}
    interactions_tested = 0
    screenshot_path = os.path.join(project_dir, ".slm_ui_preview.png")
    score = 100

    for obs in (canvas_observations or []):
        obs_clean = str(obs).strip()
        if obs_clean:
            critical.append(f"Live Canvas report: {obs_clean}")
            score -= 15

    try:
        dispatcher = _CanvasProjectDispatcher(project_dir, proj_slug, html_entry)
        base_url = f"http://127.0.0.1:8000/projects/{dispatcher.proj_slug}/{html_entry.lstrip('/')}"
        with sync_playwright() as p:
            browser = None
            try:
                browser = _launch_playwright_browser(p)
                context = browser.new_context(viewport={"width": 1280, "height": 800})

                def _fulfill_canvas_route(route: Any) -> None:
                    req = route.request
                    parsed = urllib.parse.urlparse(req.url)
                    body_raw = b""
                    try:
                        post_data = req.post_data_buffer or req.post_data
                        if isinstance(post_data, bytes):
                            body_raw = post_data
                        elif isinstance(post_data, str):
                            body_raw = post_data.encode("utf-8")
                    except Exception:
                        body_raw = b""
                    status_code, content_type, data = dispatcher.dispatch(req.method, parsed.path, body_raw)
                    route.fulfill(
                        status=status_code,
                        content_type=content_type,
                        headers={"Cache-Control": "no-store"},
                        body=data,
                    )

                context.route("http://127.0.0.1:8000/**", _fulfill_canvas_route)
                page = context.new_page()
                page.set_default_timeout(4000)

                dialogs_seen: List[str] = []

                def _on_dialog(dlg: Any) -> None:
                    try:
                        dialogs_seen.append(str(dlg.message or "")[:240])
                        dlg.dismiss()
                    except Exception:
                        pass

                page.on("dialog", _on_dialog)
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text[:260]) if msg.type == "error" else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)[:260]))
                page.on(
                    "response",
                    lambda resp: (
                        network_errors.append(f"HTTP {resp.status} {resp.url}")
                        if resp.status >= 400 and not resp.url.endswith("/favicon.ico")
                        else None
                    ),
                )
                page.on(
                    "requestfailed",
                    lambda req: (
                        network_errors.append(f"FAILED {req.url} ({req.failure})")
                        if not req.url.endswith("/favicon.ico")
                        else None
                    ),
                )

                page.goto(base_url, wait_until="domcontentloaded")
                page.wait_for_timeout(300)

                desktop_metrics = page.evaluate(_JS_DOM_AUDIT_SCRIPT) or {}

                # Probe interactive controls gently (fill empty inputs -> test file uploads -> click non-destructive buttons)
                text_before = (desktop_metrics.get("textSnippet") or "")
                try:
                    filled_count = page.evaluate(
                        """() => {
                          let cnt = 0;
                          for (const inp of document.querySelectorAll('input, textarea')) {
                            const cs = window.getComputedStyle(inp);
                            if (cs.display === 'none' || cs.visibility === 'hidden' || inp.disabled || inp.readOnly) continue;
                            const t = (inp.getAttribute('type') || 'text').toLowerCase();
                            if (['hidden', 'submit', 'button', 'reset', 'checkbox', 'radio', 'file'].includes(t)) continue;
                            if (!inp.value) {
                              inp.value = (t === 'number' || t === 'range') ? '42' : (t === 'email' ? 'test@example.com' : 'Sample Check');
                              inp.dispatchEvent(new Event('input', { bubbles: true }));
                              inp.dispatchEvent(new Event('change', { bubbles: true }));
                              cnt++;
                            }
                          }
                          return cnt;
                        }"""
                    )
                    if filled_count:
                        interaction_notes.append(f"Filled {filled_count} visible input control(s) cleanly.")
                except Exception:
                    pass

                # End-to-End File Upload Functional Probe (`<input type="file">`)
                already_clicked_upload_btn = False
                file_probe_info = page.evaluate(
                    """() => {
                      const f = document.querySelector('input[type="file"]');
                      if (!f || f.disabled) return null;
                      return { accept: (f.getAttribute('accept') || '').toLowerCase(), id: f.id || '' };
                    }"""
                )
                if isinstance(file_probe_info, dict):
                    accept_str = str(file_probe_info.get("accept") or "")
                    guidance_l = (user_guidance or "").lower()
                    probe_pdf = (".pdf" in accept_str) or ("application/pdf" in accept_str) or ("pdf" in guidance_l)
                    try:
                        if probe_pdf:
                            from ..tools.universal_file_ingestor import build_sample_pdf_bytes

                            sample_buf = build_sample_pdf_bytes()
                            sample_name = "Acct_Statement_Check.pdf"
                            sample_mime = "application/pdf"
                        else:
                            sample_buf = (
                                b"date,amount,description\n"
                                b"2026-01-14,85.50,Dining at Bistro Restaurant\n"
                                b"2026-01-18,124.00,Electricity Utility Bill\n"
                            )
                            sample_name = "sample_records.csv"
                            sample_mime = "text/csv"

                        pre_upload_text = page.evaluate("() => (document.body ? document.body.innerText : '')") or ""
                        dialogs_before_upload = len(dialogs_seen)
                        page.locator('input[type="file"]').first.set_input_files(
                            {"name": sample_name, "mimeType": sample_mime, "buffer": sample_buf}
                        )
                        page.wait_for_timeout(180)
                        up_btn_idx = page.evaluate(
                            """() => {
                              const elems = Array.from(document.querySelectorAll('button, input[type="submit"], [role="button"]'));
                              for (let i = 0; i < elems.length; i++) {
                                const el = elems[i];
                                const cs = window.getComputedStyle(el);
                                const r = el.getBoundingClientRect();
                                if (cs.display === 'none' || cs.visibility === 'hidden' || el.disabled || r.width <= 1 || r.height <= 1) continue;
                                const lbl = (el.innerText || el.value || el.id || '').trim();
                                if (/upload|import|process|parse|analyze|submit/i.test(lbl)) return i;
                              }
                              return -1;
                            }"""
                        )
                        if isinstance(up_btn_idx, int) and up_btn_idx >= 0:
                            page.locator('button, input[type="submit"], [role="button"]').nth(up_btn_idx).click(timeout=1500)
                            already_clicked_upload_btn = True
                        page.wait_for_timeout(420)
                        interactions_tested += 1
                        interaction_notes.append(f"Probed file upload with `{sample_name}` ({len(sample_buf)}B).")

                        upload_dialogs = dialogs_seen[dialogs_before_upload:]
                        for d_msg in upload_dialogs:
                            if re.search(r"unsupported|invalid|error|failed|please\s+upload\s+a\s+csv", d_msg, re.I):
                                critical.append(
                                    f"Uploading `{sample_name}` triggered blocking error alert: \"{d_msg}\" — "
                                    f"file selection is allowed in HTML, but `{sample_name}` processing was rejected in JS!"
                                )
                                score -= 35

                        post_upload_state = page.evaluate(
                            """() => {
                              const ld = document.getElementById('loading') || document.querySelector('.loading');
                              let loadingStuck = false;
                              if (ld) {
                                const cs = window.getComputedStyle(ld);
                                loadingStuck = cs.display !== 'none' && cs.visibility !== 'hidden' && (ld.innerText || '').trim().length > 0;
                              }
                              const bodyTxt = document.body ? (document.body.innerText || '') : '';
                              return { loadingStuck, bodyTxt };
                            }"""
                        ) or {}
                        if post_upload_state.get("loadingStuck"):
                            critical.append(
                                f"Loading indicator (`#loading`) remained stuck visible after uploading `{sample_name}` — ensure `hideLoading()` runs in `finally`."
                            )
                            score -= 20
                        post_body_txt = str(post_upload_state.get("bodyTxt") or "")
                        if probe_pdf and not upload_dialogs:
                            rendered_sample = any(
                                kw in post_body_txt.lower()
                                for kw in ("bistro", "electricity", "supermarket", "85.5", "124", "305.75")
                            )
                            if not rendered_sample and post_body_txt.strip() == pre_upload_text.strip():
                                critical.append(
                                    f"Selecting & uploading `{sample_name}` produced zero processed output in the UI (stub/no-op handler detected) — "
                                    "read binary file via `readAsDataURL`, POST `{action: 'parse_file', filename, content_base64}` to `API_URL`, pass extracted transactions to the domain engine, and render results!"
                                )
                                score -= 30
                    except Exception as f_exc:
                        interaction_notes.append(f"File upload probe note: {str(f_exc)[:120]}")

                # Collect visible clickable buttons, putting clear/reset/delete last (and skipping upload btn if already probed)
                btn_selectors = page.evaluate(
                    """(skipUpload) => {
                      const out = [];
                      const elems = Array.from(document.querySelectorAll('button, input[type="submit"], [role="button"]'));
                      for (let i = 0; i < elems.length; i++) {
                        const el = elems[i];
                        const cs = window.getComputedStyle(el);
                        const r = el.getBoundingClientRect();
                        if (cs.display === 'none' || cs.visibility === 'hidden' || el.disabled || r.width <= 1 || r.height <= 1) continue;
                        const lbl = (el.innerText || el.value || el.getAttribute('aria-label') || el.id || 'btn').trim();
                        if (skipUpload && /upload|import/i.test(lbl)) continue;
                        out.push({ idx: i, label: lbl.slice(0, 40), destructive: /reset|clear|delete|remove/i.test(lbl) });
                      }
                      out.sort((a, b) => Number(a.destructive) - Number(b.destructive));
                      return out.slice(0, 5);
                    }""",
                    already_clicked_upload_btn,
                ) or []

                for btn_info in btn_selectors:
                    try:
                        locator = page.locator('button, input[type="submit"], [role="button"]').nth(btn_info["idx"])
                        locator.click(timeout=1500)
                        page.wait_for_timeout(140)
                        interactions_tested += 1
                        interaction_notes.append(f"Clicked `{btn_info['label']}` cleanly.")
                    except Exception as click_exc:
                        interaction_notes.append(f"Click `{btn_info['label']}` note: {str(click_exc)[:120]}")

                post_metrics = page.evaluate(_JS_DOM_AUDIT_SCRIPT) or {}
                text_after = (post_metrics.get("textSnippet") or "")
                if post_metrics.get("anomalies"):
                    for anom in post_metrics["anomalies"]:
                        if anom not in (desktop_metrics.get("anomalies") or []):
                            desktop_metrics.setdefault("anomalies", []).append(anom)
                if interactions_tested > 0 and text_after == text_before and not any(
                    "Clicked" in n for n in interaction_notes
                ):
                    suggestions.append("Verify primary controls update visible UI state when interacted with.")

                # Save Desktop rendered screenshot before switching to Mobile check
                page.screenshot(path=screenshot_path, full_page=False)

                # Mobile responsive check (390x844)
                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_timeout(200)
                mobile_metrics = page.evaluate(_JS_DOM_AUDIT_SCRIPT) or {}
            finally:
                if browser is not None:
                    browser.close()
    except Exception as exc:
        # Only fall back if Chrome failed to start at all; otherwise record runtime error
        if not desktop_metrics:
            return _static_fallback_ui_audit(project_dir, html_entry, target_score, canvas_observations)
        critical.append(f"UI browser evaluation error: {exc}")
        score -= 20

    visual_summary, pixel_std = _inspect_screenshot_pixels(screenshot_path, use_vlm=use_vlm)

    # Deduplicate captured runtime & backend action errors and apply crisp scoring rubric
    for p_err in dict.fromkeys(page_errors):
        critical.append(f"Uncaught JavaScript exception: {p_err}")
        score -= 25
    for c_err in dict.fromkeys(console_errors):
        critical.append(f"Browser console error: {c_err}")
        score -= 15
    for n_err in dict.fromkeys(network_errors):
        critical.append(f"Failed HTTP request: {n_err}")
        score -= 20
    try:
        for a_err in dict.fromkeys(getattr(dispatcher, "action_errors", []) or []):
            critical.append(f"Frontend-Backend contract defect: {a_err}")
            score -= 22
    except UnboundLocalError:
        pass

    if int(desktop_metrics.get("textLength") or 0) < 12 or int(desktop_metrics.get("rootHeight") or 0) < 24:
        critical.append("Rendered UI appears blank or collapsed (missing visible content or 0px container height).")
        score -= 40
    if pixel_std is not None and pixel_std < 3.5:
        critical.append(f"Rendered UI screenshot is visually blank/monotone (pixel std={pixel_std:.1f}).")
        score -= 35

    if desktop_metrics.get("horizontalOverflow"):
        critical.append(
            f"Desktop layout overflows horizontally (scrollWidth={desktop_metrics.get('scrollWidth')} > clientWidth={desktop_metrics.get('clientWidth')})."
        )
        score -= 15
    if mobile_metrics.get("horizontalOverflow"):
        critical.append(
            f"Mobile layout (390px) overflows horizontally (scrollWidth={mobile_metrics.get('scrollWidth')} > clientWidth={mobile_metrics.get('clientWidth')})."
        )
        score -= 15

    clipped = sorted(set((desktop_metrics.get("clippedControls") or []) + (mobile_metrics.get("clippedControls") or [])))
    if clipped:
        critical.append(f"Interactive control(s) clipped outside viewport: {clipped[:5]}")
        score -= 12

    if desktop_metrics.get("invisibleButtons"):
        critical.append(f"Zero-sized / invisible interactive control(s) detected: {desktop_metrics['invisibleButtons'][:5]}")
        score -= 12
    if desktop_metrics.get("lowContrastControls"):
        critical.append(f"Foreground/background color collision on control(s): {desktop_metrics['lowContrastControls'][:5]}")
        score -= 15

    if desktop_metrics.get("anomalies"):
        for anom in desktop_metrics["anomalies"]:
            critical.append(f"Rendered UI text anomaly: {anom}")
            score -= 20

    if desktop_metrics.get("prefilledInputs"):
        critical.append(f"Pre-filled input values found at initial render: {desktop_metrics['prefilledInputs']}")
        score -= 12

    css_rules = int(desktop_metrics.get("cssRulesCount") or 0)
    body_font = str(desktop_metrics.get("bodyFont") or "").lower()
    if css_rules == 0:
        critical.append("Zero CSS rules loaded in rendered browser (`styles.css` missing or unstyled HTML).")
        score -= 25
    elif css_rules < 3:
        suggestions.append("Expand CSS styling with spacing, card elevation, typography hierarchy, and button states.")
        score -= 8

    if "times" in body_font and not any(k in body_font for k in ("inter", "system-ui", "sans", "segoe", "roboto", "helvetica", "arial")):
        suggestions.append("Use a crisp modern UI sans-serif font stack instead of default serif `Times`.")
        score -= 5
    if not desktop_metrics.get("title"):
        suggestions.append("Add a descriptive `<title>` in `<head>`.")
        score -= 5
    if not desktop_metrics.get("hasHeading"):
        suggestions.append("Include a clear visible `<h1>` or `<h2>` application header.")
        score -= 5
    if not desktop_metrics.get("hasMainLandmark"):
        suggestions.append("Wrap primary app workspace in semantic `<main>` or `<section>` landmarks.")
        score -= 4
    if float(desktop_metrics.get("bodyFontSize") or 16.0) < 13.0:
        suggestions.append("Increase base body font size to >= 14px for legibility.")
        score -= 5

    # Honest visual craftsmanship scoring (prevents rubber-stamping 100/100 on bare/flat HTML controls)
    vis_btns = int(desktop_metrics.get("visibleButtonsCount") or 0)
    styled_btns = int(desktop_metrics.get("styledButtonsCount") or 0)
    vis_inps = int(desktop_metrics.get("visibleInputsCount") or 0)
    styled_inps = int(desktop_metrics.get("styledInputsCount") or 0)
    if vis_btns > 0 and styled_btns == 0:
        suggestions.append("Buttons look browser-default: style buttons with comfortable padding, rounded corners, clear primary/secondary contrast, and hover transitions.")
        score -= 3
    if vis_inps > 0 and styled_inps == 0:
        suggestions.append("Form inputs/selects look browser-default: add consistent padding, rounded borders, subtle background fill, and `:focus-visible` focus rings.")
        score -= 2
    if (vis_btns + vis_inps) >= 2 and not desktop_metrics.get("hasModernLayout") and not desktop_metrics.get("hasCardOrSurface"):
        suggestions.append("Layout appears flat/ungrouped: organize controls and content into visually distinct cards/panels using CSS Grid/Flexbox with clear spacing and subtle elevation.")
        score -= 2
    h_fs = float(desktop_metrics.get("headingFontSize") or 0.0)
    b_fs = float(desktop_metrics.get("bodyFontSize") or 16.0)
    if desktop_metrics.get("hasHeading") and h_fs > 0 and (h_fs / max(1.0, b_fs)) < 1.25:
        suggestions.append("Strengthen typographic hierarchy so headings clearly stand out above body text.")
        score -= 2

    score = max(0, min(100, score))
    passed = (score >= target_score) and (len(critical) == 0)

    return UiInspectionReport(
        passed=passed,
        score=score,
        target_score=target_score,
        backend_used="playwright_chromium",
        critical_issues=critical,
        suggestions=suggestions,
        console_errors=list(dict.fromkeys(console_errors)),
        page_errors=list(dict.fromkeys(page_errors)),
        network_errors=list(dict.fromkeys(network_errors)),
        interactions_tested=interactions_tested,
        interaction_notes=interaction_notes,
        desktop_metrics=desktop_metrics,
        mobile_metrics=mobile_metrics,
        screenshot_path=screenshot_path if os.path.isfile(screenshot_path) else "",
        visual_summary=visual_summary,
        canvas_observations=list(canvas_observations or []),
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
