"""
Plane 7: Live Streaming Repetition & Degeneration Guard (`StreamDegenerationGuard`).

Detects runaway token repetition loops (character floods or repeated multi-word phrases)
in real time on small quantized models and cleanly trims the repeated tail.
"""

from __future__ import annotations


import re
from typing import Any, Dict, List


_TRAILING_INCOMPLETE_WORD_RE = re.compile(
    r"(?:\b(?:a|an|the|to|for|with|and|or|but|because|which|that|where|when|while|if|in|on|of|by|into|from|as|is|are|was|were|be|have|has|will|can|should|would|could)\s*)$",
    re.IGNORECASE,
)


def text_looks_truncated(text: str, finish_reason: str = "") -> bool:
    """Detects unclosed code fences or mid-sentence/mid-syntax cutoffs cleanly."""
    stripped = (text or "").strip()
    if not stripped:
        return True

    # Unclosed triple-backtick code block is always truncated
    if stripped.count("```") % 2 == 1:
        return True

    if finish_reason == "length":
        if re.search(r"(?:^|\s)\d+\.\s*$", stripped):
            return True
        if not stripped.endswith((".", "!", "?", "```", "`", ")", "]", "}", "\"", "'", "|", ">")):
            return True
        if _TRAILING_INCOMPLETE_WORD_RE.search(stripped):
            return True

    # Check obvious mid-clause / mid-expression endings even without finish_reason="length"
    is_json_like = (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    )
    if not is_json_like and len(stripped) >= 80:
        if stripped[-1] in (",", ";", "(", "[", "{"):
            return True
        if _TRAILING_INCOMPLETE_WORD_RE.search(stripped):
            return True
        last_line = stripped.splitlines()[-1].strip()
        if (
            len(last_line) >= 60
            and not last_line.startswith(("#", ">", "|", "-", "*"))
            and re.search(r"[a-z]\s*$", last_line)
            and not stripped.endswith((".", "!", "?", "```", "`", ")", "]", "}", "\"", "'", "|", ">"))
        ):
            return True

    return False


def merge_continuation_with_delta(prefix: str, continuation: str) -> tuple[str, str]:
    """Appends `continuation` onto `prefix`, deduplicating overlap and returning `(merged, appended_delta)`."""
    base = prefix or ""
    tail = (continuation or "").lstrip()
    if not base.strip():
        return tail, tail
    if not tail:
        return base, ""

    trimmed_base = base.rstrip()
    trailing_ws = base[len(trimmed_base) :]

    # Remove overlapping tail up to 120 characters so the join reads seamlessly
    max_probe = min(120, len(trimmed_base), len(tail))
    overlap = 0
    for k in range(max_probe, 4, -1):
        if trimmed_base.endswith(tail[:k]):
            overlap = k
            break

    rem = tail[overlap:] if overlap > 0 else tail
    if not rem:
        return base, ""

    if trailing_ws:
        delta = rem
    elif trimmed_base and trimmed_base[-1].isalnum() and rem[0].isalnum():
        delta = f" {rem}"
    elif trimmed_base.endswith("```") and not rem.startswith("\n"):
        delta = f"\n{rem}"
    else:
        delta = rem
    return f"{base}{delta}", delta


def merge_continuation_text(prefix: str, continuation: str) -> str:
    """Appends a continuation pass onto `prefix`, deduplicating any overlapped tail seam."""
    merged, _ = merge_continuation_with_delta(prefix, continuation)
    return merged


def recover_or_continue_generation(
    *,
    runtime: Any,
    role: str,
    reasoning_effort: str,
    messages: List[Dict[str, str]],
    text: str,
    reasoning_text: str,
    finish_reason: str,
    degeneration_triggered: bool,
    max_tokens: int,
    temperature: float = 0.15,
    cancel_token: Any = None,
    bus: Any = None,
    run_id: str = "",
    session_id: str = "",
    agent_label: str = "assistant",
    grammar: Any = None,
    token_event_type: Any = None,
) -> tuple[str, bool]:
    """
    Shared recovery & continuation guard after streaming/generation:
    1) If `<think>` consumed the entire budget leaving visible `text` empty, synthesize/surface an answer.
    2) If `text` cut off mid-sentence or with an unclosed code fence, perform one bounded continuation.
    Returns `(final_text, emitted_live_delta)`.
    """
    current = text or ""
    r_clean = (reasoning_text or "").strip()

    if not current.strip() and r_clean and grammar is None:
        synth_msgs = list(messages) + [
            {"role": "assistant", "content": f"<think>\n{r_clean[-1800:]}\n</think>"},
            {
                "role": "user",
                "content": "Based on the reasoning above, write the complete final response cleanly now without `<think>` tags.",
            },
        ]
        gen_rec = runtime.generate(
            role=role,
            reasoning_effort=reasoning_effort,
            messages=synth_msgs,
            max_tokens=max(400, min(1024, int(max_tokens or 1200))),
            temperature=min(0.2, float(temperature or 0.15)),
            enable_thinking=False,
            cancel_token=cancel_token,
        )
        recovered = (gen_rec.text or "").strip() or f"### Reasoning\n\n{r_clean}"
        if bus is not None and run_id and token_event_type is not None:
            bus.emit(token_event_type, run_id, session_id, text=recovered, agent=agent_label)
        return recovered, True

    if (
        current.strip()
        and not degeneration_triggered
        and grammar is None
        and text_looks_truncated(current, finish_reason)
    ):
        cont_msgs = list(messages) + [
            {"role": "assistant", "content": current[-2200:]},
            {
                "role": "user",
                "content": (
                    "Your previous response stopped before completing cleanly. Continue directly from "
                    "the exact cutoff word or line without repeating prior lines or adding preambles."
                ),
            },
        ]
        gen_cont = runtime.generate(
            role=role,
            reasoning_effort=reasoning_effort,
            messages=cont_msgs,
            max_tokens=max(320, min(900, int(max_tokens or 1200) // 2)),
            temperature=min(0.2, float(temperature or 0.15)),
            enable_thinking=False,
            cancel_token=cancel_token,
        )
        merged, added_delta = merge_continuation_with_delta(current, gen_cont.text or "")
        if added_delta and bus is not None and run_id and token_event_type is not None:
            bus.emit(token_event_type, run_id, session_id, text=added_delta, agent=agent_label)
        return merged, bool(added_delta)

    return current, False


class StreamDegenerationGuard:
    def __init__(self, window_chars: int = 800, phrase_len: int = 36, max_repeats: int = 4) -> None:
        self.window_chars = window_chars
        self.phrase_len = phrase_len
        self.max_repeats = max_repeats
        self._text = ""
        self.triggered = False
        self._trim_tail_chars = 0

    def push(self, piece: str) -> bool:
        """Appends `piece`; returns `True` if consecutive runaway degeneration is detected."""
        if not piece or self.triggered:
            return self.triggered
        self._text += piece
        tail = self._text[-self.window_chars :]

        # 1. Single-character runaway flood (e.g. 90 identical non-formatting chars)
        if len(tail) >= 96:
            last_ch = tail[-1]
            if last_ch not in (" ", "\n", "\t", "-", "=", "*", "_", "#", "`", ".", "|", ":") and tail[-90:] == (
                last_ch * 90
            ):
                self.triggered = True
                self._trim_tail_chars = 87
                return True

        # 2. Strict consecutive periodic tail loop (zero false positives on structured tables/code/JSON)
        min_period = 18
        max_period = min(200, len(tail) // max(3, self.max_repeats - 1))
        for period in range(min_period, max_period + 1):
            repeats = 3 if period >= max(48, self.phrase_len) else max(4, self.max_repeats)
            span = period * repeats
            if len(tail) < span:
                continue
            block = tail[-period:]
            stripped_block = block.strip()
            if (
                len(stripped_block) >= 14
                and len(set(stripped_block)) >= 4
                and "/api/harness/download/" not in block
                and "Download " not in block
                and tail[-span:] == block * repeats
            ):
                self.triggered = True
                self._trim_tail_chars = period * (repeats - 1)
                return True

        return False

    def clean_text(self) -> str:
        if not self.triggered:
            return self._text
        if self._trim_tail_chars > 0 and self._trim_tail_chars < len(self._text):
            return self._text[: -self._trim_tail_chars].rstrip()
        return self._text.rstrip()
