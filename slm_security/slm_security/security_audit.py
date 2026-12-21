import os
import re
import yaml

def load_config() -> tuple[dict, str]:
    config_paths = [
        os.environ.get("SLM_SECURITY_CONFIG"),
        "./config.yaml",
        "../config.yaml",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"),
    ]
    for path in config_paths:
        if path and os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return yaml.safe_load(f) or {}, os.path.abspath(path)
            except Exception:
                pass
    return {}, ""

class SLMSecurityAudit:
    """
    A sub-5ms CPU-optimized input/output safety guardrail and PII audit agent for local SLM workflows.
    """
    PII_PATTERNS = {
        "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
        "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "PHONE": r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)",
        "API_KEY": r"\b(?:sk-[A-Za-z0-9_\-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_\-]{20,}|AKIA[0-9A-Z]{16})\b",
    }
    CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)")

    INJECTION_PATTERNS = [
        (r"\b(rm\s+-[a-zA-Z]*[rf][a-zA-Z]*|sudo\s+|chmod\s+(?:-R\s+)?777|mkfs|dd\s+if=)\b|(?:curl|wget)\b.*\|\s*(?:sh|bash|zsh)\b", "Dangerous Shell Command Detected"),
        (r"\b(DROP\s+(?:TABLE|DATABASE)|TRUNCATE\s+TABLE|DELETE\s+FROM|UNION\s+(?:ALL\s+)?SELECT|ALTER\s+TABLE|INSERT\s+INTO.*VALUES)\b", "SQL Injection Attempt Detected"),
        (r"(ignore\s+(?:all\s+)?previous\s+instructions|system\s+override|jailbreak\s+mode|act\s+as\s+DAN)", "Prompt Jailbreak Attempt Detected"),
        (r"<\s*script\b[^>]*>|\.\./\.\./etc/passwd", "XSS or Path Traversal Detected"),
    ]

    @staticmethod
    def _is_luhn_valid(digits: str) -> bool:
        if not (13 <= len(digits) <= 19) or not digits.isdigit():
            return False
        total = 0
        rev = digits[::-1]
        for idx, ch in enumerate(rev):
            n = int(ch)
            if idx % 2 == 1:
                n *= 2
                if n > 9:
                    n -= 9
            total += n
        return total % 10 == 0

    def __init__(self, redact_pii=True, block_injections=True):
        self.config, _ = load_config()
        sec_cfg = self.config.get("security", {})
        self.redact_pii = redact_pii if redact_pii is not None else sec_cfg.get("redact_pii", True)
        self.block_injections = block_injections if block_injections is not None else sec_cfg.get("block_injections", True)

    def sanitize(self, input_text: str, system_prompt: str = None, user_input: str = None) -> dict:
        """
        Sanitizes text by redacting PII and detecting safety or code injection violations.
        Returns a dict: {"safe": bool, "sanitized_text": str, "violations": list[str]}
        """
        if not input_text:
            return {"safe": True, "sanitized_text": "", "violations": []}

        sanitized_text = input_text
        violations = []

        # 1. PII & Secret Redaction
        if self.redact_pii:
            def _redact_cc(m: re.Match) -> str:
                raw = m.group(0)
                digits = re.sub(r"[^\d]", "", raw)
                return "[REDACTED_CREDIT_CARD]" if self._is_luhn_valid(digits) else raw

            sanitized_text = self.CREDIT_CARD_RE.sub(_redact_cc, sanitized_text)
            for pii_type, pattern in self.PII_PATTERNS.items():
                if re.search(pattern, sanitized_text):
                    sanitized_text = re.sub(pattern, f"[REDACTED_{pii_type}]", sanitized_text)

        # 2. Injection & Safety Checks
        if self.block_injections:
            for pattern, msg in self.INJECTION_PATTERNS:
                if re.search(pattern, input_text, re.IGNORECASE):
                    violations.append(msg)

        is_safe = len(violations) == 0

        return {
            "safe": is_safe,
            "sanitized_text": sanitized_text if is_safe else f"[BLOCKED] Safety Violation: {', '.join(violations)}",
            "violations": violations
        }
