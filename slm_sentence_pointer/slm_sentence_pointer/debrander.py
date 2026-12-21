"""
3-Stage Tier-Aware Banking De-Branding, Number Perturbation & Zero-Leak Validation Pipeline.

Neutralizes all bank names, sub-brands, card/account tiers, mobile apps, chatbots, URLs,
IFSC codes, SMS shortcodes, and toll-free numbers from Axis Bank, HDFC Bank, ICICI Bank
(and cross-referenced Indian banks/partners) into natural, bank-agnostic retail banking prose.

Prevents the "Over-Genericization Collision" bug by mapping distinct product tiers to distinct
functional banking archetypes rather than collapsing every card/account to the same noun.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# Ordered longest-match-first rules mapping proprietary brands -> functional banking archetypes.
# Grouping into semantic tiers prevents comparisons (e.g., Regalia vs Infinia) from colliding!
TIER_AWARE_BRAND_RULES: List[Tuple[str, str]] = [
    # --- Emails, URLs, IFSCs, Shortcodes & Helplines (run BEFORE word-level bank replacements!) ---
    (r"[a-zA-Z0-9._%+-]+@(?:axisbank|hdfcbank|icicibank|axis|hdfc|icici)\.[a-zA-Z.]+", "the customer support email address"),
    (r"https?://[^\s<>\"')]+", "the bank's official website"),
    (r"\b(?:www\.)?(?:axisbank|hdfcbank|icicibank|payzapp|smartbuy|imobilepay)\.(?:com|in|co\.in)(?:/[^\s<>\"')]*)?", "the bank's official website"),
    (r"\b(?:UTIB|HDFC|ICIC|SBIN|KKBK|IDFB|YESB|INDB|FDRL)0[A-Z0-9]{6}\b", "the branch IFSC code"),
    (r"\b(?:1800|1860)[\s\-]?\d{2,4}[\s\-]?\d{3,4}(?:[\s\-]?\d{1,4})?\b", "the customer care helpline"),
    (r"(?:\+91[\s\-]?)?(?:022|080|044|011|040|079)[\s\-]?\d{6,8}\b", "the customer care helpline"),
    (r"\b(?:56767\d{0,4}|56161\d{0,4}|9215676766|9289200017|7208933148)\b", "the designated SMS shortcode"),

    # --- Digital Apps, Portals, Chatbots & Payment Platforms ---
    (r"\bopen\s+by\s+Axis\s+Bank\b", "the mobile banking app"),
    (r"\bAxis\s+Mobile(?:\s+App)?\b", "the mobile banking app"),
    (r"\biMobile\s+Pay(?:\s+App)?\b", "the mobile banking app"),
    (r"\biMobile(?:\s+App)?\b", "the mobile banking app"),
    (r"\bPayZapp(?:\s+wallet|\s+app)?\b", "the digital payments app"),
    (r"\bMyCards(?:\s+portal)?\b", "the card self-service portal"),
    (r"\bXpressWay(?:\s+portal)?\b", "the digital self-service portal"),
    (r"\bSmartBuy(?:\s+portal)?\b", "the rewards redemption portal"),
    (r"\bGrab\s+Deals\b", "the rewards offers portal"),
    (r"\bSmartHub(?:\s+Vyapar)?\b", "the merchant payments app"),
    (r"\bInstaBIZ(?:\s+app)?\b", "the business mobile banking app"),
    (r"\bTrade\s+Emerge\b", "the trade banking portal"),
    (r"\bMoney2India\b", "the inward remittance portal"),
    (r"\bMoney2World\b", "the outward forex remittance portal"),
    (r"\bRemitNow\b", "the outward forex remittance service"),
    (r"\b(?:HDFC\s+Bank\s+|ICICI\s+Bank\s+|Axis\s+Bank\s+)?NetBanking\b", "the internet banking portal"),
    (r"\bInternet\s+Banking\s+\(iBank\)\b", "the internet banking portal"),
    (r"\bAsk\s+Eva\b", "the virtual banking assistant"),
    (r"\bAxis\s+AHA!?\b", "the virtual banking assistant"),
    (r"\biPal(?:\s+chatbot)?\b", "the virtual banking assistant"),
    (r"\bEva(?:\s+chatbot)\b", "the virtual banking assistant"),

    # --- Wealth & Savings Account Sub-Brands (Tier-Distinct) ---
    (r"\bBurgundy\s+Private\b", "a private wealth banking account"),
    (r"\bBurgundy(?:\s+Account|\s+Savings|\s+tier|\s+customer)?\b", "a premier wealth banking account"),
    (r"\bImperia(?:\s+Banking|\s+Account|\s+customer)?\b", "a private wealth banking account"),
    (r"\bPreferred\s+Banking\b", "a premier priority banking account"),
    (r"\bClassic\s+Banking\b", "a priority relationship banking account"),
    (r"\bTitanium\s+Privilege\b", "a privilege tier savings account"),
    (r"\bSavingsMax(?:\s+Account)?\b", "a high-tier retail savings account"),
    (r"\bDigiSave\s+Youth(?:\s+Account)?\b", "a digital youth savings account"),
    (r"\b(?:EasyAccess|ASAP\s+Instant|Insta\s+Save|InstaSave|Amaze)\s*(?:Digital\s+)?(?:Savings\s+Account|Account)?\b", "an instant digital savings account"),
    (r"\b(?:Liberty|Prestige)\s+Savings\s+Account\b", "a flexible spend-linked savings account"),
    (r"\b(?:Young\s+Stars|Smart\s+Star|Kids\s+Advantage)\s*(?:Account)?\b", "a minor savings account"),
    (r"\bWomen'?s\s+Advantage(?:\s+Account)?\b", "a specialized retail savings account"),

    # --- Fixed / Recurring Deposit & Auto-Sweep Sub-Brands ---
    (r"\b(?:MoneyMultiplier|Encash\s*24(?:\s+Flexi)?|Auto\s+Fixed\s+Deposit|Sweep[\-\s]?in\s+FD)\b", "an auto-sweep linked fixed deposit"),
    (r"\biWish(?:\s+Goal\s+Based|\s+Flexible)?(?:\s+RD|\s+Recurring\s+Deposit)?\b", "a flexible goal-based recurring deposit"),
    (r"\b(?:Express\s+FD|FD\s+Xtra)\b", "an instant digital fixed deposit"),
    (r"\bFixed\s+Deposit\s+Plus\b", "a high-value non-callable fixed deposit"),
    (r"\b(?:Golden\s+Years\s+FD|Senior\s+Citizen\s+Care\s+FD)\b", "a special senior citizen fixed deposit"),

    # --- Credit & Debit Card Sub-Brands (4 Distinct Tiers + Co-Brand) ---
    (r"\b(?:Infinia(?:\s+Metal)?|Diners\s+Club\s+Black(?:\s+Metal)?|Magnus(?:\s+for\s+Burgundy)?|Emeralde(?:\s+Private\s+Metal)?|Diamant|Reserve\s+Credit\s+Card)\b", "a super-premium credit card"),
    (r"\b(?:Regalia\s+Gold|Regalia|Diners\s+Club\s+Privilege|Sapphiro|Atlas\s+Credit\s+Card|Select\s+Credit\s+Card|Privilege\s+Credit\s+Card)\b", "a premium travel rewards credit card"),
    (r"\b(?:Rubyx|Diners\s+Club\s+Miles|Platinum\s+Times|Coral\s+Credit\s+Card|Coral)\b", "a mid-tier rewards credit card"),
    (r"\b(?:Millennia|MoneyBack\+|MoneyBack|Freedom\s+Credit\s+Card|ACE\s+Credit\s+Card|MY\s*ZONE|MyZone|NEO\s+Credit\s+Card|Neo\s+Card)\b", "a standard cashback credit card"),
    (r"\b(?:Tata\s+Neu(?:\s+Plus|\s+Infinity)?|Amazon\s+Pay\s+ICICI(?:\s+Bank)?|Flipkart\s+Axis(?:\s+Bank)?|Airtel\s+Axis(?:\s+Bank)?|Swiggy\s+HDFC(?:\s+Bank)?|IndianOil\s+(?:Axis|HDFC)(?:\s+Bank)?|Vistara\s+Axis(?:\s+Bank)?|MakeMyTrip\s+ICICI(?:\s+Bank)?|Manchester\s+United\s+ICICI)\s*(?:Credit\s+Card|Card)?\b", "a co-branded retail credit card"),

    # --- Loans & EMI Sub-Brands ---
    (r"\b(?:Xpress\s+Credit|24x7\s+Personal\s+Loan|Insta\s+Personal\s+Loan)\b", "an instant pre-approved personal loan"),
    (r"\b(?:Insta\s+Jumbo\s+Loan|Jumbo\s+Loan|InstaLoan)\b", "a pre-approved credit-card loan"),
    (r"\b(?:SmartEMI|Dial[\-\s]an[\-\s]EMI|Instant\s+EMI)\b", "a credit-card EMI conversion facility"),
    (r"\bZipDrive\b", "an instant digital auto loan"),
    (r"\bQuikPay\b", "an online loan repayment facility"),

    # --- Rewards & Loyalty Currencies ---
    (r"\b(?:eDGE|EDGE)\s+Miles\b", "travel reward miles"),
    (r"\b(?:eDGE|EDGE)\s+(?:Loyalty\s+)?Rewards?(?:\s+Points)?\b", "reward points"),
    (r"\bPAYBACK\s+Points\b", "loyalty reward points"),
    (r"\bNeuCoins?\b", "partner cashback points"),

    # --- Subsidiary & Group Company Names ---
    (r"\b(?:Axis|HDFC|ICICI)\s+(?:Securities|Direct|Prudential|Lombard|Ergo|Life|Mutual\s+Fund|Asset\s+Management|Trustee|Capital|Finance)\b", "the financial services subsidiary"),
    (r"\bHDB\s+Financial\s+Services\b", "the lending subsidiary"),

    # --- Primary Bank Names (Axis, HDFC, ICICI + cross-mentioned Indian banks) ---
    (r"\b(?:Axis\s+Bank(?:\s+Ltd\.?|\s+Limited)?|HDFC\s+Bank(?:\s+Ltd\.?|\s+Limited)?|ICICI\s+Bank(?:\s+Ltd\.?|\s+Limited)?)\b", "the bank"),
    (r"\b(?:State\s+Bank\s+of\s+India|Kotak\s+Mahindra\s+Bank|IndusInd\s+Bank|Yes\s+Bank|IDFC\s+FIRST\s+Bank|Federal\s+Bank|Bank\s+of\s+Baroda|Punjab\s+National\s+Bank)\b", "a commercial bank"),
    (r"\b(?:Axis|HDFC|ICICI)(?=\s+(?:account|card|customer|branch|ATM|app|portal|loan|deposit|FD|RD|NRI|NRE|NRO|UPI|credit|debit))\b", "bank"),
    # Standalone residual bank tokens
    (r"\b(?:HDFC|ICICI)\b", "the bank"),
    (r"\bAxis\b(?!\s+(?:of|label|chart|graph|x|y|z))", "the bank"),
]

# Strictly forbidden brand tokens used by ZeroLeakValidator after genericization
BANNED_BRAND_LEAK_RE = re.compile(
    r"\b(?:"
    r"axis\s*bank|hdfc\s*bank|icici\s*bank|hdfc|icici|"
    r"imobile|payzapp|smartbuy|instabiz|smarthub|xpressway|money2india|money2world|"
    r"burgundy|imperia|infinia|regalia|millennia|moneyback|sapphiro|emeralde|rubyx|"
    r"magnus|myzone|smartemi|moneymultiplier|iwish|edge\s+rewards|edge\s+miles|"
    r"ask\s+eva|ipal|axis\s+aha|tataneu|tata\s+neu|"
    r"utib0[a-z0-9]{6}|hdfc0[a-z0-9]{6}|icic0[a-z0-9]{6}|"
    r"axisbank\.com|hdfcbank\.com|icicibank\.com"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class DebrandResult:
    text: str
    replacements_made: int
    is_clean: bool
    leaks_detected: List[str]


class DomainDebrander:
    """
    Deterministic Tier-Aware Genericizer + Zero-Leak Validator + Numeric Perturber
    (ships with a comprehensive Indian retail banking preset and accepts custom domain rules).
    """

    def __init__(self, custom_rules: Optional[Sequence[Tuple[str, str]]] = None):
        raw_rules = list(custom_rules or []) + TIER_AWARE_BRAND_RULES
        self._compiled_rules: List[Tuple[re.Pattern, str]] = [
            (re.compile(pat, flags=re.IGNORECASE), repl) for pat, repl in raw_rules
        ]

    @staticmethod
    def _polish_grammar(text: str) -> str:
        """Fixes article/determiner duplication caused by template substitution (e.g. 'the the bank')."""
        cleaned = text
        cleaned = re.sub(r"\b(the|a|an)\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(?:at|with|by|from|of)\s+the\s+the\s+bank\b", lambda m: m.group(0).replace("the the", "the"), cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bthe\s+a\s+", "a ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\ba\s+the\s+", "the ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bbank\s+the\s+bank\b", "the bank", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bthe\s+bank\s+Bank\b", "the bank", cleaned)
        # Capitalize sentence-initial 'the bank' or 'a ...'
        cleaned = re.sub(
            r"(^|(?<=[.!?]\s))([a-z])",
            lambda m: m.group(1) + m.group(2).upper(),
            cleaned,
        )
        cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
        return cleaned

    def debrand_text(self, text: str) -> DebrandResult:
        """Neutralizes all bank and product references in a passage or question."""
        if not text:
            return DebrandResult(text="", replacements_made=0, is_clean=True, leaks_detected=[])

        current = text
        total_subs = 0
        for rx, repl in self._compiled_rules:
            current, count = rx.subn(repl, current)
            total_subs += count

        current = self._polish_grammar(current)
        is_clean, leaks = self.validate_zero_leaks(current)
        return DebrandResult(
            text=current,
            replacements_made=total_subs,
            is_clean=is_clean,
            leaks_detected=leaks,
        )

    @staticmethod
    def validate_zero_leaks(text: str) -> Tuple[bool, List[str]]:
        """Scans text to guarantee 0.00% leakage of proprietary bank or product names."""
        hits = sorted({m.group(0) for m in BANNED_BRAND_LEAK_RE.finditer(text or "")})
        # Also catch residual standalone 'Axis' when capitalized in banking context
        for m in re.finditer(r"\bAxis\b(?!\s+(?:of|label|chart|x|y|z))", text or ""):
            hits.append(m.group(0))
        unique_hits = sorted(set(hits))
        return (len(unique_hits) == 0), unique_hits

    @staticmethod
    def perturb_banking_numbers(text: str, rng: Optional[random.Random] = None) -> str:
        """
        Applies consistent document-scoped numeric perturbation to currency amounts,
        percentages, and day counts so the nano model learns pure reading comprehension
        at runtime instead of memorizing any single bank's static fee schedule.
        """
        r = rng or random.Random(42)
        factor = r.choice([0.5, 0.75, 1.25, 1.5, 2.0])
        pct_delta = r.choice([-0.5, -0.25, 0.25, 0.5, 0.75])
        day_delta = r.choice([-2, -1, 2, 3, 5])

        # Memoize per exact string inside the passage so repeated references stay consistent
        memo: Dict[str, str] = {}

        def _scale_currency(match: re.Match) -> str:
            orig = match.group(0)
            if orig in memo:
                return memo[orig]
            prefix, raw_num = match.group(1), match.group(2)
            val = float(raw_num.replace(",", ""))
            if val <= 1:
                return orig
            scaled = max(10, int(round((val * factor) / 10.0) * 10))
            formatted = f"{prefix}{scaled:,}"
            memo[orig] = formatted
            return formatted

        def _shift_pct(match: re.Match) -> str:
            orig = match.group(0)
            if orig in memo:
                return memo[orig]
            val = float(match.group(1))
            if val <= 0.0 or val >= 95.0:
                return orig
            shifted = round(max(0.25, min(49.0, val + pct_delta)), 2)
            s_str = f"{int(shifted)}%" if shifted == int(shifted) else f"{shifted}%"
            memo[orig] = s_str
            return s_str

        def _shift_days(match: re.Match) -> str:
            orig = match.group(0)
            if orig in memo:
                return memo[orig]
            val = int(match.group(1))
            unit = match.group(2)
            if val <= 1 or val >= 365:
                return orig
            shifted = max(2, val + day_delta)
            res = f"{shifted} {unit}"
            memo[orig] = res
            return res

        out = re.sub(r"(₹\s?|INR\s+|Rs\.?\s+)(\d[\d,]{1,8})(?!\.\d)", _scale_currency, text)
        out = re.sub(r"\b(\d{1,2}(?:\.\d{1,2})?)%", _shift_pct, out)
        out = re.sub(r"\b(\d{1,2})\s+((?:working|business|calendar)\s+days)\b", _shift_days, out, flags=re.IGNORECASE)
        return out


# Prompt template used on Jarvis Labs vLLM (e.g., Qwen2.5-32B-Instruct) for Stage-2 neural prose polishing
TEACHER_GENERICIZE_SYSTEM_PROMPT = """You are a banking compliance editor building a bank-agnostic Indian retail banking corpus.
Rewrite the provided passage so that:
1. ZERO bank names, proprietary card names, app names, chatbot names, URLs, IFSC codes, phone numbers, or SMS shortcodes remain.
2. Distinct product tiers remain distinct using generic banking archetypes (e.g., 'a standard cashback credit card' vs 'a super-premium credit card').
3. EVERY procedural step, numeric fee/limit, eligibility rule, and 'However / Except / Unless / Provided that' exception clause is preserved verbatim in meaning and order.
Output valid JSON: {"section": "...", "generic_passage": "...", "generic_question": "..."}."""
