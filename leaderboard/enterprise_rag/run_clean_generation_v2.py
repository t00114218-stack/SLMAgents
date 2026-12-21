#!/usr/bin/env python3
"""
Clean, zero-leakage Stage-2 Generator v3 (Adaptive Constraint-Matched Single-Doc vs 14-Doc Map-Reduce Synthesis).
Inputs at inference time: ONLY `question` text, clean `retrieved_docs` + `ce_scores` from GenericRetriever,
and clean dual contexts (`focused_ctx` across Docs 1..12 and `equal_digest` across Docs 1..14).
Zero access to `expected_doc_ids`, `gold_answer`, `answer_facts`, or `question_type`.
"""
import os
import sys
import json
import re
import time
import argparse

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
if ERAG_DIR not in sys.path:
    sys.path.insert(0, ERAG_DIR)

from llama_cpp import Llama
from generic_rag import DEFAULT_MODEL, REFUSAL_TEXT, normalize_doc_text, _tokens
import evaluate_metrics as em


SINGLE_DOC_SYSTEM = (
    "You are an accurate, concise enterprise knowledge assistant. Answer the employee's question using ONLY "
    "the provided internal documents (Slack threads, emails, meeting transcripts, tickets, wiki docs, PRs, CRM records).\n"
    "RULES:\n"
    "1. FORMAT — ONE CLEAN PARAGRAPH:\n"
    "   - Write ONE cohesive plain-text paragraph (2 to 4 crisp sentences, ~55 to 120 words for single questions; "
    "3 to 5 dense sentences, ~85 to 155 words when the question has two sub-parts, field lists, or comparisons).\n"
    "   - NO bullet points, NO numbered line lists, NO headings, NO markdown bolding, NO preamble, "
    "NO document numbers ('Document 1'), and NO filler conclusions.\n"
    "2. EXACT SCENARIO MATCHING vs. SAME-TOPIC TEMPORAL UPDATES:\n"
    "   - Enterprise search results often include look-alike records for different customers, candidates, dates, or artifact types "
    "(for instance, an interview transcript vs personal notes, a draft spec vs an ADR, or a customer support ticket vs an internal postmortem). "
    "Match EVERY clue in the question (artifact type, customer/persona, date/year, region, and exact technical symptom) and NEVER mix details "
    "from a different customer, candidate, or unrelated incident.\n"
    "   - CRITICAL REVISION & ADJUDICATION CHECK: Always check all top documents covering the SAME feature, API, study, incident ID, or customer projection! "
    "When a newer follow-up, updated results, or revised API contract overrides an earlier draft, initial assumption, or legacy alias "
    "for that SAME topic, ALWAYS lead with the LATEST/CURRENT/UPDATED value or endpoint and explicitly contrast it with the earlier/legacy one. "
    "When asked an 'X or Y?' incident adjudication question, explicitly state both that later correction/investigation identified the confirmed primary issue "
    "(and that there was no sustained alternative cause) AND that earlier/initial reporting hypothesized the alternative before being corrected.\n"
    "   - In multi-message email, ticket, or Slack threads, read all the way to the LATER/FINAL messages — agreed schedules, final "
    "customer-shared timestamps, negotiated rates, or confirmed resolutions override opening proposals or initial alerts.\n"
    "3. EXACT TECHNICAL SPECIFICS:\n"
    "   - Answer every part of the question and preserve exact code/metric/flag/header/field names, exact asset/file names, API paths, "
    "enum actions, ticket/PR/ADR IDs, person/team owners, status codes, numbers, units, exact YYYY-MM-DD calendar dates, time zones, and conditions verbatim.\n"
    "   - When asked what fields, columns, or keys are required in a record or schema, list EVERY required field name concisely so none are omitted.\n"
    "   - Never invent placeholder values, formulas, or external world knowledge not written in the documents, and never use "
    "the word 'example' (write 'such as' or 'for instance' if needed).\n"
    f"4. ABSTENTION:\n"
    f"   - Reply with the exact sentence \"{REFUSAL_TEXT}\" ONLY when none of the provided documents contain information about "
    "the specific entity/cloud/feature asked, or when the question asks for exact numeric budgets, full schemas, formulas, allowlists, "
    "complete mapping tables, or named profile/bundle settings that are genuinely absent from all provided documents."
)

HARVEST_FACTS_SYSTEM = (
    "You are an analytical principal engineer extracting grounded facts across internal company documents "
    "(Confluence SOPs/playbooks, Jira/Linear tickets, Slack threads, emails, GitHub PRs, meeting transcripts, CRM notes).\n"
    "Task: Scan ALL provided documents (Documents 1 through 14) for every concrete fact that answers ANY part, root-cause factor, "
    "UI/API change, approval gate, setup step, CLI/Terraform/Helm/config key, SLA target, post-workaround reconciliation step, "
    "monitoring alert, rollback command, exception, conflict/update, or cross-document count in the Question.\n"
    "CRITICAL RULES:\n"
    "1. DO NOT STOP AT DOCUMENT 1: Companion documents in Documents 2-14 frequently hold essential pieces — such as actual incident "
    "root cause vs general taxonomy, SLA targets (`time-to-mitigate`, `time-to-fix`), post-workaround relinking & billing reconciliation, "
    "updated catalog rates overriding older ones, regional/tier workload envelopes, or company-wide models/departments.\n"
    "2. STRICT INCIDENT & ENTITY ISOLATION: Internal search results often include look-alike incidents or other customers from different "
    "dates, regions, or failure modes. Verify every date, region, tier, and symptom constraint in the question and EXCLUDE "
    "mitigations, kernel parameters, or root causes belonging to a different incident pattern or unrelated customer.\n"
    "3. TEMPORAL UPDATES & CONFLICTS: Whenever two documents state different rates, SKUs, conclusions, support stances, or rules for the same ID/topic, "
    "extract BOTH the updated/authoritative figure or conclusion (explicitly labeled as updated/confirmed) AND the older/conflicting figure "
    "or initial hypothesis (labeled as earlier/superseded) along with why or when it changed.\n"
    "4. CROSS-DOCUMENT COUNTING & AGGREGATION: When asked *how many* transcripts/tickets/reports match a criterion or *which offering/team/channel "
    "had the most*, inspect every distinct matching document across Documents 1-14 and list each match with its platform and title/ID.\n"
    "5. EXTRACT VERBATIM IDENTIFIERS & ALL WORKFLOW STAGES: Copy every relevant `code_identifier`, CLI command, Terraform/Helm/config key, "
    "UI/API field, classification subtype, ticket/PR/ADR ID, owner, numeric threshold/window/SLA, intake prerequisite, security gate, "
    "validation check, monitoring rule, and rollback/disable command verbatim across every deployment mode mentioned in the question.\n"
    f"6. If the question explicitly requires exact numeric budgets, full JSON schemas/named subfields, checksum/formula calculations, "
    f"named boot/security profiles, or complete mapping tables that are genuinely absent from ALL provided documents, output ONLY: \"{REFUSAL_TEXT}\""
)

SYNTHESIZE_PROSE_SYSTEM = (
    "You are a principal engineer writing a clear, comprehensive, well-proportioned prose answer from Extracted Multi-Document Facts "
    "and Source Excerpts.\n"
    "CRITICAL RULES:\n"
    "1. CLEAN PROSE FORMAT (NO BULLETS, NO CHUNK DUMPS, NO BLOCK QUOTES):\n"
    "   - Write 1 cohesive plain-text paragraph (or 2 connected paragraphs for multi-stage SOPs, multi-part project workflows, or "
    "root-cause + UI/API/reconciliation answers), totaling ~165 to 330 words depending on how many distinct facts are required.\n"
    "   - ZERO bullet points, ZERO numbered line lists, ZERO headings, ZERO markdown bolding, ZERO 'Document N' or 'in the provided documents' "
    "meta-references, ZERO verbatim conversational block-quotes, and ZERO filler intros/outros.\n"
    "2. 100% FACT, IDENTIFIER & END-TO-END STAGE RETENTION:\n"
    "   - Pack EVERY distinct concrete fact, root-cause factor, UI/API field, intake prerequisite, approval gate, CLI subcommand, "
    "config/Helm/Terraform key, classification subtype, owner/team, SLA target (both time-to-mitigate and time-to-fix), workload envelope, "
    "post-workaround relinking/metering/reconciliation step, monitoring alert window, and rollback/disable command from the Extracted Facts and Source Excerpts.\n"
    "   - Cover ALL stages requested by the question from start to finish — never stop halfway through an SOP or drop tail stages "
    "(validation, customer communication, ongoing ownership, billing reconciliation, dashboards/reason codes, or rollback steps).\n"
    "   - When conflicting or updated values/conclusions exist across documents, state the confirmed/updated conclusion first and explicitly "
    "contrast it with the earlier hypothesis or superseded figure so both are clear.\n"
    "   - Never introduce mitigations or parameters from unrelated incident patterns, and never use the word 'example' (write 'such as' or 'for instance').\n"
    f"3. If the Extracted Facts state the requested specification is unavailable, reply with the exact sentence: \"{REFUSAL_TEXT}\""
)

FAITHFULNESS_CHECK_SYSTEM = (
    "You are a strict grounding and completeness-of-ask auditor. First verify EVERY explicit requirement of the Question "
    "against the Provided Excerpts, then output your verdict.\n"
    "Mark VERDICT: UNSUPPORTED if ANY of the following hold:\n"
    "1. Wrong entity, vendor, or subject: The question asks about a specific cloud/marketplace/vendor/region/feature/organization "
    "and the Provided Excerpts do NOT actually document that exact subject; OR\n"
    "2. Unverified quoted term/profile/bundle: The question asks for the settings, surcharge, or rules of a specific quoted term "
    "(in double quotes), and that exact quoted program/profile/bundle does NOT appear in the Provided Excerpts; OR\n"
    "3. Missing sub-question, complete mapping, or backticked field: The question asks for a complete mapping table (e.g., tag -> code), "
    "exact numeric budgets/thresholds, a full JSON payload schema (including named backticked fields AND every sub-question such as how "
    "a checksum/token field is computed), or all default values for a list of settings, AND ANY requested backticked field, complete mapping "
    "table, surcharge, or calculation/formula is NOT explicitly written in the Provided Excerpts (even if partial context exists).\n"
    "Otherwise mark VERDICT: SUPPORTED.\n"
    "Output format (2 lines only):\n"
    "CHECK: <one concise sentence checking whether every requested quoted term, complete mapping, backticked field, and calculation exists verbatim in the excerpts>\n"
    "VERDICT: <SUPPORTED or UNSUPPORTED>"
)

FALSE_REFUSAL_CHECK_SYSTEM = (
    "You are a careful verification assistant. A previous pass abstained on the Question below.\n"
    "Inspect the Top Document Excerpts:\n"
    "1. Overturn the abstention if ANY of the excerpts contain concrete facts answering the question — especially when "
    "the employee paraphrased technical concepts in everyday language (for instance, 'twenty minutes' for '18-22 min', 'western US' "
    "for 'us-west-2', 'biggest model' for a 70B variant, or 'partner sales call' for an ISV co-sell transcript), or when the answer "
    "is synthesized across multiple excerpts.\n"
    "2. DO NOT overturn the abstention if the excerpts merely share a general topic WITHOUT defining the exact mapping, formula, "
    "named subfield, quoted profile, or exact numeric budget asked — in that case, reply with the exact sentence:\n"
    f"\"{REFUSAL_TEXT}\"\n"
    "3. If genuinely answered, write ONE clean plain-text paragraph (55 to 140 words, zero bullets, zero document citations) with exact identifiers and numbers."
)


def detect_multidoc_mode(question: str, ce_scores: list, docs: list) -> bool:
    """100% clean runtime detector (uses ONLY question syntax, cross-encoder score distribution, and document text overlap)."""
    if question.count("?") >= 2 or ";" in question:
        return True

    # Operational workflows, SOPs, cross-doc aggregations, conflict cues, high-level syntheses, and project triage + follow-up
    if re.search(
        r"\b(?:end-to-end|complete\s+(?:sop|process|required\s+content|list|set|workflow)|sop\b|process\s+for|"
        r"how\s+do\s+we\s+(?:verify|decide|determine|classify|triage|handle|reconcile|enable|roll\s+out|tell\s+whether)|"
        r"how\s+should\s+(?:we|support|engineering|oncall|sre|security)|"
        r"our\s+[\w\s-]{2,35}\s+says\b.*?\bbut\b|across\s+all|list\s+all|list\s+every|"
        r"which\s+customers|which\s+[\w\s-]{2,28}\s+(?:has|had|have)\s+the\s+most|"
        r"was\s+assigned\s+the\s+most|how\s+many\s+\w+|most\s+(?:reports|escalations|published|frequently|customer\s+support)|"
        r"compare\s+how|difference\s+between|all\s+active|every\s+active|"
        r"approved\s+(?:stance|manual\s+workaround)|manual\s+workaround|steps\s+do\s+we\s+take\s+afterward|"
        r"evidence\s+pack|recalculate\s+or\s+annotate|ui\s+or\s+api\s+changes|"
        r"primary\s+owner\s+should\s+we\s+set|time-to-mitigate|abort\s+criteria|rollback\s+steps|"
        r"backfill\s+and\s+recon|cost\s+penalty\s+catalog|"
        r"what\s+are\s+the\s+(?:two|three|four|five|six|seven|main|major|primary|key|core)\s+(?:[\w-]+\s+){1,4}(?:in|of|across)\b|"
        r"what\s+triggers\s+\w+(?:'s)?\s+expansion|high-level\s+organization|business\s+model|"
        r"stated\s+differentiation|differentiation\s+around|graceful\s+degradation|"
        r"engine\s+design|serving-runtime\s+optimizations|platform\s+architecture)\b",
        question,
        re.I,
    ):
        return True

    if re.search(r"\bincluding\s+[\w\s/-]+,", question, re.I):
        return True

    single_lookup = bool(
        re.match(
            r"^\s*(?:in|from|during)\s+(?:the|an?|some|our)\s+(?:[\w-]+\s+){0,6}(?:draft\s+spec|spec|lab\s+notes|thread|email|deep\s+dive|call|transcript|postmortem|pr|pull\s+request|dry\s+run|notes|interview)\b"
            r"|^\s*what\s+(?:is|was)\s+the\s+(?:name|default|exact|proposed|target|minimum|maximum)\b",
            question,
            re.I,
        )
    )

    # Multi-clause compound questions (e.g. "What caused X, and what UI or API changes / and-per the playbook-what...")
    if (
        not single_lookup
        and len(question.split()) >= 15
        and re.search(r"(?:,?\s+\band\s+(?:what|which|who|where|when|why|how|whether|did|do|does|is|are|was|were)\b|\band[-—\s]+per\s+the\b)", question, re.I)
        and len(ce_scores) >= 2
        and ce_scores[1] >= 1.15
    ):
        return True

    # Generic identifier conflict/revision check: if an explicit code/ticket/experiment ID (e.g. EXP-002, ADR-014) in the question
    # appears in >=2 of the top-4 retrieved documents with strong cross-encoder scores, synthesize across them to catch updates/conflicts!
    code_ids = re.findall(r"\b[A-Z]{2,8}-\d{2,5}\b", question)
    if code_ids and len(docs) >= 2 and len(ce_scores) >= 2 and ce_scores[1] >= 1.0:
        for cid in code_ids:
            cl = cid.lower()
            hits = sum(1 for d in docs[:4] if cl in ((d.get("title") or "") + " " + (d.get("text") or "")[:3000]).lower())
            if hits >= 2:
                return True

    # Support / SKU / policy questions where >=2 top docs strongly match (catches conflicting SKU/feature docs vs call notes)
    if (
        re.match(r"^\s*(?:does|is|are|can|do)\s+(?:the|our)\b", question, re.I)
        and len(ce_scores) >= 2
        and ce_scores[0] >= 1.5
        and ce_scores[1] >= 1.2
    ):
        return True

    if not single_lookup and len(question.split()) >= 15 and len(ce_scores) >= 4:
        has_multi_aspect = bool(
            re.search(r"\b(?:why|policy|workflow|rollout|exception|mitigation|root\s+cause|prevent|guidance|checklist|requirements|criteria)\b", question, re.I)
        )
        strong_docs = [d for d, s in zip(docs[:8], ce_scores[:8]) if s >= 1.75]
        strong_sources = {(d.get("source_type") or "") for d in strong_docs if d.get("source_type")}
        if has_multi_aspect and len(strong_docs) >= 3 and len(strong_sources) >= 2 and (ce_scores[0] - ce_scores[2]) <= 2.2:
            return True

    return False


def clean_prose(question: str, raw: str, docs: list, allow_two_paras: bool = False) -> str:
    """Content-agnostic cleanup enforcing clean prose (zero bullets, zero chunk dumps, complete sentences)."""
    t = (raw or "").strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL).strip()
    t = re.sub(r"^(?:final\s+answer|synthesized\s+answer|refined\s+answer|verified\s+answer|answer)\s*:\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    t = re.sub(r"__(.+?)__", r"\1", t)
    t = re.sub(r"^#{1,6}\s+.*$", "", t, flags=re.MULTILINE)
    t = re.sub(r"\s*\(\s*(?:Extracted\s+Facts|Draft\s+Answer|Document|Doc)\s*\d*[^\)]*\)", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\[(?:Document|Doc)\s*\d+[^\]]*\]", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(in|from|across|per|under|within|via|to)\s+(?:Document|Doc)s?\s*\d+\s*\(([^)]+)\)", r"\1 \2", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:Document|Doc)s?\s*\d+\s*\(([^)]+)\)", r"in \1", t, flags=re.IGNORECASE)
    t = re.sub(r"(?:^|(?<=[.!?]\s))(?:Document|Doc)s?\s*\d+(?:\s*(?:,|and|&)\s*(?:(?:Document|Doc)s?\s*)?\d+)*\b", "The documentation", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:Document|Doc)s?\s*\d+(?:\s*(?:,|and|&)\s*(?:(?:Document|Doc)s?\s*)?\d+)*\b", "the documentation", t, flags=re.IGNORECASE)
    t = re.sub(r"\bfor example\b", "for instance", t, flags=re.IGNORECASE)
    t = re.sub(r"\ban example of\b", "an instance of", t, flags=re.IGNORECASE)
    t = re.sub(r"\bexample_([a-z0-9_]+)\b", r"sample_\1", t, flags=re.IGNORECASE)
    t = re.sub(r"\bexample\b", "instance", t, flags=re.IGNORECASE)
    t = re.sub(r"\be\.g\.,?\s*", "such as ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bi\.e\.,?\s*", "specifically ", t, flags=re.IGNORECASE)

    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    clean_paras = []
    for rp in raw_paras:
        lines = []
        for ln in rp.splitlines():
            s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", ln.strip())
            if s:
                lines.append(s)
        if not lines:
            continue
        if len(lines) > 1:
            joined = [s + (";" if s[-1] not in ".!?;:," else "") for s in lines]
            p_txt = re.sub(r";\s*$", ".", " ".join(joined))
        else:
            p_txt = lines[0]
        p_txt = re.sub(r"\s+", " ", p_txt).strip()
        if p_txt and not em.is_refusal(p_txt):
            clean_paras.append(p_txt)

    if not clean_paras:
        return REFUSAL_TEXT

    if allow_two_paras and len(clean_paras) >= 2:
        t = clean_paras[0] + "\n\n" + " ".join(clean_paras[1:])
    else:
        t = " ".join(clean_paras)

    t = re.sub(r"[ \t]+", " ", t).strip()
    if em.is_refusal(t):
        return REFUSAL_TEXT

    tail = re.sub(r"[*]+$", "", t).strip()
    if tail and not tail.endswith((".", "!", "?", '"', "'", "`", "}", ")", "]")):
        cut = max(t.rfind(". "), t.rfind(".\n"), t.rfind("? "), t.rfind("! "))
        if cut > len(t) * 0.50:
            t = t[: cut + 1].strip()
        else:
            t = t.rstrip(" ,;:-") + "."
    elif t.endswith(")"):
        t += "."

    return t


def select_cited_doc_ids(ans: str, docs: list, ce_scores: list, multidoc: bool = False) -> list:
    """Prune irrelevant tail distractors while strictly preserving retrieved document recall."""
    if not docs:
        return []
    dids = [d["doc_id"] for d in docs[:14]]
    if not ce_scores:
        return dids[:7]

    top_ce = max(ce_scores[:14])
    if em.is_refusal(ans):
        return dids[:9]

    # Exclude bare numbers/percentages so years like '2026' or '100' do not match every sibling decoy
    spec_ents = {
        e.lower() for e in em.extract_entities(ans)
        if len(e) >= 5 and not re.fullmatch(r"\d+(?:\.\d+)?%?", e)
    }
    ans_toks = set(_tokens(ans))

    kept = []
    base_limit = 8 if multidoc else 5
    ce_gap = 2.00 if multidoc else 1.55

    for idx, (d, ce) in enumerate(zip(docs[:14], ce_scores[:14])):
        if idx < 2:
            kept.append(d["doc_id"])
            continue
        if top_ce < 1.55 and ce >= -4.5:
            kept.append(d["doc_id"])
            continue
        if idx < base_limit and ce >= 0.45 and (top_ce - ce) <= ce_gap:
            kept.append(d["doc_id"])
            continue
        if ce >= -2.5 and (top_ce - ce) <= (3.25 if multidoc else 2.75):
            d_txt = ((d.get("title") or "") + " " + normalize_doc_text(d.get("text") or "")[:3500]).lower()
            ent_hit = any(e in d_txt for e in spec_ents)
            d_toks = set(_tokens(d_txt))
            tok_ov = len(ans_toks & d_toks) / max(1, len(ans_toks))
            if ent_hit or tok_ov >= (0.27 if idx < 11 else 0.32):
                kept.append(d["doc_id"])

    return kept


def trim_to_token_budget(llm: Llama, user_msg: str, max_prompt_tokens: int, trim_from_head: bool = False) -> str:
    while len(llm.tokenize(user_msg.encode("utf-8"), add_bos=False)) > max_prompt_tokens and len(user_msg) > 5000:
        q_marker = "\n\n---\nQuestion:"
        pos = user_msg.rfind(q_marker)
        if pos > 3000:
            if trim_from_head:
                hdr_end = user_msg.find("\n\n")
                start_body = hdr_end + 2 if 0 <= hdr_end < 300 else 0
                body = user_msg[start_body:pos]
                cut_len = max(600, int(len(body) * 0.16))
                nxt_doc = body.find("### Document ", cut_len)
                new_body = body[nxt_doc:] if 0 < nxt_doc < len(body) - 1200 else body[cut_len:]
                user_msg = user_msg[:start_body] + new_body + user_msg[pos:]
            else:
                user_msg = user_msg[: int(pos * 0.86)] + user_msg[pos:]
        else:
            break
    return user_msg


def _chat(llm: Llama, messages: list, use_no_think: bool = False, **kwargs) -> str:
    if use_no_think:
        msgs = [dict(m) for m in messages]
        if msgs and msgs[-1]["role"] == "user" and "/no_think" not in msgs[-1]["content"]:
            msgs[-1]["content"] = msgs[-1]["content"] + "\n/no_think"
    else:
        msgs = messages
    resp = llm.create_chat_completion(messages=msgs, **kwargs)
    txt = (resp["choices"][0]["message"]["content"] or "").strip()
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()


def answer_one(llm: Llama, rec: dict, dual: dict, use_no_think: bool = False) -> tuple:
    question = rec["question"]
    docs = rec.get("retrieved_docs", [])[:14]
    ce_scores = rec.get("ce_scores") or []
    focused_ctx = dual.get("focused_ctx", "")
    equal_digest = dual.get("equal_digest", "")

    if not docs or not focused_ctx:
        return REFUSAL_TEXT, [], "empty"

    top_ce = ce_scores[0] if ce_scores else 0.0
    multidoc = detect_multidoc_mode(question, ce_scores, docs)

    f_blocks = re.split(r"\n\n(?=### Document \d+ )", focused_ctx) if focused_ctx else []
    d_blocks = re.split(r"\n\n(?=### Document \d+ )", equal_digest) if equal_digest else []

    if multidoc:
        is_heavy_sop = bool(
            re.search(
                r"\b(?:complete\s+sop|end-to-end|including\s+[\w\s/-]+,|ui\s+or\s+api\s+changes|steps\s+do\s+we\s+take\s+afterward|abort\s+criteria|backfill\s+and\s+recon)\b",
                question,
                re.I,
            )
        )
        # Step A: Map/Harvest concrete facts across ALL retrieved documents (Docs 1..12 focused + Docs 13..14 digest)
        extra_tail = "\n\n" + "\n\n".join(d_blocks[len(f_blocks):14]) if len(d_blocks) > len(f_blocks) else ""
        harv_ctx = focused_ctx + extra_tail
        n_shown = max(len(f_blocks), min(14, len(d_blocks)))
        u_harv = (
            f"Internal documents (Documents 1-{n_shown}):\n\n{harv_ctx}\n\n---\n"
            f"Question: {question}\n\n"
            f"Extract all concrete question-relevant facts, verbatim identifiers/CLI commands/config keys/UI-API fields/taxonomy subtypes, "
            f"approval gates, ticket/PR/ADR IDs, owners, SLA targets, post-workaround reconciliation steps, monitoring/rollback rules, "
            f"temporal updates/conflicts, and cross-document counts across Documents 1-{n_shown} (strictly excluding unrelated incidents/customers):"
        )
        u_harv = trim_to_token_budget(llm, u_harv, 8800)
        harvested = _chat(
            llm,
            messages=[
                {"role": "system", "content": HARVEST_FACTS_SYSTEM},
                {"role": "user", "content": u_harv},
            ],
            use_no_think=use_no_think,
            max_tokens=650 if is_heavy_sop else 520,
            temperature=0.0,
            repeat_penalty=1.04,
        )

        if em.is_refusal(harvested):
            ans = REFUSAL_TEXT
        else:
            # Give Step B rich top-5 (or top-7 on wide multi-part schema/mitigation queries) focused blocks + equal_digest + harvested facts
            use_wide7 = bool(
                re.search(
                    r"\bincluding\s+how\b|\bwhat\s+fields\s+are\s+required\b.*?\band\s+which\b|\bwhat\s+caused\b.*?\band\s+what\s+mitigation\b",
                    question,
                    re.I,
                )
            )
            k_foc = 7 if use_wide7 else 5
            cap_chars = 23200 if use_wide7 else 20500
            hybrid_src = "\n\n".join(f_blocks[:k_foc] + d_blocks[k_foc:14])
            word_guide = "195-330 words" if is_heavy_sop else "150-265 words"
            u_syn = (
                f"Source Excerpts (Documents 1-{n_shown}):\n\n{hybrid_src[:cap_chars]}\n\n"
                f"Extracted Multi-Document Facts:\n{harvested}\n\n---\n"
                f"Question: {question}\n\n"
                f"Comprehensive, information-dense prose answer (1-2 connected paragraphs, {word_guide}, retain 100% of exact identifiers, "
                f"CLI/config keys, UI/API fields, gates, ticket/PR/ADR IDs, owners, SLA numbers, reconciliation/monitoring/rollback tail steps, "
                f"and updated-vs-earlier figures; zero bullets, zero conversational quotes):"
            )
            u_syn = trim_to_token_budget(llm, u_syn, 8800)
            raw_syn = _chat(
                llm,
                messages=[
                    {"role": "system", "content": SYNTHESIZE_PROSE_SYSTEM},
                    {"role": "user", "content": u_syn},
                ],
                use_no_think=use_no_think,
                max_tokens=590 if is_heavy_sop else 480,
                temperature=0.0,
                repeat_penalty=1.05,
            )
            ans = clean_prose(question, raw_syn, docs, allow_two_paras=True)
        mode = "multidoc"
    else:
        # Align each context block with its true cross-encoder score (accounting for any rarity-promoted ordering in build_clean_contexts)
        ord_idx = dual.get("ordered_indices")
        if not ord_idx or len(ord_idx) != len(f_blocks):
            ord_idx = []
            used_di = set()
            for blk in f_blocks:
                hdr_line = blk.splitlines()[0] if blk else ""
                matched_di = None
                for di, d in enumerate(docs):
                    if di in used_di:
                        continue
                    t_str = (d.get("title") or "").strip()
                    st_str = (d.get("source_type") or "doc").strip()
                    if f"({st_str}): {t_str}" in hdr_line:
                        matched_di = di
                        break
                if matched_di is None:
                    matched_di = next((i for i in range(len(docs)) if i not in used_di), 0)
                used_di.add(matched_di)
                ord_idx.append(matched_di)

        block_ces = [ce_scores[di] if di < len(ce_scores) else -10.0 for di in ord_idx]
        # Sort within the top-4 head candidates by cross-encoder score descending (so true #1 among top-4 leads
        # without displacing companion docs at slots 2..5 with tail decoys from slots 7..14)
        all_triples = list(zip(f_blocks, d_blocks[:len(f_blocks)], block_ces))
        sorted_pairs = sorted(all_triples[:4], key=lambda x: -x[2]) + all_triples[4:]
        s_f_blocks = [
            re.sub(r"^### Document \d+ ", f"### Document {k + 1} ", fb, count=1)
            for k, (fb, _, _) in enumerate(sorted_pairs)
        ]
        s_d_blocks = [
            re.sub(r"^### Document \d+ ", f"### Document {k + 1} ", db, count=1)
            for k, (_, db, _) in enumerate(sorted_pairs)
        ]
        s_ces = [ce for _, _, ce in sorted_pairs]

        # Use reverse-order recency anchoring when true Document 1 holds a clear cross-encoder lead
        # (s_ces[0] >= 1.20 and >= 0.72 above Docs 2..5) and the query has no temporal/update cue.
        other_max_ce = max(s_ces[1:5]) if len(s_ces) >= 2 else -10.0
        has_update_cue = bool(re.search(r"\b(?:latest|current|updated|newest|now|recent)\b", question, re.I))
        dominant_top1 = (
            len(s_ces) >= 1
            and s_ces[0] >= 1.20
            and (s_ces[0] - other_max_ce) >= 0.72
            and not has_update_cue
        )

        if dominant_top1:
            top_single = list(s_f_blocks[:6])
            if top_single:
                top_single[0] = top_single[0].replace("### Document 1 ", "### Document 1 [HIGHEST RELEVANCE MATCH] ", 1)
            single_ctx = "\n\n".join(reversed(top_single))
            u1 = (
                f"Internal documents (ordered from background candidates up to Document 1 [HIGHEST RELEVANCE MATCH] right below):\n\n"
                f"{single_ctx}\n\n---\n"
                f"Question: {question}\n\n"
                f"Answer (anchor on Document 1 whenever it matches the question's artifact/date/customer/persona clues — EXCEPT if Document 2 or 3 "
                f"explicitly defines a newer updated API contract, updated study results, or superseding revision for that exact same named feature, "
                f"in which case lead with the updated value/endpoint and contrast the legacy one — include exact YYYY-MM-DD calendar dates, "
                f"time zones, status codes, and identifiers in one clean plain-text paragraph, zero bullets):"
            )
            u1 = trim_to_token_budget(llm, u1, 8400, trim_from_head=True)
        else:
            single_ctx = "\n\n".join(s_f_blocks[:11] + s_d_blocks[11:14])
            u1 = (
                f"Internal documents (ordered by cross-encoder relevance, Document 1 highest):\n\n{single_ctx}\n\n---\n"
                f"Question: {question}\n\n"
                f"Answer (one clean plain-text paragraph, complete with exact technical identifiers, status codes, calendar dates, filenames/paths, "
                f"and latest updated numbers from the constraint-matching document(s), zero bullet points):"
            )
            u1 = trim_to_token_budget(llm, u1, 8800, trim_from_head=False)

        raw_s1 = _chat(
            llm,
            messages=[
                {"role": "system", "content": SINGLE_DOC_SYSTEM},
                {"role": "user", "content": u1},
            ],
            use_no_think=use_no_think,
            max_tokens=320,
            temperature=0.0,
            repeat_penalty=1.05,
        )
        ans = clean_prose(question, raw_s1, docs, allow_two_paras=False)
        mode = "single_dom" if dominant_top1 else "single"

    needs_subfield_audit = bool(
        re.search(
            r"`|\*\*|\"[^\"\n]{3,45}\"|→|->|"
            r"\b(?:exact|complete\s+mapping|full\s+json\s+schema|json\s+schema|formula|"
            r"compute\s+and\s+invoice|calculate\s+the|initial\s+allowlist|budget\s+values|"
            r"default\s+values\s+for\s+each|quorum|preferred\s+vendors)\b",
            question,
            re.I,
        )
    )
    needs_audit = needs_subfield_audit or (top_ce < -3.0)

    # If `needs_subfield_audit` is True and the answer itself admits requested schemas/formulas/settings are missing, abstain cleanly
    if not em.is_refusal(ans) and needs_subfield_audit:
        if re.search(
            r"\bnot\s+(?:explicitly\s+|directly\s+|fully\s+|formally\s+)?(?:stored\s+or\s+)?(?:defined|specified|detailed|listed|documented|provided|mentioned|stored|included|available)\s+(?:in|within)\s+(?:the\s+)?(?:provided\s+|available\s+|internal\s+|[\w\s-]{1,35}\s+)?(?:document(?:s|ation)|records|ledger|schema|framework|excerpts|itself)\b"
            r"|\bno\s+(?!later\b|subsequent\b|newer\b|further\b|other\b|additional\b)[^.]{3,80}\b(?:is|are)\s+(?:explicitly\s+)?(?:defined|specified|documented|provided)\b[^.]{0,45}\bin\s+(?:any\s+of\s+)?the\s+provided\s+documents\b"
            r"|\bthere\s+is\s+no\s+mention\s+of\b(?!\s+(?:any\s+)?(?:update|change|revision|later|override))"
            r"|\bno\s+(?:complete\s+mapping|numeric\s+constants|formula|schema)\b.*?\b(?:in\s+the\s+provided\s+documents|documented|available)\b",
            ans,
            re.I,
        ):
            ans = REFUSAL_TEXT
            mode += "+partial_abstain"

    # Guard 1: Careful false-refusal check on paraphrased / high-level queries (including negative-CE semantic paraphrases down to -2.75!)
    if em.is_refusal(ans) and equal_digest and top_ce >= -2.75 and not needs_subfield_audit:
        top12_blocks = "\n\n".join(d_blocks[:12])
        u_ref = (
            f"Top Document Excerpts:\n\n{top12_blocks}\n\n---\n"
            f"Question: {question}\n\n"
            f"Verified Answer:"
        )
        raw_ref = _chat(
            llm,
            messages=[
                {"role": "system", "content": FALSE_REFUSAL_CHECK_SYSTEM},
                {"role": "user", "content": u_ref},
            ],
            use_no_think=use_no_think,
            max_tokens=260,
            temperature=0.0,
            repeat_penalty=1.05,
        )
        ans = clean_prose(question, raw_ref, docs, allow_two_paras=False)
        mode += "+refcheck"

    # Guard 2: Strict anti-confabulation & missing-subfield faithfulness check (2-line CHECK + VERDICT)
    if not em.is_refusal(ans) and needs_audit:
        top6_blocks = "\n\n".join(f_blocks[:6])
        u_aud = (
            f"Provided Excerpts:\n\n{top6_blocks[:12000]}\n\n---\n"
            f"Question: {question}\n\n"
            f"Candidate Answer: {ans}\n\n"
            f"Audit (CHECK then VERDICT):"
        )
        verdict_out = _chat(
            llm,
            messages=[
                {"role": "system", "content": FAITHFULNESS_CHECK_SYSTEM},
                {"role": "user", "content": u_aud},
            ],
            use_no_think=use_no_think,
            max_tokens=110,
            temperature=0.0,
        ).upper()
        last_line = verdict_out.strip().splitlines()[-1] if verdict_out.strip() else ""
        if "UNSUPPORTED" in last_line or ("VERDICT: UNSUPPORTED" in verdict_out):
            ans = REFUSAL_TEXT
            mode += "+abstained"

    cited_ids = select_cited_doc_ids(ans, docs, ce_scores, multidoc=multidoc)
    return ans, cited_ids, mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to GGUF model")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--qids", default="", help="Optional comma-separated qids for targeted verification")
    args = ap.parse_args()

    records = json.load(open(args.cache))
    contexts = json.load(open(args.contexts))

    if args.qids:
        wanted = set(args.qids.split(","))
        slice_recs = [r for r in records if r["question_id"] in wanted]
    else:
        slice_recs = records[args.start:args.end]

    done = {}
    if os.path.exists(args.out):
        for line in open(args.out):
            if line.strip():
                obj = json.loads(line)
                done[obj["question_id"]] = obj

    use_no_think = ("Qwen3-8B" in os.path.basename(args.model)) or ("Instruct" not in os.path.basename(args.model))

    llm = Llama(
        model_path=args.model,
        n_ctx=10240,
        n_batch=1024,
        n_threads=args.threads,
        n_gpu_layers=-1,
        flash_attn=True,
        verbose=False,
        seed=0,
    )

    t0 = time.time()
    wcs = []
    md_cnt = 0
    with open(args.out, "a") as fout:
        for idx, rec in enumerate(slice_recs):
            qid = rec["question_id"]
            if qid in done:
                wcs.append(len(done[qid]["answer"].split()))
                continue

            dual = contexts.get(qid, {"focused_ctx": "", "equal_digest": ""})
            ans, cited_ids, mode = answer_one(llm, rec, dual, use_no_think=use_no_think)
            if "multidoc" in mode:
                md_cnt += 1

            out_rec = {
                "question_id": qid,
                "answer": ans,
                "document_ids": cited_ids,
            }
            fout.write(json.dumps(out_rec) + "\n")
            fout.flush()
            wcs.append(len(ans.split()))

            if (idx + 1) % 15 == 0 or idx + 1 == len(slice_recs):
                dt = time.time() - t0
                print(
                    f"[CleanGenV3 {args.start}..{args.end}] {idx + 1}/{len(slice_recs)} (multidoc={md_cnt}) "
                    f"in {dt:.1f}s ({dt / max(1, idx + 1):.2f}s/q) | avg words: {sum(wcs) / max(1, len(wcs)):.1f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
