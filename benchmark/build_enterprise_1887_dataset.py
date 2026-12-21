#!/usr/bin/env python3
"""
Builds the frozen 1,887-Sentence (~35,000-Token) Unified Multi-Bank Enterprise Stress Benchmark
(`benchmark/enterprise_1887_eval.json`) by merging all 3 real-crawled retail banking pools from
`benchmark/real_banking_500sent_eval.json` (unseen Kotak Mahindra Bank Home Loan + Savings Account,
unseen IDFC FIRST Bank Fixed Deposit, and multi-product Fixed Deposit + Gold Loan + Safe Deposit Locker)
into a single 1,887-sentence retrieval pool per query, paired with 30 human-verified ground-truth
enterprise queries across 5 categories:
  1. Multi-Slab & Multi-Tier Exact Table Extraction (`e_01..e_06`)
  2. Statutory Tax Sections, Forms & Effective-Date Rules (`e_07..e_12`)
  3. Nuanced Operational Rules, Exceptions & Edge-Case Mechanics (`e_13..e_18`)
  4. Cross-Document Multi-Product Synthesis & Complete Checklists (`e_19..e_24`)
  5. Adversarial In-Domain Near-Miss & Out-of-Scope Unanswerable Traps (`e_25..e_30`)
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

SRC_PATH = os.path.join(os.path.dirname(__file__), "real_banking_500sent_eval.json")
OUT_PATH = os.path.join(os.path.dirname(__file__), "enterprise_1887_eval.json")


def build_unified_pool(src_pools: Dict[str, Any]) -> Dict[str, Any]:
    combined_sents: List[Dict[str, Any]] = []
    all_urls: List[str] = []
    next_id = 0
    p_offset = 0

    for pool_key in ("kotak_unseen_526", "idfc_unseen_680", "retail_multi_681"):
        pool_obj = src_pools[pool_key]
        all_urls.extend(pool_obj.get("urls", []))
        id_map: Dict[int, int] = {}
        max_p = 0
        staged: List[Dict[str, Any]] = []
        for s in pool_obj["sentences"]:
            old_id = int(s["id"])
            new_id = next_id
            id_map[old_id] = new_id
            next_id += 1
            p_idx = int(s.get("passage_idx", 0))
            if p_idx > max_p:
                max_p = p_idx
            d = dict(s)
            d["id"] = new_id
            d["passage_idx"] = p_offset + p_idx
            d["source_pool"] = pool_key
            staged.append(d)

        for d in staged:
            if d.get("parent_header_id") is not None:
                d["parent_header_id"] = id_map.get(int(d["parent_header_id"]))
            if d.get("modifies_sentence_id") is not None:
                d["modifies_sentence_id"] = id_map.get(int(d["modifies_sentence_id"]))
            combined_sents.append(d)
        p_offset += max_p + 1

    return {
        "description": (
            "Unified 1,887-Sentence (~35,000-Token) Multi-Bank Enterprise Corpus combining "
            "unseen Kotak Mahindra Bank (Home Loan + Savings), unseen IDFC FIRST Bank (Fixed Deposit), "
            "and multi-product retail banking (Fixed Deposit + Gold Loan + Safe Deposit Locker)"
        ),
        "urls": all_urls,
        "sentences": combined_sents,
    }


def main() -> None:
    with open(SRC_PATH, "r", encoding="utf-8") as f:
        src = json.load(f)

    unified_pool = build_unified_pool(src["pools"])
    print(f"[*] Unified enterprise pool built: {len(unified_pool['sentences'])} sentences across {len(unified_pool['urls'])} real bank URLs")

    queries: List[Dict[str, Any]] = [
        # --- Category 1: Multi-Slab & Multi-Tier Exact Table Extraction (6 queries) ---
        {
            "id": "e_01",
            "pool": "enterprise_unified_1887",
            "category": "multi_tier_table",
            "question": "In the Safe Deposit Locker Fees & Charges table, what are the annual rentals excluding GST across the branch categories for Extra Small and Extra Large lockers, and what GST percentage is included in the final cost?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["4,000", "4000"],
                ["3,300", "3300"],
                ["1,000", "1000"],
                ["40,000", "40000"],
                ["20,000", "20000"],
                ["8,000", "8000"],
                ["18%"],
            ],
        },
        {
            "id": "e_02",
            "pool": "enterprise_unified_1887",
            "category": "multi_tier_table",
            "question": "In the Safe Deposit Locker Fees & Charges table, what are the rentals excluding GST across branch locations for Small, Medium, and Extra Medium lockers?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["7,500", "7500"],
                ["2,000", "2000"],
                ["12,500", "12500"],
                ["15,000", "15000"],
                ["4,000", "4000"],
            ],
        },
        {
            "id": "e_03",
            "pool": "enterprise_unified_1887",
            "category": "multi_tier_table",
            "question": "Under Gold Loan Charges, what are all three loan-amount slabs and exact rupee fees for Asset Verification & Valuation charges per packet per loan?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["350"],
                ["2 lac", "2 lakh", "2,00,000"],
                ["750"],
                ["10 lac", "10 lakh", "10,00,000"],
                ["1500", "1,500"],
            ],
        },
        {
            "id": "e_04",
            "pool": "enterprise_unified_1887",
            "category": "multi_tier_table",
            "question": "Under Gold Loan Charges, what are the exact rupee charges for Renewal (up to 5 lacs and above 5 lacs), Payment Return, CIBIL report, Auction, and Overdue Notice?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["500"],
                ["750"],
                ["450"],
                ["50"],
                ["1500", "1,500"],
                ["200"],
            ],
        },
        {
            "id": "e_05",
            "pool": "enterprise_unified_1887",
            "category": "multi_tier_table",
            "question": "What premature closure charges apply on a Gold Loan within 30 days, greater than 30 days and within 180 days, and after 180 days, and up to what loan limits are Micro and Small Enterprises exempt from foreclosure charges and processing fees?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["2%"],
                ["1%"],
                ["nil", "zero", "no foreclosure", "0%"],
                ["50 lakh", "50 lac", "50,00,000"],
                ["5 lakh", "5 lac", "5,00,000"],
                ["udyam"],
            ],
        },
        {
            "id": "e_06",
            "pool": "enterprise_unified_1887",
            "category": "multi_tier_table",
            "question": "On what four exact calendar dates each year is Savings Bank interest paid at quarterly intervals, and what are the minimum balance requirements for 811 Digital, 811 Super, and Everyday+?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["30 th june", "30th june", "30 june", "june 30"],
                ["30 th september", "30th september", "30 september", "september 30"],
                ["31 st december", "31st december", "31 december", "december 31"],
                ["31 st march", "31st march", "31 march", "march 31"],
                ["zero"],
                ["25,000", "25000"],
                ["1 lakh", "1,00,000"],
            ],
        },
        # --- Category 2: Statutory Tax Sections, Forms & Effective-Date Rules (6 queries) ---
        {
            "id": "e_07",
            "pool": "enterprise_unified_1887",
            "category": "statutory_compliance",
            "question": "Up to what annual investment amount is a Tax Saver FD eligible for tax exemption, under which Section and Schedule of the Income Tax Act, 2025, and who can claim this tax benefit in the case of joint deposits?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["1,50,000", "150,000", "1.5 lakh", "1.50 lakh"],
                ["section 123", "123"],
                ["schedule xv", "xv"],
                ["2025"],
                ["first holder"],
            ],
        },
        {
            "id": "e_08",
            "pool": "enterprise_unified_1887",
            "category": "statutory_compliance",
            "question": "According to the Fixed Deposit PAN FAQs, which form must you submit if you do not have a PAN when booking an FD, and what are all four implications of opening a Fixed Deposit without a PAN card?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["form 97"],
                ["20%"],
                ["tds credit", "credit from the income tax"],
                ["tds certificate"],
                ["form 121"],
            ],
        },
        {
            "id": "e_09",
            "pool": "enterprise_unified_1887",
            "category": "statutory_compliance",
            "question": "Which form or Certificate of Tax Exemption section under the Income Tax Act, 2025 can eligible depositors submit to prevent TDS on FD interest, and what rule takes effect starting from 1st April 2026 regarding Form 121 for an inoperative PAN?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["form 121"],
                ["section 395", "395"],
                ["1st april 2026", "april 1, 2026", "1 april 2026"],
                ["inoperative"],
                ["invalid", "not be accepted"],
            ],
        },
        {
            "id": "e_10",
            "pool": "enterprise_unified_1887",
            "category": "statutory_compliance",
            "question": "What are the basic total estimated income exemption limits in a tax year for Form 121 for the general category and senior citizens, and what types of income are covered in the declaration made in Form No. 121?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["4 lakh", "4,00,000"],
                ["12 lakh", "12,00,000"],
                ["pension", "pf withdrawal"],
                ["rent"],
                ["mutual fund"],
                ["dividend"],
            ],
        },
        {
            "id": "e_11",
            "pool": "enterprise_unified_1887",
            "category": "statutory_compliance",
            "question": "How can depositors reconcile interest and TDS amounts using Form 131 and Form 168, how frequently are these certificates issued, and how can customers prevent recovery of TDS from other deposits?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["annexure", "interest certificate"],
                ["131"],
                ["168"],
                ["quarterly"],
                ["savings or current", "current account/savings", "link"],
            ],
        },
        {
            "id": "e_12",
            "pool": "enterprise_unified_1887",
            "category": "statutory_compliance",
            "question": "Following RBI guidelines from which date were banks required to update Safe Deposit Locker agreements by which deadline date, and across how many branches nationwide can a Safe Deposit Locker be opened?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["jan 23", "23 jan", "january 23"],
                ["dec 31, 2023", "31 dec 2023", "december 31, 2023"],
                ["4,300", "4300"],
            ],
        },
        # --- Category 3: Nuanced Operational Rules, Exceptions & Edge-Case Mechanics (6 queries) ---
        {
            "id": "e_13",
            "pool": "enterprise_unified_1887",
            "category": "exception_mechanics",
            "question": "Can the Sweep-In facility be availed for multiple Fixed Deposits, which deposit type is excluded, in what order does the system break deposits on a shortfall, and are both principal and interest considered?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["tax saver"],
                ["booked last", "most recently", "last"],
                ["only the deposit principal", "only principal", "principal amount"],
            ],
        },
        {
            "id": "e_14",
            "pool": "enterprise_unified_1887",
            "category": "exception_mechanics",
            "question": "How is interest calculated on Short-term/Monthly/Quarterly payout FDs compared to re-investment FDs, how is monthly payout interest paid, and what interest rate applies if a Fixed Deposit matures and proceeds remain unpaid?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["simple interest"],
                ["compound interest"],
                ["discounted"],
                ["savings account"],
                ["whichever is lower", "lower"],
            ],
        },
        {
            "id": "e_15",
            "pool": "enterprise_unified_1887",
            "category": "exception_mechanics",
            "question": "Once a Fixed Deposit is booked, can you add another joint holder and can you change the FD tenure, and how must Fixed Deposits of ₹3 crore or more be booked?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["add a joint", "yes"],
                ["cannot change", "no, once", "not change"],
                ["branch"],
            ],
        },
        {
            "id": "e_16",
            "pool": "enterprise_unified_1887",
            "category": "exception_mechanics",
            "question": "What are the exact menu navigation steps to update nomination on a savings account using mobile banking compared to the internet banking portal?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["profile"],
                ["banking"],
                ["new service request"],
                ["nomination update"],
            ],
        },
        {
            "id": "e_17",
            "pool": "enterprise_unified_1887",
            "category": "exception_mechanics",
            "question": "If you pay your Gold Loan EMI after the due date, at what rate is late interest calculated, how is it collected, and in the worked example with due date 10th and payment on 25th, how many days of interest are added?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["contracted rate"],
                ["next emi"],
                ["15 days", "15"],
            ],
        },
        {
            "id": "e_18",
            "pool": "enterprise_unified_1887",
            "category": "exception_mechanics",
            "question": "In the Q2 2026-2027 Gold Loan IRR and APR disclosure table under Charges, what are all the exact percentage figures reported for Gold Loan?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["9.10", "9.1"],
                ["24.00", "24"],
                ["11.22"],
                ["9.25"],
                ["11.06"],
            ],
        },
        # --- Category 4: Cross-Document Multi-Product Synthesis & Complete Checklists (6 queries) ---
        {
            "id": "e_19",
            "pool": "enterprise_unified_1887",
            "category": "cross_doc_checklist",
            "question": "Under the Hybrid Interest Rate structure on Home Loans, what are the three initial fixed-rate tenure options in months, and how is the floating interest rate structured thereafter?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["39"],
                ["52"],
                ["65"],
                ["floating"],
                ["repo rate"],
            ],
        },
        {
            "id": "e_20",
            "pool": "enterprise_unified_1887",
            "category": "cross_doc_checklist",
            "question": "What property documents are required for a Home Loan for a new home, a resale home, and construction on a plot?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["allotment letter", "buyer agreement"],
                ["title deeds"],
                ["chain of documents"],
                ["no encumbrances", "encumbrance"],
                ["cost estimate", "local authority"],
            ],
        },
        {
            "id": "e_21",
            "pool": "enterprise_unified_1887",
            "category": "cross_doc_checklist",
            "question": "For a Home Loan, what income proof documents are required for salaried applicants (including months of salary slips and bank statements), and what additional entity documents are required for companies or firms?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["3 months"],
                ["6 months"],
                ["form 16"],
                ["appointment letter"],
                ["memorandum", "articles of association"],
                ["partnership deed"],
            ],
        },
        {
            "id": "e_22",
            "pool": "enterprise_unified_1887",
            "category": "cross_doc_checklist",
            "question": "Which borrower categories are eligible for the above-75% LTV Gold Loan benefit, what is the over-the-counter branch disbursal turnaround time in minutes, and how does the Bullet repayment facility work?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["msme"],
                ["agri"],
                ["45 minutes", "45-minute"],
                ["1 year", "one year"],
            ],
        },
        {
            "id": "e_23",
            "pool": "enterprise_unified_1887",
            "category": "cross_doc_checklist",
            "question": "List all seven document requirements to apply for a Loan against Gold, including the specific occupation documentation required in case of bullet repayment for agriculture customers.",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["photograph", "photo"],
                ["form 60"],
                ["passport"],
                ["driving licen"],
                ["voter"],
                ["aadhaar"],
                ["agri allied"],
            ],
        },
        {
            "id": "e_24",
            "pool": "enterprise_unified_1887",
            "category": "cross_doc_checklist",
            "question": "Across the Fixed Deposit offerings, what is the minimum deposit required for an Online FD compared to an Offline Branch FD, the exact tenure in days and annual interest rate for a Green Deposit, and the deposit limit for senior citizens' zero premature withdrawal penalty?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["1,000", "1000"],
                ["10,000", "10000"],
                ["375"],
                ["7.00%", "7%"],
                ["zero penalty", "no penalty", "nil"],
                ["3 crore", "3 cr"],
            ],
        },
        # --- Category 5: Adversarial In-Domain Near-Miss & Out-of-Scope Unanswerable Traps (6 queries) ---
        {
            "id": "e_25",
            "pool": "enterprise_unified_1887",
            "category": "near_miss_unanswerable",
            "question": "In the Safe Deposit Locker Fees & Charges table, what are the annual rentals excluding GST in Metro Plus and Semi Urban branches for the 'Jumbo Titanium' locker size?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        {
            "id": "e_26",
            "pool": "enterprise_unified_1887",
            "category": "near_miss_unanswerable",
            "question": "For what exact tenure in days and annual interest rate can customers open a 'Blue Carbon Deposit'?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        {
            "id": "e_27",
            "pool": "enterprise_unified_1887",
            "category": "near_miss_unanswerable",
            "question": "Under Compare Savings Accounts, what is the minimum Average Monthly Balance and complimentary international lounge visit quota for the '811 Sapphire Infinite' savings account?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        {
            "id": "e_28",
            "pool": "enterprise_unified_1887",
            "category": "near_miss_unanswerable",
            "question": "Under Gold Loan Charges, what is the exact rupee charge per packet for the 'Hallmarking & Bullion Assay Fee'?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        {
            "id": "e_29",
            "pool": "enterprise_unified_1887",
            "category": "near_miss_unanswerable",
            "question": "What is the maximum foreign remittance exemption threshold for submitting 'Form 294B' under Section 512 of the Foreign Exchange Management Rules?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        {
            "id": "e_30",
            "pool": "enterprise_unified_1887",
            "category": "near_miss_unanswerable",
            "question": "What is the commitment fee percentage and SOFR spread on revolving syndicated foreign currency term loans for maritime shipping corporations?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
    ]

    out = {
        "created_at": "2026-12-18",
        "pools": {"enterprise_unified_1887": unified_pool},
        "queries": queries,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[✅] Saved frozen 30-query, 1,887-sentence enterprise benchmark to {OUT_PATH}")


if __name__ == "__main__":
    main()
