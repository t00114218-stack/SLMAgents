#!/usr/bin/env python3
"""
Builds a frozen, 100% real-webpage 500+ sentence multi-document banking benchmark
(`benchmark/real_banking_500sent_eval.json`) by crawling live retail banking pages
(including completely unseen institutions Kotak Mahindra Bank and IDFC FIRST Bank)
and pairing them with 30 human-verified ground-truth queries (24 factual/checklist/exception/procedure
queries + 6 out-of-scope UNANSWERABLE traps).
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any, Dict, List

BASE_URL = "http://127.0.0.1:7860"


def crawl_single_url(url: str) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        f"{BASE_URL}/api/sentence-pointer/crawl",
        data=json.dumps({"urls": [url], "debrand": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["sentences"]


def merge_url_crawls(urls: List[str]) -> List[Dict[str, Any]]:
    combined: List[Dict[str, Any]] = []
    next_id = 0
    p_offset = 0
    for u in urls:
        time.sleep(0.8)
        sents = crawl_single_url(u)
        id_map: Dict[int, int] = {}
        max_p = 0
        staged = []
        for s in sents:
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
            staged.append(d)
        for d in staged:
            if d.get("parent_header_id") is not None:
                d["parent_header_id"] = id_map.get(int(d["parent_header_id"]))
            if d.get("modifies_sentence_id") is not None:
                d["modifies_sentence_id"] = id_map.get(int(d["modifies_sentence_id"]))
            combined.append(d)
        p_offset += max_p + 1
    return combined


def main() -> None:
    print("[*] Crawling real banking pools (526 to 681 sentences per pool)...")
    pools = {
        "kotak_unseen_526": {
            "description": "Unseen Bank Pool (Kotak Mahindra Bank Home Loan + Savings Account — zero training overlap)",
            "urls": [
                "https://www.kotak.com/en/personal-banking/loans/home-loan.html",
                "https://www.kotak.com/en/personal-banking/accounts/savings-account.html",
            ],
            "sentences": merge_url_crawls([
                "https://www.kotak.com/en/personal-banking/loans/home-loan.html",
                "https://www.kotak.com/en/personal-banking/accounts/savings-account.html",
            ]),
        },
        "idfc_unseen_680": {
            "description": "Unseen Bank Pool (IDFC FIRST Bank Fixed Deposit — zero training overlap)",
            "urls": [
                "https://www.idfcfirstbank.com/personal-banking/deposits/fixed-deposit",
            ],
            "sentences": merge_url_crawls([
                "https://www.idfcfirstbank.com/personal-banking/deposits/fixed-deposit",
            ]),
        },
        "retail_multi_681": {
            "description": "Multi-Product Retail Banking Pool (Fixed Deposit + Gold Loan + Safe Deposit Locker)",
            "urls": [
                "https://www.hdfcbank.com/personal/save/deposits/fixed-deposit",
                "https://www.hdfcbank.com/personal/borrow/loan-against-assets/gold-loan",
                "https://www.hdfcbank.com/personal/save/safe-deposit-locker",
            ],
            "sentences": merge_url_crawls([
                "https://www.hdfcbank.com/personal/save/deposits/fixed-deposit",
                "https://www.hdfcbank.com/personal/borrow/loan-against-assets/gold-loan",
                "https://www.hdfcbank.com/personal/save/safe-deposit-locker",
            ]),
        },
    }

    for k, v in pools.items():
        print(f"  [+] {k}: {len(v['sentences'])} sentences")

    queries: List[Dict[str, Any]] = [
        # --- Pool 1: Unseen Kotak Mahindra Bank (526 sentences) ---
        {
            "id": "k_01",
            "pool": "kotak_unseen_526",
            "category": "numeric_threshold",
            "question": "Up to what percentage of property value, maximum loan amount, and maximum repayment tenure can borrowers avail on a home loan?",
            "is_unanswerable": False,
            "required_fact_groups": [["90%"], ["40 crore", "40 cr"], ["25 years", "25-year"]],
        },
        {
            "id": "k_02",
            "pool": "kotak_unseen_526",
            "category": "checklist",
            "question": "How many assessment years of income tax returns and balance sheet statements, and how many months of current and savings account statements are required for a home loan?",
            "is_unanswerable": False,
            "required_fact_groups": [
                ["2 assessment years", "2 years", "two assessment years", "two years"],
                ["balance sheet"],
                ["12 months", "twelve months"],
            ],
        },
        {
            "id": "k_03",
            "pool": "kotak_unseen_526",
            "category": "checklist",
            "question": "What identity and officially valid documents are required for a home loan if you have or do not have a PAN card?",
            "is_unanswerable": False,
            "required_fact_groups": [["pan"], ["form 60"], ["passport"], ["driving licen", "voter id", "aadhaar"]],
        },
        {
            "id": "k_04",
            "pool": "kotak_unseen_526",
            "category": "numeric_threshold",
            "question": "What is the Average Monthly Balance (AMB) requirement or Relationship Value for the Everyday+ savings account, and what is the minimum balance for 811 Digital?",
            "is_unanswerable": False,
            "required_fact_groups": [["25,000", "25000"], ["1 lakh", "1,00,000", "100,000"], ["zero", "no minimum", "0"]],
        },
        {
            "id": "k_05",
            "pool": "kotak_unseen_526",
            "category": "numeric_threshold",
            "question": "What annual interest rate is paid on domestic and NRE/NRO savings account balances effective July 9th, 2025, and at what periodicity is savings bank interest paid?",
            "is_unanswerable": False,
            "required_fact_groups": [["2.50%", "2.5%"], ["quarterly", "quarter"]],
        },
        {
            "id": "k_06",
            "pool": "kotak_unseen_526",
            "category": "numeric_threshold",
            "question": "Up to what maximum amount is each depositor insured in the bank for principal and interest?",
            "is_unanswerable": False,
            "required_fact_groups": [["5 lakh", "5,00,000", "500,000"], ["principal"], ["interest"]],
        },
        {
            "id": "k_07",
            "pool": "kotak_unseen_526",
            "category": "procedure",
            "question": "What are the steps to open a savings account online and what items should you keep handy during Video KYC for signature upload?",
            "is_unanswerable": False,
            "required_fact_groups": [["otp", "aadhaar"], ["video kyc"], ["white paper", "paper"], ["pen"]],
        },
        {
            "id": "k_08",
            "pool": "kotak_unseen_526",
            "category": "procedure",
            "question": "What fees and charges should a borrower compare before applying for a home loan balance transfer from another lender?",
            "is_unanswerable": False,
            "required_fact_groups": [["processing fee"], ["transfer"], ["closure charge", "existing lender"]],
        },
        {
            "id": "k_09",
            "pool": "kotak_unseen_526",
            "category": "unanswerable",
            "question": "What is the margin call liquidation percentage for cryptocurrency perpetual futures trading?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        {
            "id": "k_10",
            "pool": "kotak_unseen_526",
            "category": "unanswerable",
            "question": "What is the marine cargo hull insurance deductible rate for bulk oil tankers?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        # --- Pool 2: Unseen IDFC FIRST Bank Fixed Deposit (680 sentences) ---
        {
            "id": "i_01",
            "pool": "idfc_unseen_680",
            "category": "numeric_threshold",
            "question": "What is the minimum deposit amount required to open an Online Fixed Deposit compared to an Offline or Branch Fixed Deposit?",
            "is_unanswerable": False,
            "required_fact_groups": [["1,000", "1000"], ["10,000", "10000"]],
        },
        {
            "id": "i_02",
            "pool": "idfc_unseen_680",
            "category": "exception",
            "question": "Is there any premature withdrawal penalty on Fixed Deposits for senior citizens above 60 years of age, and for what deposit amount limit does this benefit apply?",
            "is_unanswerable": False,
            "required_fact_groups": [["zero penalty", "no penalty", "nil"], ["3 crore", "3 cr"]],
        },
        {
            "id": "i_03",
            "pool": "idfc_unseen_680",
            "category": "numeric_threshold",
            "question": "For what exact tenure in days and annual interest rate can customers open a Green Deposit?",
            "is_unanswerable": False,
            "required_fact_groups": [["375"], ["7.00%", "7%"]],
        },
        {
            "id": "i_04",
            "pool": "idfc_unseen_680",
            "category": "exception",
            "question": "What is the TDS threshold limit on FD interest for non-senior citizens and senior citizens in a tax year, and is TDS applicable on the entire interest or only the excess?",
            "is_unanswerable": False,
            "required_fact_groups": [["50,000", "50000"], ["1,00,000", "100,000", "1 lakh"], ["entire"]],
        },
        {
            "id": "i_05",
            "pool": "idfc_unseen_680",
            "category": "exception",
            "question": "What is the minimum tenure for NRO or Domestic Fixed Deposits versus NRE Deposits, and is any interest payable if closed before the minimum tenure?",
            "is_unanswerable": False,
            "required_fact_groups": [["7 days"], ["365 days", "366 days"], ["no interest"]],
        },
        {
            "id": "i_06",
            "pool": "idfc_unseen_680",
            "category": "numeric_threshold",
            "question": "What premature closure penalty percentage is applicable on regular Fixed Deposits opened or renewed on or after 2nd May 2019?",
            "is_unanswerable": False,
            "required_fact_groups": [["1%"]],
        },
        {
            "id": "i_07",
            "pool": "idfc_unseen_680",
            "category": "procedure",
            "question": "In what rupee unit is a shortfall swept in from a linked Term Deposit under the Sweep-In facility, and are both principal and interest considered for Sweep-In?",
            "is_unanswerable": False,
            "required_fact_groups": [["re 1", "rs 1", "rs. 1", "₹1", "1 rupee", "units of 1"], ["principal"]],
        },
        {
            "id": "i_08",
            "pool": "idfc_unseen_680",
            "category": "numeric_threshold",
            "question": "What is the basic exemption limit for total estimated income in a tax year for Form 121 for the general category and for senior citizens?",
            "is_unanswerable": False,
            "required_fact_groups": [["4 lakh", "4,00,000"], ["12 lakh", "12,00,000"]],
        },
        {
            "id": "i_09",
            "pool": "idfc_unseen_680",
            "category": "unanswerable",
            "question": "What is the annual maintenance charge and DP transaction fee for sovereign gold bond demat transfers?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        {
            "id": "i_10",
            "pool": "idfc_unseen_680",
            "category": "unanswerable",
            "question": "What is the crop hailstorm insurance subsidy percentage under commercial agricultural warehouse receipts?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        # --- Pool 3: Multi-Product Retail Banking Pool (681 sentences) ---
        {
            "id": "m_01",
            "pool": "retail_multi_681",
            "category": "checklist",
            "question": "At what penal rate does higher tax deduction apply on interest paid or credited, and in what specific PAN scenarios is it applicable?",
            "is_unanswerable": False,
            "required_fact_groups": [["20%"], ["not receive pan", "does not receive pan", "without pan", "absence of pan"], ["inoperative", "not linked with aadhaar"]],
        },
        {
            "id": "m_02",
            "pool": "retail_multi_681",
            "category": "exception",
            "question": "When does TDS tax deduction apply on Fixed Deposit interest for residents and senior citizens, and how are NRO customers taxed?",
            "is_unanswerable": False,
            "required_fact_groups": [["50,000", "50000"], ["1,00,000", "100,000", "1 lakh"], ["nro"], ["without any threshold", "no threshold", "entire interest"]],
        },
        {
            "id": "m_03",
            "pool": "retail_multi_681",
            "category": "exception",
            "question": "Can I withdraw my Fixed Deposit before maturity, and does any penalty apply?",
            "is_unanswerable": False,
            "required_fact_groups": [["before maturity", "withdraw", "yes"], ["penalty"]],
        },
        {
            "id": "m_04",
            "pool": "retail_multi_681",
            "category": "checklist",
            "question": "What documents are required if you wish to apply for a Loan against Gold?",
            "is_unanswerable": False,
            "required_fact_groups": [["pan", "form 60"], ["aadhaar", "passport"]],
        },
        {
            "id": "m_05",
            "pool": "retail_multi_681",
            "category": "checklist",
            "question": "Which types of locker holders can avail the nomination facility on Safe Deposit Lockers?",
            "is_unanswerable": False,
            "required_fact_groups": [["individual"], ["joint"], ["sole proprietor"]],
        },
        {
            "id": "m_06",
            "pool": "retail_multi_681",
            "category": "numeric_threshold",
            "question": "Who is eligible to get a Gold Loan in terms of age range, and what are the minimum and maximum interest rates and tenure range in months?",
            "is_unanswerable": False,
            "required_fact_groups": [["18"], ["75"], ["9.10%", "9.1%"], ["24%"], ["42 months", "6 to 42"]],
        },
        {
            "id": "m_07",
            "pool": "retail_multi_681",
            "category": "exception",
            "question": "What foreclosure charges apply on a Loan against Gold if closed within 6 months compared to after 6 months?",
            "is_unanswerable": False,
            "required_fact_groups": [["1%", "2%"], ["nil", "no foreclosure", "zero", "0%"]],
        },
        {
            "id": "m_08",
            "pool": "retail_multi_681",
            "category": "procedure",
            "question": "How is annual Safe Deposit Locker rent collected and what payment facility is available for paying locker rent?",
            "is_unanswerable": False,
            "required_fact_groups": [["annually", "annual"], ["in advance", "advance"], ["direct debit"]],
        },
        {
            "id": "m_09",
            "pool": "retail_multi_681",
            "category": "unanswerable",
            "question": "What is the brokerage fee for intraday equity options and futures trading on NSE?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
        {
            "id": "m_10",
            "pool": "retail_multi_681",
            "category": "unanswerable",
            "question": "What is the annual aircraft lease financing commitment fee for commercial aviation operators?",
            "is_unanswerable": True,
            "required_fact_groups": [],
        },
    ]

    out = {"created_at": "2026-12-18", "pools": pools, "queries": queries}
    out_path = os.path.join(os.path.dirname(__file__), "real_banking_500sent_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[✅] Saved frozen 30-query real-webpage evaluation dataset to {out_path}")


if __name__ == "__main__":
    main()
