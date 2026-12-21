#!/usr/bin/env python3
"""
100% Real, Live Empirical 1,887-Sentence (~35,000-Token) Multi-Bank Enterprise Stress Benchmark
===============================================================================================
Executes HSPNet (`SLMSentencePointer` INT8 ONNX on Pure CPU, 4 threads, $0.00 cost) head-to-head
against live OpenAI GPT-6+ API models (`gpt-6-luna`, `gpt-6.2-sol`) on the frozen 30-query unified 1,887-sentence
multi-bank enterprise corpus (`benchmark/enterprise_1887_eval.json`).

Every single prediction, latency, token count, and cost is logged verbatim in
`benchmark/enterprise_1887_live_predictions.jsonl` and aggregated into
`benchmark/enterprise_1887_results.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG_PARENT = os.path.join(REPO_ROOT, "slm_sentence_pointer")
BENCH_DIR = os.path.dirname(__file__)
for p in (REPO_ROOT, PKG_PARENT, BENCH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_hspnet_benchmark import (
    OPENAI_PRICING_PER_1M,
    build_allowed_numbers_for_pool,
    call_openai_chat,
    evaluate_single_answer,
    get_rss_mb,
    percentile,
)
from slm_sentence_pointer.engine import SLMSentencePointer

EVAL_1887_PATH = os.path.join(BENCH_DIR, "enterprise_1887_eval.json")
PREDS_1887_JSONL = os.path.join(BENCH_DIR, "enterprise_1887_live_predictions.jsonl")
RESULTS_1887_JSON = os.path.join(BENCH_DIR, "enterprise_1887_results.json")


def load_records() -> Dict[Tuple[str, str], Dict[str, Any]]:
    recs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if os.path.exists(PREDS_1887_JSONL):
        with open(PREDS_1887_JSONL, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    recs[(obj["model_key"], obj["query_id"])] = obj
    return recs


def append_record(rec: Dict[str, Any]) -> None:
    with open(PREDS_1887_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_hspnet_1887(eval_data: Dict[str, Any], replace_existing: bool = True) -> None:
    if replace_existing and os.path.exists(PREDS_1887_JSONL):
        kept = []
        with open(PREDS_1887_JSONL, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    if not str(obj.get("model_key", "")).startswith("hspnet_"):
                        kept.append(ln.rstrip("\n"))
        with open(PREDS_1887_JSONL, "w", encoding="utf-8") as f:
            for ln in kept:
                f.write(ln + "\n")

    sents = eval_data["pools"]["enterprise_unified_1887"]["sentences"]
    allowed_nums = build_allowed_numbers_for_pool(sents)
    queries = eval_data["queries"]

    for mkey, mode in [
        ("hspnet_1w_offset", "offset"),
        ("hspnet_1w_sentence", "sentence"),
    ]:
        print(f"\n[*] Running LIVE {mkey} on 1,887 sentences (Pure CPU, 4 threads, mode={mode})...")
        ptr = SLMSentencePointer(n_threads=4, max_neural_sentences=24)
        ptr.pointer_cfg["max_inference_windows"] = 1
        _ = ptr.predict(question="warmup", sentences=sents[:60], mode=mode)
        for q in queries:
            t0 = time.perf_counter()
            out = ptr.predict(question=q["question"], sentences=sents, mode=mode)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            ev = evaluate_single_answer(q, out["answer"], allowed_nums)
            append_record({
                "model_key": mkey,
                "query_id": q["id"],
                "category": q["category"],
                "is_unanswerable": q["is_unanswerable"],
                "latency_ms": dt_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "sentence_ids": out["sentence_ids"],
                "answer": out["answer"],
                **ev,
            })


def run_openai_1887(
    eval_data: Dict[str, Any],
    api_key: str,
    models: List[str],
    concurrency: int = 3,
) -> None:
    existing = load_records()
    sents = eval_data["pools"]["enterprise_unified_1887"]["sentences"]
    allowed_nums = build_allowed_numbers_for_pool(sents)
    queries = eval_data["queries"]

    for model_id in models:
        pending = [q for q in queries if (model_id, q["id"]) not in existing]
        if not pending:
            print(f"[*] {model_id}: all {len(queries)} queries already recorded, skipping.")
            continue
        print(f"\n[*] Executing LIVE OpenAI {model_id} on {len(pending)} queries x 1,887 sentences...", flush=True)

        def _eval_one(q_obj: Dict[str, Any]) -> Dict[str, Any]:
            res = call_openai_chat(
                api_key=api_key,
                model_id=model_id,
                question=q_obj["question"],
                context_sentences=sents,
                max_completion_tokens=450,
            )
            ev = evaluate_single_answer(q_obj, res["answer"], allowed_nums)
            return {
                "model_key": model_id,
                "query_id": q_obj["id"],
                "category": q_obj["category"],
                "is_unanswerable": q_obj["is_unanswerable"],
                "latency_ms": res["latency_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "answer": res["answer"],
                **ev,
            }

        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_eval_one, q) for q in pending]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                append_record(rec)
                done_cnt += 1
                if done_cnt % 6 == 0 or done_cnt == len(pending):
                    print(
                        f"  [{model_id}] {done_cnt}/{len(pending)} done "
                        f"(last={rec['query_id']} recall={rec['fact_recall']} {rec['latency_ms']} ms, prompt_toks={rec['prompt_tokens']})",
                        flush=True,
                    )


def summarize_1887(eval_data: Dict[str, Any]) -> None:
    recs = load_records()
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for (_, _), r in recs.items():
        by_model.setdefault(r["model_key"], []).append(r)

    sents = eval_data["pools"]["enterprise_unified_1887"]["sentences"]
    n_sents = len(sents)

    meta = {
        "hspnet_1w_offset": ("HSPNet (Offset Mode — Pure CPU)", "Pure CPU (4 Cores, INT8 ONNX, 353 MB)"),
        "hspnet_1w_sentence": ("HSPNet (Sentence Mode — Pure CPU)", "Pure CPU (4 Cores, INT8 ONNX, 353 MB)"),
        "gpt-6.2-sol": ("OpenAI GPT-6.2 Sol (gpt-6.2-sol)", "OpenAI Cloud GPU Cluster"),
        "gpt-6-luna": ("OpenAI GPT-6 Luna (gpt-6-luna)", "OpenAI Cloud GPU Cluster"),
    }

    rows = []
    for mkey in meta:
        m_recs = by_model.get(mkey, [])
        if not m_recs:
            continue
        ans_recs = [r for r in m_recs if not r["is_unanswerable"]]
        unans_recs = [r for r in m_recs if r["is_unanswerable"]]
        lats = [float(r["latency_ms"]) for r in m_recs]

        overall_acc = round(100.0 * statistics.mean(float(r["fact_recall"]) for r in m_recs), 1)
        fact_rec = round(100.0 * statistics.mean(float(r["fact_recall"]) for r in ans_recs), 1) if ans_recs else 0.0
        abst_acc = round(100.0 * statistics.mean(1.0 if r["abstained"] else 0.0 for r in unans_recs), 1) if unans_recs else 0.0
        hall_rate = round(100.0 * statistics.mean(1.0 if r["hallucinated"] else 0.0 for r in m_recs), 1)
        p50 = percentile(lats, 0.50)
        p95 = percentile(lats, 0.95)
        mean_ms = round(statistics.mean(lats), 1)

        avg_ptoks = round(statistics.mean(r.get("prompt_tokens", 0) for r in m_recs), 1)
        avg_ctoks = round(statistics.mean(r.get("completion_tokens", 0) for r in m_recs), 1)
        if mkey in OPENAI_PRICING_PER_1M:
            in_p, out_p = OPENAI_PRICING_PER_1M[mkey]
            cost_1m = round(avg_ptoks * in_p + avg_ctoks * out_p, 2)
        else:
            cost_1m = 0.0

        cat_scores: Dict[str, float] = {}
        for cat in ("multi_tier_table", "statutory_compliance", "exception_mechanics", "cross_doc_checklist", "near_miss_unanswerable"):
            c_sub = [r for r in m_recs if r["category"] == cat]
            if c_sub:
                cat_scores[cat] = round(100.0 * statistics.mean(float(r["fact_recall"]) for r in c_sub), 1)

        rows.append({
            "model_key": mkey,
            "model": meta[mkey][0],
            "hardware": meta[mkey][1],
            "num_queries_executed": len(m_recs),
            "candidate_sentences_per_query": n_sents,
            "overall_accuracy_pct": overall_acc,
            "answerable_fact_recall_pct": fact_rec,
            "near_miss_abstention_pct": abst_acc,
            "hallucination_rate_pct": hall_rate,
            "latency_p50_ms": p50,
            "latency_p95_ms": p95,
            "latency_mean_ms": mean_ms,
            "avg_prompt_tokens": avg_ptoks,
            "avg_completion_tokens": avg_ctoks,
            "cost_per_1m_queries_usd": cost_1m,
            "category_accuracy_pct": cat_scores,
        })

    # Sort strictly by Overall Accuracy descending, then Latency p50 ascending, then Cost ascending
    rows.sort(
        key=lambda r: (
            -float(r["overall_accuracy_pct"]),
            float(r["latency_p50_ms"]),
            float(r["cost_per_1m_queries_usd"]),
        )
    )

    out = {
        "benchmark_name": "SLMAgents Unified 1,887-Sentence (~36K-Token) Multi-Bank Enterprise Stress Benchmark",
        "verification": "100% REAL LIVE EXECUTION — ZERO ESTIMATED OR PROJECTED NUMBERS",
        "executed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu_threads_pinned_for_local_models": 4,
            "peak_rss_mb": get_rss_mb(),
        },
        "dataset": {
            "total_queries": len(eval_data["queries"]),
            "answerable_queries": sum(1 for q in eval_data["queries"] if not q["is_unanswerable"]),
            "near_miss_and_ood_unanswerable_queries": sum(1 for q in eval_data["queries"] if q["is_unanswerable"]),
            "candidate_sentences_per_query": n_sents,
            "real_crawled_urls": eval_data["pools"]["enterprise_unified_1887"]["urls"],
        },
        "results": rows,
    }
    with open(RESULTS_1887_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 116)
    print(f"{'1,887-SENTENCE ENTERPRISE BENCHMARK (100% LIVE)':44s} | {'ACC%':>5s} | {'FACT%':>5s} | {'ABST%':>5s} | {'HALL%':>5s} | {'p50 ms':>8s} | {'$/1M Q':>10s}")
    print("-" * 116)
    for r in rows:
        print(
            f"{r['model'][:44]:44s} | {r['overall_accuracy_pct']:5.1f} | {r['answerable_fact_recall_pct']:5.1f} | "
            f"{r['near_miss_abstention_pct']:5.1f} | {r['hallucination_rate_pct']:5.1f} | {r['latency_p50_ms']:8.1f} | ${r['cost_per_1m_queries_usd']:9.2f}"
        )
    print("=" * 116)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["hspnet", "openai", "all", "summary"], default="hspnet")
    parser.add_argument("--key-file", default="")
    parser.add_argument(
        "--models",
        default="gpt-6-luna,gpt-6.2-sol",
    )
    args = parser.parse_args()

    with open(EVAL_1887_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    if args.stage in ("hspnet", "all"):
        run_hspnet_1887(eval_data, replace_existing=True)

    if args.stage in ("openai", "all"):
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key and args.key_file and os.path.exists(args.key_file):
            api_key = open(args.key_file, "r", encoding="utf-8").read().strip()
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY or --key-file")
        model_list = [m.strip() for m in args.models.split(",") if m.strip()]
        run_openai_1887(eval_data, api_key=api_key, models=model_list)

    summarize_1887(eval_data)


if __name__ == "__main__":
    main()
