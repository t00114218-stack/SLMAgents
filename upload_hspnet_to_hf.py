#!/usr/bin/env python3
"""
Uploads the trained HSPNet (`SLMSentencePointer`) 4-Level INT8 ONNX Model Bundle + Python runtime
to Hugging Face Hub (`slmagents/slm-hspnet-sentence-pointer-onnx`).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from huggingface_hub import HfApi, get_token


def resolve_hf_token(token_file: str = "") -> str:
    if token_file and os.path.exists(token_file):
        return open(token_file, "r", encoding="utf-8").read().strip()
    token = os.environ.get("HF_TOKEN") or get_token()
    if token:
        return token.strip()
    try:
        proc = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=huggingface.co\n\n",
            text=True,
            capture_output=True,
            timeout=5,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("password="):
                return line.split("=", 1)[1].strip()
    except Exception:
        pass
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-file", default="")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(repo_root, "models", "slm-hsp-nano-onnx")
    pkg_dir = os.path.join(repo_root, "slm_sentence_pointer")

    token = resolve_hf_token(args.token_file)
    if not token:
        print("Error: Hugging Face token not found via HF_TOKEN, huggingface-cli, or git credential helper.")
        sys.exit(1)

    api = HfApi(token=token)
    who = api.whoami()
    allowed_owners = {who["name"], *[o.get("name", "") for o in who.get("orgs", [])]}
    target_ns = os.environ.get("HF_NAMESPACE", "slmagents").strip()
    if target_ns not in allowed_owners:
        print(
            f"Error: Current Hugging Face token belongs to '{who['name']}' (orgs: {sorted(allowed_owners)}), "
            f"not '{target_ns}'. Pass the '{target_ns}' write token via HF_TOKEN=<token>."
        )
        sys.exit(1)
    repo_id = f"{target_ns}/slm-hspnet-sentence-pointer-onnx"

    print("==========================================================================")
    print(f"  Uploading HSPNet INT8 ONNX Model Bundle to Hugging Face: {repo_id}")
    print("==========================================================================")

    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)

    stage_dir = tempfile.mkdtemp(prefix="hf_hspnet_upload_")
    try:
        # Copy INT8 ONNX graphs, tokenizer, config, evaluation metrics, de-branded sample corpus, and Model Card
        allow_files = [
            "README.md",
            "pointer_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "eval_metrics.json",
            "generic_passages.jsonl",
            "level1_window_encoder_int8.onnx",
            "level2_global_graph_int8.onnx",
            "level3_pointer_decoder_int8.onnx",
            "level4_word_offset_span_int8.onnx",
        ]
        for fname in allow_files:
            src = os.path.join(model_dir, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(stage_dir, fname))
                size_mb = round(os.path.getsize(src) / (1024 * 1024), 2)
                print(f"  [+] Staged {fname} ({size_mb} MB)")

        # Include standalone slm_sentence_pointer Python inference package for 1-click usage
        if os.path.isdir(pkg_dir):
            shutil.copytree(
                pkg_dir,
                os.path.join(stage_dir, "slm_sentence_pointer"),
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "dist", "build", "*.egg-info", ".DS_Store"),
            )
            print("  [+] Staged slm_sentence_pointer Python runtime package")

        # Include reproducible live benchmark reports
        for bname in ("hspnet_benchmark_results.json", "enterprise_1887_results.json"):
            bench_json = os.path.join(repo_root, "benchmark", bname)
            if os.path.exists(bench_json):
                shutil.copy2(bench_json, os.path.join(stage_dir, bname))
                print(f"  [+] Staged {bname}")

        commit_info = None
        for attempt in range(3):
            try:
                commit_info = api.upload_folder(
                    folder_path=stage_dir,
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message="Release HSPNet v2.1: 4-Level INT8 ONNX Pure-CPU Sentence & Word-Offset Pointer Network (100% on 629 sents in 326.7ms, 98.6% on 1,887 sents, $0 token cost)",
                )
                break
            except Exception as exc:
                if attempt == 2:
                    raise
                print(f"  [!] Upload attempt {attempt + 1} interrupted ({exc}); retrying commit...")
                time.sleep(3.0)
        print("\n==========================================================================")
        print("  Successfully uploaded HSPNet to Hugging Face Hub!")
        print(f"  Model Repo : https://huggingface.co/{repo_id}")
        print(f"  Commit URL : {getattr(commit_info, 'commit_url', 'https://huggingface.co/' + repo_id)}")
        print("==========================================================================")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
