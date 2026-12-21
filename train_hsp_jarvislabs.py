#!/usr/bin/env python3
"""
Jarvis Labs End-to-End Hierarchical Sentence-Pointer Network (`HSPNet`) Pretraining & INT8 ONNX Export
======================================================================================================
Target Hardware: Jarvis Labs NVIDIA RTX PRO 6000 (96GB VRAM) / H100 / A100 (also supports CPU/MPS dry-runs)
Architecture:    3-Level HierarchicalSentencePointer (`HSPNet`, 32K-64K+ tokens, 50-100+ chunks)
Domain Profile:  Retail Banking + Open Conversational QA (replaces Embeddings + Rerankers + Generative RAG)
Stages:
  0. Optional Polite Crawl (Axis, HDFC, ICICI, RBI, NPCI) -> Tier-Aware De-Branding & 0% Brand-Leak Gate
  1. Stage 1 Pretraining: Domain-Adaptive CPT (`--mode cpt`) or 100% From-Scratch (`--mode scratch`) MLM + SOP
  2. Stage 2 Pointer Pretraining: Open Conversational & Extractive QA (`CoQA`, `SQuAD 2.0`, `Doc2Dial`)
  3. Stage 3 Banking Long-Context SFT: 3-to-55 Chunk Multi-Doc Curriculum + Focal Gate + Listwise Margin Loss
  4. Stage 4 Evaluation & Deployment: 5-Metric Structural Benchmark + INT8 ONNX Bundle + `.tar.gz` Archive
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from typing import Dict, List

# Redirect caches to workspace directory BEFORE importing torch/transformers so Jarvis Labs root disk never fills
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(WORKSPACE_DIR, ".cache")
os.environ["HF_HOME"] = os.path.join(CACHE_DIR, "huggingface")
os.environ.pop("TRANSFORMERS_CACHE", None)
os.environ["TORCH_HOME"] = os.path.join(CACHE_DIR, "torch")
os.environ["TMPDIR"] = os.path.join(CACHE_DIR, "tmp")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.makedirs(os.environ["HF_HOME"], exist_ok=True)
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

# Add local slm_sentence_pointer package path
PKG_PARENT = os.path.join(WORKSPACE_DIR, "slm_sentence_pointer")
if PKG_PARENT not in sys.path:
    sys.path.insert(0, PKG_PARENT)

import torch
from transformers import AutoTokenizer

from slm_sentence_pointer.crawler import PoliteDomainCrawler
from slm_sentence_pointer.dataset_builder import (
    PointerExample,
    convert_hf_banking_and_finance_datasets,
    convert_hf_conversational_datasets,
    generate_hsp_dataset,
    load_examples_jsonl,
    permute_example_documents,
    save_examples_jsonl,
    synthesize_crawled_with_gpu_teacher,
)
from slm_sentence_pointer.debrander import DomainDebrander
from slm_sentence_pointer.evaluator import evaluate_pointer_predictions
from slm_sentence_pointer.model import (
    HSPConfig,
    HSPNet,
    pack_query_and_sentences_into_windows,
)
from slm_sentence_pointer.onnx_exporter import export_hsp_to_onnx


def print_disk_usage(stage: str = "") -> None:
    total, used, free = shutil.disk_usage(WORKSPACE_DIR)
    print(
        f"[Disk Usage {stage}] Free: {free / (1024**3):.2f} GB | "
        f"Used: {used / (1024**3):.2f} GB | Total: {total / (1024**3):.2f} GB"
    )


def detect_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[Hardware] CUDA GPU Detected: {gpu_name} ({vram_gb:.2f} GB VRAM)")
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[Hardware] Apple Silicon MPS Detected")
        return torch.device("mps")
    print("[Hardware] Running on CPU")
    return torch.device("cpu")


def resolve_default_backbone() -> str:
    local_mxbai = os.path.join(WORKSPACE_DIR, "models", "mxbai-embed-large-v1")
    has_pt_weights = any(
        os.path.exists(os.path.join(local_mxbai, fn)) for fn in ("model.safetensors", "pytorch_model.bin")
    )
    if has_pt_weights:
        return local_mxbai
    return "mixedbread-ai/mxbai-embed-large-v1"


def resolve_offline_tokenizer_fallback(requested_backbone: str) -> str:
    if os.path.exists(requested_backbone):
        return requested_backbone
    local_bge = os.path.join(WORKSPACE_DIR, "models", "bge-small-en-v1.5")
    if os.path.exists(os.path.join(local_bge, "tokenizer.json")):
        return local_bge
    return requested_backbone


def prepare_crawled_generic_passages(
    do_crawl: bool,
    crawled_jsonl_path: str,
    generic_jsonl_path: str,
    max_pages_per_source: int = 200,
) -> List[Dict[str, str]]:
    debrander = DomainDebrander()
    if do_crawl:
        print("\n[Stage 0] Running Polite Public Domain FAQ Crawl (Axis, HDFC, ICICI, RBI, NPCI)...")
        crawler = PoliteDomainCrawler(
            sources=("axis", "hdfc", "icici", "rbi", "npci"),
            delay_seconds=2.0,
            max_pages_per_source=max_pages_per_source,
        )
        stats = crawler.crawl_to_jsonl(crawled_jsonl_path)
        print(f"[Stage 0] Crawl completed: {stats}")

    clean_passages: List[Dict[str, str]] = []
    if os.path.exists(crawled_jsonl_path):
        dropped_leaks = 0
        os.makedirs(os.path.dirname(os.path.abspath(generic_jsonl_path)), exist_ok=True)
        with open(crawled_jsonl_path, "r", encoding="utf-8") as in_f, open(
            generic_jsonl_path, "w", encoding="utf-8"
        ) as out_f:
            for idx, line in enumerate(in_f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                deb_text = debrander.debrand_text(row.get("text", ""))
                deb_sec = debrander.debrand_text(row.get("section", ""))
                if not (deb_text.is_clean and deb_sec.is_clean):
                    dropped_leaks += 1
                    continue
                item = {
                    "id": row.get("chunk_id", f"crawled_{idx}"),
                    "section": deb_sec.text or "Retail Banking Policy",
                    "text": deb_text.text,
                }
                clean_passages.append(item)
                out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(
            f"[Stage 0] Genericized {len(clean_passages)} chunks with 0.00% brand leak "
            f"(quarantined {dropped_leaks} residual items)."
        )
    return clean_passages


def mask_tokens_for_mlm(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    vocab_size: int,
    mlm_prob: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Creates dynamic 20% token masks for Stage-1 self-supervised MLM + SOP pretraining."""
    corrupted = input_ids.clone()
    labels = input_ids.clone()
    prob_matrix = torch.full(labels.shape, mlm_prob, device=input_ids.device)
    prob_matrix.masked_fill_(attention_mask == 0, 0.0)
    # Never mask position 0 ([CLS])
    prob_matrix[:, 0] = 0.0
    masked_indices = torch.bernoulli(prob_matrix).bool()
    labels[~masked_indices] = -100

    # 80% replace with [MASK], 10% random vocab token, 10% unchanged
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=input_ids.device)).bool() & masked_indices
    corrupted[indices_replaced] = mask_token_id
    indices_random = (
        torch.bernoulli(torch.full(labels.shape, 0.5, device=input_ids.device)).bool()
        & masked_indices
        & ~indices_replaced
    )
    random_words = torch.randint(100, vocab_size, labels.shape, dtype=torch.long, device=input_ids.device)
    corrupted[indices_random] = random_words[indices_random]
    return corrupted, labels


def build_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, total_opt_steps: int, warmup_ratio: float = 0.08):
    total_opt_steps = max(1, total_opt_steps)
    warmup_steps = max(1, int(total_opt_steps * warmup_ratio))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.08, 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_pointer_training_stage(
    stage_name: str,
    model: HSPNet,
    tokenizer,
    examples: List[PointerExample],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 1,
    grad_accum_steps: int = 8,
    use_bf16: bool = False,
    seed: int = 42,
    scheduler=None,
) -> None:
    if not examples or epochs <= 0:
        return
    rng = random.Random(seed)
    model.train()
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    use_amp = use_bf16 and device.type == "cuda"

    for ep in range(epochs):
        shuffled = list(examples)
        rng.shuffle(shuffled)
        optimizer.zero_grad()
        running = {"loss": 0.0, "ptr": 0.0, "gate": 0.0, "verdict": 0.0, "rank": 0.0}
        t0 = time.time()

        for step, ex in enumerate(shuffled, start=1):
            # Permute document/chunk order dynamically every epoch to defeat position bias across 50+ chunks
            perm_ex = permute_example_documents(ex, rng=rng)
            packed = pack_query_and_sentences_into_windows(
                tokenizer=tokenizer,
                question=perm_ex.question,
                sentences=perm_ex.sentences,
                conversation=perm_ex.conversation,
                max_window_tokens=model.config.max_window_tokens,
                max_intra_doc_positions=model.config.max_intra_doc_positions,
                device=device,
            )

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                losses = model.compute_loss(
                    packed=packed,
                    sentences=perm_ex.sentences,
                    gold_sentence_ids=perm_ex.sentence_ids,
                    verdict_str=perm_ex.verdict,
                    negative_sequences=perm_ex.negative_sequences,
                )
                scaled_loss = losses["loss"] / grad_accum_steps

            scaled_loss.backward()
            running["loss"] += float(losses["loss"].item())
            running["ptr"] += float(losses["pointer_loss"].item())
            running["gate"] += float(losses["gate_loss"].item())
            running["verdict"] += float(losses["verdict_loss"].item())
            running["rank"] += float(losses["rank_loss"].item())

            if step % grad_accum_steps == 0 or step == len(shuffled):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad()

            if step % max(1, min(100, len(shuffled) // 5 or 1)) == 0 or step == len(shuffled):
                denom = step
                elapsed = time.time() - t0
                print(
                    f"  [{stage_name} | Ep {ep + 1}/{epochs} | {step}/{len(shuffled)}] "
                    f"loss={running['loss']/denom:.4f} (ptr={running['ptr']/denom:.4f}, "
                    f"gate={running['gate']/denom:.4f}, verd={running['verdict']/denom:.4f}, "
                    f"rank={running['rank']/denom:.4f}) [{elapsed:.1f}s]"
                )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Jarvis Labs Hierarchical Sentence-Pointer (HSPNet) Trainer & ONNX Exporter")
    parser.add_argument("--preset", choices=["standard", "max-accuracy"], default="standard", help="max-accuracy configures mixedbread-ai/mxbai-embed-large-v1 + crawl + HF conv QA + 20K examples")
    parser.add_argument("--mode", choices=["cpt", "scratch"], default="cpt", help="cpt = Domain Continued Pretraining; scratch = 100%% From-Scratch")
    parser.add_argument("--backbone", type=str, default=resolve_default_backbone(), help="Base HF encoder or tokenizer path")
    parser.add_argument("--d-model", type=int, default=384, help="HSPNet hidden dimension")
    parser.add_argument("--n-heads", type=int, default=6, help="Attention heads in global graph and pointer decoder")
    parser.add_argument("--crawl", action="store_true", help="Run polite live crawl of Axis, HDFC, ICICI, RBI, and NPCI public FAQs")
    parser.add_argument("--max-crawl-pages", type=int, default=120, help="Max pages per banking source when --crawl is enabled")
    parser.add_argument("--crawled-jsonl", type=str, default="./data/hsp_banking/raw_crawled.jsonl")
    parser.add_argument("--generic-jsonl", type=str, default="./data/hsp_banking/generic_passages.jsonl")
    parser.add_argument("--dataset-dir", type=str, default="./data/hsp_banking")
    parser.add_argument("--include-hf-conv", action="store_true", help="Include HotpotQA, MS MARCO, CoQA, ChatQA, and SQuAD 2.0 in Stage 2")
    parser.add_argument("--include-hf-banking", action="store_true", help="Include Bitext Retail Banking and Financial-QA-10K in Stage 3")
    parser.add_argument("--use-gpu-teacher", action="store_true", help="Synthesize extra multi-turn banking QA over crawled passages using GPU Teacher LLM")
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="HF Teacher LLM for crawled passage QA synthesis")
    parser.add_argument("--num-examples", "--num-banking-examples", dest="num_examples", type=int, default=6000, help="Number of multi-scale (up to 50+ chunk) domain examples")
    parser.add_argument("--stage1-steps", type=int, default=400, help="Self-supervised MLM + Sentence-Order pretraining steps")
    parser.add_argument("--stage2-epochs", type=int, default=1, help="Stage-2 conversational pointer pretraining epochs")
    parser.add_argument("--stage3-epochs", type=int, default=3, help="Stage-3 multi-doc pointer SFT epochs")
    parser.add_argument("--lr", type=float, default=1.2e-4, help="Peak learning rate for pointer/graph heads (backbone uses 0.3x lr in CPT)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-window-tokens", type=int, default=512)
    parser.add_argument("--max-candidates-m", type=int, default=96)
    parser.add_argument("--output-onnx-dir", type=str, default="./models/slm-hsp-nano-onnx")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Fast end-to-end smoke run verifying training, metrics, and INT8 ONNX export")
    args = parser.parse_args()

    if args.preset == "max-accuracy" and not args.dry_run:
        if args.backbone == resolve_default_backbone():
            args.backbone = "mixedbread-ai/mxbai-embed-large-v1"
        args.d_model = 512
        args.n_heads = 8
        args.crawl = True
        args.include_hf_conv = True
        args.include_hf_banking = True
        args.use_gpu_teacher = True
        args.num_examples = max(args.num_examples, 18000)
        args.stage1_steps = max(args.stage1_steps, 1200)
        args.stage3_epochs = max(args.stage3_epochs, 4)

    print("=" * 72)
    print("JARVIS LABS HIERARCHICAL SENTENCE-POINTER NETWORK (HSPNet) PIPELINE")
    print("=" * 72)
    print_disk_usage("Initial")
    device = detect_device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    if args.dry_run:
        args.num_examples = min(args.num_examples, 48)
        args.stage1_steps = min(args.stage1_steps, 8)
        args.stage3_epochs = 1
        args.grad_accum = 2

    # Stage 0: Crawl / Genericize + GPU Teacher Synthesis + Real HF Banking/Finance + Multi-Scale Curriculum
    extra_passages = prepare_crawled_generic_passages(
        do_crawl=args.crawl,
        crawled_jsonl_path=args.crawled_jsonl,
        generic_jsonl_path=args.generic_jsonl,
        max_pages_per_source=args.max_crawl_pages,
    )

    teacher_examples: List[PointerExample] = []
    if args.use_gpu_teacher and extra_passages and device.type == "cuda" and not args.dry_run:
        print(f"\n[Stage 0B] Running Native GPU Teacher Synthesis ({args.teacher_model}) over crawled genericized chunks...")
        try:
            teacher_examples = synthesize_crawled_with_gpu_teacher(
                generic_passages=extra_passages,
                teacher_model_name=args.teacher_model,
                max_passages_to_annotate=600,
                batch_size=16,
            )
            print(f"[Stage 0B] Teacher synthesized & verified {len(teacher_examples)} multi-chunk banking examples!")
        except Exception as te:
            print(f"[Stage 0B] Note skipping GPU teacher synthesis: {te}")

    hf_banking_examples: List[PointerExample] = []
    if args.include_hf_banking and not args.dry_run:
        print("\n[Stage 0C] Loading Real Retail Banking & Financial QA Datasets (Bitext Banking + Financial-QA-10K)...")
        hf_banking_examples = convert_hf_banking_and_finance_datasets(
            max_bitext_banking=9000,
            max_finqa_10k=5000,
            extra_distractor_passages=extra_passages,
        )

    print(f"\n[Dataset] Generating {args.num_examples} multi-scale (3 to 50+ chunk) domain examples...")
    synth_domain = generate_hsp_dataset(
        num_examples=args.num_examples,
        seed=42,
        extra_passages=extra_passages,
    )
    all_domain = synth_domain + teacher_examples + hf_banking_examples
    random.Random(42).shuffle(all_domain)
    split_idx = max(1, int(0.92 * len(all_domain)))
    train_domain = all_domain[:split_idx]
    val_domain = all_domain[split_idx:]

    os.makedirs(args.dataset_dir, exist_ok=True)
    save_examples_jsonl(train_domain, os.path.join(args.dataset_dir, "hsp_train.jsonl"))
    save_examples_jsonl(val_domain, os.path.join(args.dataset_dir, "hsp_val.jsonl"))
    max_sents = max(len(ex.sentences) for ex in all_domain)
    print(f"[Dataset] Saved {len(train_domain)} train / {len(val_domain)} val examples (up to K={max_sents} sentences/query).")

    # Load Tokenizer & Initialize Hierarchical Model
    tok_source = resolve_offline_tokenizer_fallback(args.backbone) if args.mode == "scratch" else args.backbone
    print(f"\n[Model] Loading Tokenizer from {tok_source} (mode={args.mode})...")
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    config = HSPConfig(
        backbone_name_or_path=args.backbone,
        from_scratch=(args.mode == "scratch"),
        vocab_size=len(tokenizer),
        d_model=args.d_model,
        scratch_encoder_heads=args.n_heads,
        global_sentence_heads=args.n_heads,
        pointer_decoder_heads=args.n_heads,
        max_window_tokens=args.max_window_tokens,
        max_candidates_m=args.max_candidates_m,
    )
    model = HSPNet(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Initialized HSPNet (HierarchicalSentencePointer): {total_params / 1e6:.2f}M parameters on {device}")

    # Differential LR in CPT mode: gentle LR on pretrained token encoder, higher LR on hierarchical graph & pointer heads
    if args.mode == "cpt":
        backbone_params = list(model.level1.backbone.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.lr * 0.30},
                {"params": head_params, "lr": args.lr},
            ],
            weight_decay=0.01,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # Stage 1: Self-Supervised MLM + Pairwise Sentence-Order Prediction (SOP)
    if args.stage1_steps > 0:
        print(f"\n[Stage 1/4] Running {args.stage1_steps} steps of Domain MLM + Sentence-Order Pretraining...")
        model.train()
        mask_tok_id = tokenizer.mask_token_id or tokenizer.unk_token_id or 103
        optimizer.zero_grad()
        s1_loss_acc = 0.0
        for step in range(1, args.stage1_steps + 1):
            ex = train_domain[(step - 1) % len(train_domain)]
            packed = pack_query_and_sentences_into_windows(
                tokenizer=tokenizer,
                question=ex.question,
                sentences=ex.sentences[:32],  # cap Stage-1 MLM window batch per step
                conversation=ex.conversation,
                max_window_tokens=config.max_window_tokens,
                device=device,
            )
            corrupted_ids, mlm_labels = mask_tokens_for_mlm(
                packed.input_ids, packed.attention_mask, mask_tok_id, config.vocab_size
            )
            packed.input_ids = corrupted_ids
            loss = model.compute_stage1_pretrain_loss(packed, mlm_labels) / args.grad_accum
            loss.backward()
            s1_loss_acc += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == args.stage1_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            if step % max(1, args.stage1_steps // 4) == 0 or step == args.stage1_steps:
                print(f"  [Stage 1 MLM+SOP | {step}/{args.stage1_steps}] avg_loss={s1_loss_acc / step:.4f}")

    # Stage 2: Open Multi-Hop, Reranking & Conversational QA Pointer Pretraining
    if args.include_hf_conv and not args.dry_run:
        print("\n[Stage 2/4] Loading Open Multi-Hop, Reranking & Conversational Datasets (HotpotQA, MS MARCO, SQuAD 2.0, CoQA, ChatQA)...")
        conv_examples = convert_hf_conversational_datasets()
        print(f"[Stage 2/4] Pretraining HSPNet Pointer Network on {len(conv_examples)} open multi-doc & conversational examples...")
        s2_opt_steps = max(1, (len(conv_examples) * args.stage2_epochs) // max(1, args.grad_accum))
        s2_sched = build_warmup_cosine_scheduler(optimizer, s2_opt_steps, warmup_ratio=0.08)
        run_pointer_training_stage(
            stage_name="Stage2-MultiHop-ConvQA",
            model=model,
            tokenizer=tokenizer,
            examples=conv_examples,
            optimizer=optimizer,
            device=device,
            epochs=args.stage2_epochs,
            grad_accum_steps=args.grad_accum,
            use_bf16=use_bf16,
            scheduler=s2_sched,
        )
    else:
        print("\n[Stage 2/4] Skipped external HF download (enable with --include-hf-conv on Jarvis Labs).")

    # Rebuild fresh optimizer + Cosine Warmup Scheduler for Stage 3 Banking & Financial SFT
    if args.mode == "cpt":
        backbone_params = list(model.level1.backbone.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.lr * 0.30},
                {"params": head_params, "lr": args.lr},
            ],
            weight_decay=0.01,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    s3_opt_steps = max(1, (len(train_domain) * args.stage3_epochs) // max(1, args.grad_accum))
    s3_sched = build_warmup_cosine_scheduler(optimizer, s3_opt_steps, warmup_ratio=0.08)

    # Stage 3: Multi-Scale Long-Context Domain Pointer SFT + Per-Epoch Best Checkpoint & Immediate ONNX Save
    print(f"\n[Stage 3/4] Training HSPNet on {len(train_domain)} Multi-Doc Long-Context Banking & Financial Examples...")
    best_score = -1.0
    ckpt_pt_path = os.path.join(args.dataset_dir, "best_hsp_checkpoint.pt")
    eval_slice = val_domain[: min(400, len(val_domain))]

    for ep_idx in range(args.stage3_epochs):
        run_pointer_training_stage(
            stage_name=f"Stage3-HSPNet-Ep{ep_idx + 1}/{args.stage3_epochs}",
            model=model,
            tokenizer=tokenizer,
            examples=train_domain,
            optimizer=optimizer,
            device=device,
            epochs=1,
            grad_accum_steps=args.grad_accum,
            use_bf16=use_bf16,
            seed=42 + ep_idx,
            scheduler=s3_sched,
        )
        model.eval()
        ep_preds = []
        for ex in eval_slice:
            pk = pack_query_and_sentences_into_windows(
                tokenizer=tokenizer,
                question=ex.question,
                sentences=ex.sentences,
                conversation=ex.conversation,
                max_window_tokens=config.max_window_tokens,
                device=device,
            )
            ep_preds.append(model.predict(pk, ex.sentences))
        ep_metrics = evaluate_pointer_predictions(eval_slice, ep_preds)
        composite = 0.6 * ep_metrics["EM_Order"] + 0.4 * ep_metrics["Set_F1"]
        print(
            f"  --> [Epoch {ep_idx + 1} Val] EM_Order={ep_metrics['EM_Order']:.2f}% | "
            f"Set_F1={ep_metrics['Set_F1']:.2f}% | Tau={ep_metrics['Order_Kendall_Tau']:.2f}% | "
            f"Exc_Recall={ep_metrics['Exception_Safety_Recall']:.2f}% | Abstain_F1={ep_metrics['Abstention_F1']:.2f}%"
        )
        if composite >= best_score:
            best_score = composite
            torch.save(model.state_dict(), ckpt_pt_path)
            print(f"  --> [Checkpoint] Saved new best PyTorch weights -> {ckpt_pt_path} (score={composite:.2f})")
            if not args.dry_run:
                export_hsp_to_onnx(model=model, tokenizer=tokenizer, output_dir=args.output_onnx_dir, quantize_int8=True)
                with open(os.path.join(args.output_onnx_dir, "eval_metrics.json"), "w", encoding="utf-8") as mf:
                    json.dump(ep_metrics, mf, indent=2)
                print(f"  --> [Checkpoint] Updated live INT8 ONNX bundle in {args.output_onnx_dir}!")

    if os.path.exists(ckpt_pt_path):
        model.load_state_dict(torch.load(ckpt_pt_path, map_location=device))

    # Stage 4: 5-Metric Structural Evaluation & INT8 ONNX Export
    print(f"\n[Stage 4/4] Evaluating HSPNet on {len(val_domain)} Held-Out Multi-Doc Validation Examples...")
    model.eval()
    preds = []
    for ex in val_domain:
        packed = pack_query_and_sentences_into_windows(
            tokenizer=tokenizer,
            question=ex.question,
            sentences=ex.sentences,
            conversation=ex.conversation,
            max_window_tokens=config.max_window_tokens,
            device=device,
        )
        preds.append(model.predict(packed, ex.sentences))

    metrics = evaluate_pointer_predictions(val_domain, preds)
    print("\n" + "=" * 60)
    print("5-METRIC STRUCTURAL EVALUATION REPORT")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:26s}: {v:.2f}%")
    print("=" * 60)

    print(f"\n[ONNX Export] Exporting INT8 Quantized ONNX Bundle -> {args.output_onnx_dir}...")
    exported = export_hsp_to_onnx(
        model=model,
        tokenizer=tokenizer,
        output_dir=args.output_onnx_dir,
        quantize_int8=True,
    )
    with open(os.path.join(args.output_onnx_dir, "eval_metrics.json"), "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)

    total_mb = sum(
        os.path.getsize(os.path.join(args.output_onnx_dir, fn))
        for fn in os.listdir(args.output_onnx_dir)
        if os.path.isfile(os.path.join(args.output_onnx_dir, fn))
    ) / (1024**2)
    print(f"[ONNX Export] Exported files ({total_mb:.2f} MB total): {exported}")

    if not args.dry_run:
        archive_name = "slm_hsp_nano_onnx.tar.gz"
        subprocess.run(["tar", "-czvf", archive_name, args.output_onnx_dir], check=False)
        print(f"[Archive] Packaged {archive_name} ready for download from Jarvis Labs!")

    print_disk_usage("Final")
    print("\nDONE! HSPNet (SLMSentencePointer) ONNX bundle is ready for Pure-CPU SLMAgents runtime.")


if __name__ == "__main__":
    main()
