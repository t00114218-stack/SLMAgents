"""
ONNX & INT8 Dynamic Quantization Exporter for the 3-Level Hierarchical Sentence-Pointer Network (`HSPNet`).

Exports three clean, branch-free dynamic-shape subgraphs ready for Pure-CPU `onnxruntime` inference:
1. `level1_window_encoder[_int8].onnx`  (Query + Window Cross-Encoder, Span Pooler & Recall Gate)
2. `level2_global_graph[_int8].onnx`    (4-Layer Order-Invariant Cross-Doc Sentence Graph & Verdict Head)
3. `level3_pointer_decoder[_int8].onnx` (2-Layer Autoregressive Pointer-Ordering Decoder)
"""

from __future__ import annotations

import copy
import inspect
import os
import shutil
from typing import Dict, Tuple

import torch
import torch.nn as nn

from .model import HSPNet


class _Level1ONNXWrapper(nn.Module):
    def __init__(self, level1: nn.Module):
        super().__init__()
        self.level1 = level1

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sent_window_idx: torch.Tensor,
        sent_token_mask: torch.Tensor,
        discourse_role_ids: torch.Tensor,
        intra_doc_pos_ids: torch.Tensor,
        numeric_match_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        token_states = self.level1.encode_tokens(input_ids, attention_mask)
        cls_per_window = token_states[:, 0, :]

        host_states = token_states.index_select(0, sent_window_idx)
        host_cls = cls_per_window.index_select(0, sent_window_idx)

        raw_tok_scores = self.level1.span_attn_scorer(host_states).squeeze(-1)
        # Mask non-sentence tokens using arithmetic mask for clean ONNX opset compatibility
        inv_mask = (1.0 - sent_token_mask) * (-1e9)
        span_weights = torch.softmax(raw_tok_scores + inv_mask, dim=-1).unsqueeze(-1)
        pooled_sent = torch.sum(host_states * span_weights, dim=1)

        enriched = self.level1.sent_norm(
            pooled_sent
            + self.level1.role_emb(discourse_role_ids)
            + self.level1.intra_pos_emb(intra_doc_pos_ids)
            + self.level1.numeric_emb(numeric_match_ids)
        )
        gate_in = torch.cat([enriched, host_cls], dim=-1)
        gate_logits = self.level1.gate_head(gate_in).squeeze(-1)

        sent_probs = torch.sigmoid(gate_logits).unsqueeze(-1)
        query_vec = torch.sum(host_cls * sent_probs, dim=0, keepdim=True) / (torch.sum(sent_probs) + 1e-6)
        return enriched, query_vec, gate_logits, host_states


class _Level4ONNXWrapper(nn.Module):
    def __init__(self, level4: nn.Module):
        super().__init__()
        self.level4 = level4

    def forward(
        self,
        sent_token_states: torch.Tensor,
        query_vec: torch.Tensor,
        sent_token_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.level4(sent_token_states, query_vec, sent_token_mask)


class _Level2ONNXWrapper(nn.Module):
    def __init__(self, level2: nn.Module):
        super().__init__()
        self.level2 = level2

    def forward(
        self,
        cand_vecs: torch.Tensor,
        query_vec: torch.Tensor,
        same_doc_matrix: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        memory_bank, dec_init, verdict_logits, _ = self.level2(cand_vecs, query_vec, same_doc_matrix)
        return memory_bank, dec_init, verdict_logits


class _Level3ONNXWrapper(nn.Module):
    def __init__(self, level3: nn.Module):
        super().__init__()
        self.level3 = level3

    def forward(self, dec_inputs: torch.Tensor, memory_bank: torch.Tensor) -> torch.Tensor:
        return self.level3.forward_sequence(dec_inputs, memory_bank)


def _safe_torch_onnx_export(module: nn.Module, args: tuple, out_path: str, input_names: list, output_names: list, dynamic_axes: dict):
    export_kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(module, args, out_path, **export_kwargs)


def export_hsp_to_onnx(
    model: HSPNet,
    tokenizer,
    output_dir: str,
    quantize_int8: bool = True,
    keep_fp32: bool = False,
) -> Dict[str, str]:
    """
    Exports `NanoBankPointer` to a self-contained Pure-CPU ONNX bundle (with optional INT8 quantization),
    saving `pointer_config.json` and `tokenizer.json` alongside the ONNX graphs.
    """
    os.makedirs(output_dir, exist_ok=True)
    # Deep-copy onto CPU so live CUDA training model & optimizer states are untouched during per-epoch exports
    model_cpu = copy.deepcopy(model).cpu().eval()

    # Replace any CUDA-only HF Hub `kernels` custom activation modules with standard PyTorch nn.GELU() for CPU ONNX export
    for parent_mod in model_cpu.modules():
        if hasattr(parent_mod, "intermediate_act_fn"):
            setattr(parent_mod, "intermediate_act_fn", nn.GELU())

    # Disable PyTorch C++ MHA fastpath during tracing so standard ONNX attention ops are emitted cleanly
    prev_fastpath = None
    if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "get_fastpath_enabled"):
        prev_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)

    d_model = model_cpu.config.d_model
    exported_paths: Dict[str, str] = {}

    try:
        # 1. Export Level 1 Window Encoder + Pooler + Gate
        l1_fp32 = os.path.join(output_dir, "level1_window_encoder.onnx")
        w_dummy, l_dummy, k_dummy = 2, 64, 6
        dummy_input_ids = torch.randint(1, 1000, (w_dummy, l_dummy), dtype=torch.long)
        dummy_attn_mask = torch.ones((w_dummy, l_dummy), dtype=torch.long)
        dummy_win_idx = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
        dummy_span_mask = torch.zeros((k_dummy, l_dummy), dtype=torch.float32)
        for ki in range(k_dummy):
            dummy_span_mask[ki, 8 + ki * 5 : 13 + ki * 5] = 1.0
        dummy_roles = torch.zeros(k_dummy, dtype=torch.long)
        dummy_pos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
        dummy_num_match = torch.zeros(k_dummy, dtype=torch.long)

        _safe_torch_onnx_export(
            _Level1ONNXWrapper(model_cpu.level1).eval(),
            (dummy_input_ids, dummy_attn_mask, dummy_win_idx, dummy_span_mask, dummy_roles, dummy_pos, dummy_num_match),
            l1_fp32,
            input_names=[
                "input_ids",
                "attention_mask",
                "sent_window_idx",
                "sent_token_mask",
                "discourse_role_ids",
                "intra_doc_pos_ids",
                "numeric_match_ids",
            ],
            output_names=["sentence_vecs", "query_vec", "gate_logits", "host_token_states"],
            dynamic_axes={
                "input_ids": {0: "num_windows", 1: "seq_len"},
                "attention_mask": {0: "num_windows", 1: "seq_len"},
                "sent_window_idx": {0: "num_sentences"},
                "sent_token_mask": {0: "num_sentences", 1: "seq_len"},
                "discourse_role_ids": {0: "num_sentences"},
                "intra_doc_pos_ids": {0: "num_sentences"},
                "numeric_match_ids": {0: "num_sentences"},
                "sentence_vecs": {0: "num_sentences"},
                "gate_logits": {0: "num_sentences"},
                "host_token_states": {0: "num_sentences", 1: "seq_len"},
            },
        )

        # 2. Export Level 2 Global Cross-Doc Sentence Graph + Verdict Head
        l2_fp32 = os.path.join(output_dir, "level2_global_graph.onnx")
        m_dummy = 8
        dummy_cands = torch.randn(1, m_dummy, d_model, dtype=torch.float32)
        dummy_q = torch.randn(1, d_model, dtype=torch.float32)
        dummy_same_doc = torch.eye(m_dummy, dtype=torch.float32).unsqueeze(0)

        _safe_torch_onnx_export(
            _Level2ONNXWrapper(model_cpu.level2).eval(),
            (dummy_cands, dummy_q, dummy_same_doc),
            l2_fp32,
            input_names=["cand_vecs", "query_vec", "same_doc_matrix"],
            output_names=["memory_bank", "decoder_init_state", "verdict_logits"],
            dynamic_axes={
                "cand_vecs": {1: "num_candidates"},
                "same_doc_matrix": {1: "num_candidates", 2: "num_candidates"},
                "memory_bank": {1: "memory_len"},
            },
        )

        # 3. Export Level 3 Autoregressive Pointer Decoder
        l3_fp32 = os.path.join(output_dir, "level3_pointer_decoder.onnx")
        t_dummy = 3
        dummy_dec_in = torch.randn(1, t_dummy, d_model, dtype=torch.float32)
        dummy_mem = torch.randn(1, m_dummy + 1, d_model, dtype=torch.float32)

        _safe_torch_onnx_export(
            _Level3ONNXWrapper(model_cpu.level3).eval(),
            (dummy_dec_in, dummy_mem),
            l3_fp32,
            input_names=["dec_inputs", "memory_bank"],
            output_names=["pointer_logits"],
            dynamic_axes={
                "dec_inputs": {1: "decode_steps"},
                "memory_bank": {1: "memory_len"},
                "pointer_logits": {1: "decode_steps", 2: "memory_len"},
            },
        )

        # 4. Export Level 4 Word-Offset Span Pointer Head
        l4_fp32 = os.path.join(output_dir, "level4_word_offset_span.onnx")
        b_dummy = 4
        dummy_tok_states = torch.randn(b_dummy, l_dummy, d_model, dtype=torch.float32)
        dummy_tok_mask = torch.zeros((b_dummy, l_dummy), dtype=torch.float32)
        dummy_tok_mask[:, 8:20] = 1.0

        _safe_torch_onnx_export(
            _Level4ONNXWrapper(model_cpu.level4).eval(),
            (dummy_tok_states, dummy_q, dummy_tok_mask),
            l4_fp32,
            input_names=["sent_token_states", "query_vec", "sent_token_mask"],
            output_names=["token_start_logits", "token_end_logits", "joiner_logits"],
            dynamic_axes={
                "sent_token_states": {0: "num_picked", 1: "seq_len"},
                "sent_token_mask": {0: "num_picked", 1: "seq_len"},
                "token_start_logits": {0: "num_picked", 1: "seq_len"},
                "token_end_logits": {0: "num_picked", 1: "seq_len"},
                "joiner_logits": {0: "num_picked"},
            },
        )

        fp32_files = {
            "level1": l1_fp32,
            "level2": l2_fp32,
            "level3": l3_fp32,
            "level4": l4_fp32,
        }

        if quantize_int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            for key, fp_path in fp32_files.items():
                int8_path = fp_path.replace(".onnx", "_int8.onnx")
                try:
                    quantize_dynamic(
                        model_input=fp_path,
                        model_output=int8_path,
                        weight_type=QuantType.QUInt8,
                    )
                    exported_paths[key] = int8_path
                    if not keep_fp32 and os.path.exists(fp_path):
                        os.remove(fp_path)
                        ext_data = fp_path + ".data"
                        if os.path.exists(ext_data):
                            os.remove(ext_data)
                except Exception as qe:
                    print(f"[ONNXExporter] Note falling back to FP32 graph for {key}: {qe}")
                    exported_paths[key] = fp_path
        else:
            exported_paths = fp32_files

        # Save config & tokenizer into the bundle directory
        model_cpu.config.save(os.path.join(output_dir, "pointer_config.json"))
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(output_dir)

    finally:
        if prev_fastpath is not None:
            torch.backends.mha.set_fastpath_enabled(prev_fastpath)
        del model_cpu

    return exported_paths
