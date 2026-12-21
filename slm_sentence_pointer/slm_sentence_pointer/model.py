"""
3-Level Hierarchical Sentence-Pointer Network (`HSPNet` / `HierarchicalSentencePointer`).

Designed for large multi-document / multi-chunk RAG payloads (32K-64K+ tokens, 50-100+ chunks,
500-1,000+ candidate sentences) with linear O(N) token memory and Pure-CPU ONNX exportability:

- Level 1 (`LocalWindowSentenceEncoder`):
    Encodes `[CLS] Conversation + Question [SEP] Window Sentences [SEP]` windows in parallel,
    applies Span-Attention Sentence Pooling + Discourse Role & Intra-Doc Position embeddings,
    and computes a Focal Recall Gate score for every sentence `0..K-1`.
    Supports BOTH:
      (a) Domain-Adaptive Continued Pretraining from an Apache-2.0 HF encoder (`bge-small`, `MiniLM`, `ModernBERT`)
      (b) 100% From-Scratch custom Transformer Encoder (`NanoScratchEncoderConfig`).
- Level 2 (`GlobalSentenceGraphModule`):
    4-Layer Cross-Document Bidirectional Sentence Transformer over top-M gated candidate vectors
    using a permutation-equivariant `same_doc_matrix` attention bias (zero "lost-in-the-middle"
    chunk-order bias across 50+ documents) + 6-Class Verdict Head.
- Level 3 (`AutoregressivePointerDecoder`):
    2-Layer Causal + Cross-Attention Pointer Decoder scoring `[STOP, cand_0, ..., cand_{M-1}]`
    with non-repeating selection masks and Listwise Sequence Permutation Margin Loss.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .domain_features import (
    NUM_NUMERIC_STATES,
    compute_sentence_numeric_match_id,
    extract_typed_values,
)
from .dataset_builder import ID_TO_VERDICT, VERDICT_LABELS, VERDICT_TO_ID


DISCOURSE_ROLE_NORMAL = 0
DISCOURSE_ROLE_HEADER = 1
DISCOURSE_ROLE_BULLET = 2
DISCOURSE_ROLE_EXCEPTION = 3
DISCOURSE_ROLE_PRONOUN = 4
NUM_DISCOURSE_ROLES = 5


@dataclass
class HSPConfig:
    backbone_name_or_path: str = "mixedbread-ai/mxbai-embed-large-v1"
    from_scratch: bool = False
    vocab_size: int = 30522
    d_model: int = 384
    scratch_encoder_layers: int = 8
    scratch_encoder_heads: int = 6
    max_window_tokens: int = 512
    max_intra_doc_positions: int = 64
    max_candidates_m: int = 96
    global_sentence_layers: int = 4
    global_sentence_heads: int = 6
    pointer_decoder_layers: int = 2
    pointer_decoder_heads: int = 6
    max_pick_steps: int = 16
    dropout: float = 0.1
    num_verdicts: int = len(VERDICT_LABELS)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "HSPConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


def sentence_discourse_role_id(sent_dict: Dict) -> int:
    if sent_dict.get("is_exception_clause"):
        return DISCOURSE_ROLE_EXCEPTION
    if sent_dict.get("is_list_header"):
        return DISCOURSE_ROLE_HEADER
    if sent_dict.get("is_bullet_item"):
        return DISCOURSE_ROLE_BULLET
    if sent_dict.get("has_dangling_pronoun"):
        return DISCOURSE_ROLE_PRONOUN
    return DISCOURSE_ROLE_NORMAL


@dataclass
class PackedWindowsBatch:
    """Tokenized multi-window representation of a single (conversation, question, K sentences) input."""
    input_ids: torch.Tensor          # [W, L] int64
    attention_mask: torch.Tensor     # [W, L] int64
    sent_window_idx: torch.Tensor    # [K] int64
    sent_token_mask: torch.Tensor    # [K, L] float32
    discourse_role_ids: torch.Tensor # [K] int64
    intra_doc_pos_ids: torch.Tensor  # [K] int64
    numeric_match_ids: torch.Tensor  # [K] int64 (Indian banking slab/threshold state)
    passage_ids: List[int]           # length K


def pack_query_and_sentences_into_windows(
    tokenizer,
    question: str,
    sentences: Sequence[Dict],
    conversation: Optional[Sequence[Dict[str, str]]] = None,
    max_window_tokens: int = 512,
    max_intra_doc_positions: int = 64,
    device: Optional[torch.device] = None,
) -> PackedWindowsBatch:
    """
    Packs arbitrarily large sentence lists (e.g. K = 500+ sentences across 60 chunks / 32K+ tokens)
    into query-conditioned token windows `[CLS] conv + question [SEP] sent_a ... sent_b [SEP]`,
    recording exact token-span masks `[K, L]` for vectorized ONNX-compatible span pooling.
    """
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if cls_id is None:
        cls_id = getattr(tokenizer, "bos_token_id", 101) or 101
    if sep_id is None:
        sep_id = getattr(tokenizer, "eos_token_id", 102) or 102
    if pad_id is None:
        pad_id = 0

    conv_parts: List[str] = []
    for msg in list(conversation or [])[-6:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            conv_parts.append(f"{role}: {content}")
    query_str = (" | ".join(conv_parts) + " | Question: " + question.strip()) if conv_parts else f"Question: {question.strip()}"

    max_query_budget = max(64, min(160, max_window_tokens // 3))
    q_ids = tokenizer.encode(query_str, add_special_tokens=False)[:max_query_budget]
    prefix_ids = [cls_id] + q_ids + [sep_id]
    sent_budget = max(64, max_window_tokens - len(prefix_ids) - 1)

    windows_ids: List[List[int]] = []
    sent_win_idx: List[int] = []
    sent_spans: List[Tuple[int, int]] = []
    role_ids: List[int] = []
    intra_pos_ids: List[int] = []
    num_match_ids: List[int] = []
    passage_ids: List[int] = []

    query_numeric_vals = extract_typed_values(question)
    cur_win = list(prefix_ids)
    cur_p_idx: Optional[int] = None
    local_pos_counter = 0

    for s in sentences:
        p_idx = int(s.get("passage_idx", 0))
        if cur_p_idx is None or p_idx != cur_p_idx:
            local_pos_counter = 0
        else:
            local_pos_counter += 1

        s_toks = tokenizer.encode(str(s.get("text", "")), add_special_tokens=False)
        if not s_toks:
            s_toks = [sep_id]
        if len(s_toks) > sent_budget:
            s_toks = s_toks[:sent_budget]

        # Start a new window if current window overflows OR if a new document starts after window is >65% full
        doc_changed_and_full = (
            cur_p_idx is not None
            and p_idx != cur_p_idx
            and len(cur_win) > (len(prefix_ids) + int(0.65 * sent_budget))
        )
        if (len(cur_win) + len(s_toks) + 1 > max_window_tokens) or doc_changed_and_full:
            cur_win.append(sep_id)
            windows_ids.append(cur_win)
            cur_win = list(prefix_ids)

        start_pos = len(cur_win)
        cur_win.extend(s_toks)
        end_pos = len(cur_win)

        sent_win_idx.append(len(windows_ids))
        sent_spans.append((start_pos, end_pos))
        role_ids.append(sentence_discourse_role_id(s))
        intra_pos_ids.append(min(local_pos_counter, max_intra_doc_positions - 1))
        num_match_ids.append(compute_sentence_numeric_match_id(query_numeric_vals, str(s.get("text", ""))))
        passage_ids.append(p_idx)
        cur_p_idx = p_idx

    if len(cur_win) > len(prefix_ids) or not windows_ids:
        cur_win.append(sep_id)
        windows_ids.append(cur_win)

    num_w = len(windows_ids)
    max_len = min(max_window_tokens, max(len(w) for w in windows_ids))
    num_k = len(sentences)

    input_ids = torch.full((num_w, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((num_w, max_len), dtype=torch.long)
    for w_i, w_toks in enumerate(windows_ids):
        l = min(len(w_toks), max_len)
        input_ids[w_i, :l] = torch.tensor(w_toks[:l], dtype=torch.long)
        attn_mask[w_i, :l] = 1

    sent_token_mask = torch.zeros((max(1, num_k), max_len), dtype=torch.float32)
    for k_i, (st, en) in enumerate(sent_spans):
        st_c = min(st, max_len - 1)
        en_c = max(st_c + 1, min(en, max_len))
        sent_token_mask[k_i, st_c:en_c] = 1.0

    dev = device or torch.device("cpu")
    return PackedWindowsBatch(
        input_ids=input_ids.to(dev),
        attention_mask=attn_mask.to(dev),
        sent_window_idx=torch.tensor(sent_win_idx or [0], dtype=torch.long, device=dev),
        sent_token_mask=sent_token_mask.to(dev),
        discourse_role_ids=torch.tensor(role_ids or [0], dtype=torch.long, device=dev),
        intra_doc_pos_ids=torch.tensor(intra_pos_ids or [0], dtype=torch.long, device=dev),
        numeric_match_ids=torch.tensor(num_match_ids or [0], dtype=torch.long, device=dev),
        passage_ids=passage_ids,
    )


# ==============================================================================
# Custom From-Scratch Nano Transformer Backbone (Used when config.from_scratch=True)
# ==============================================================================

class DynamicONNXMultiheadAttention(nn.Module):
    """
    100% dynamic-shape ONNX-friendly Multi-Head Attention avoiding `nn.MultiheadAttention`'s
    TorchScript constant-folded sequence-length Reshape bug across arbitrary W, L, M, and T.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,                      # [B, L_q, D]
        key: torch.Tensor,                        # [B, L_k, D]
        value: torch.Tensor,                      # [B, L_k, D]
        attn_bias: Optional[torch.Tensor] = None, # broadcastable to [B, H, L_q, L_k]
    ) -> torch.Tensor:
        bsz, l_q, _ = query.shape
        l_k = key.shape[1]

        q = self.q_proj(query).reshape(bsz, l_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(bsz, l_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(bsz, l_k, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L_q, L_k]
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = torch.softmax(scores, dim=-1)
        probs = self.attn_drop(probs)

        ctx = torch.matmul(probs, v)  # [B, H, L_q, head_dim]
        ctx = ctx.transpose(1, 2).reshape(bsz, l_q, self.d_model)
        return self.out_proj(ctx)


class _ScratchEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = DynamicONNXMultiheadAttention(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pad_bias: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, h, h, attn_bias=pad_bias))
        x = x + self.ffn(self.norm2(x))
        return x


class NanoScratchTransformerEncoder(nn.Module):
    """Compact Pre-LN Bidirectional Transformer Encoder for 100% from-scratch pretraining."""

    def __init__(self, config: HSPConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.d_model, padding_idx=0)
        self.pos_embeddings = nn.Embedding(config.max_window_tokens, config.d_model)
        self.emb_norm = nn.LayerNorm(config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList(
            [
                _ScratchEncoderBlock(config.d_model, config.scratch_encoder_heads, config.dropout)
                for _ in range(config.scratch_encoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.word_embeddings(input_ids) + self.pos_embeddings(positions)
        x = self.emb_drop(self.emb_norm(x))
        # Additive key padding bias: 0.0 for valid tokens, -1e9 for pad tokens -> [B, 1, 1, L]
        pad_bias = (1.0 - attention_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * (-1e9)
        for layer in self.layers:
            x = layer(x, pad_bias)
        return self.final_norm(x)


# ==============================================================================
# Level 1: Query-Conditioned Local Window Encoder + Span Pooler + Recall Gate
# ==============================================================================

class LocalWindowSentenceEncoder(nn.Module):
    def __init__(self, config: HSPConfig):
        super().__init__()
        self.config = config
        if config.from_scratch:
            self.backbone = NanoScratchTransformerEncoder(config)
            backbone_dim = config.d_model
            self.is_hf_backbone = False
        else:
            from transformers import AutoConfig, AutoModel

            hf_cfg = AutoConfig.from_pretrained(config.backbone_name_or_path, trust_remote_code=True)
            hf_cfg._attn_implementation = "eager"
            self.backbone = AutoModel.from_pretrained(
                config.backbone_name_or_path,
                config=hf_cfg,
                dtype=torch.float32,
                attn_implementation="eager",
                trust_remote_code=True,
            )
            backbone_dim = int(getattr(hf_cfg, "hidden_size", config.d_model))
            self.is_hf_backbone = True

        self.proj = nn.Linear(backbone_dim, config.d_model) if backbone_dim != config.d_model else nn.Identity()
        self.span_attn_scorer = nn.Linear(config.d_model, 1)
        self.role_emb = nn.Embedding(NUM_DISCOURSE_ROLES, config.d_model)
        self.intra_pos_emb = nn.Embedding(config.max_intra_doc_positions, config.d_model)
        self.numeric_emb = nn.Embedding(NUM_NUMERIC_STATES, config.d_model)
        self.sent_norm = nn.LayerNorm(config.d_model)

        # Level-1 Sentence Recall Gate scoring query-conditioned sentence representations
        self.gate_head = nn.Sequential(
            nn.Linear(config.d_model * 2, config.d_model // 2),
            nn.GELU(),
            nn.Linear(config.d_model // 2, 1),
        )

    def encode_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.is_hf_backbone:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        else:
            hidden = self.backbone(input_ids, attention_mask)
        return self.proj(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,          # [W, L]
        attention_mask: torch.Tensor,     # [W, L]
        sent_window_idx: torch.Tensor,    # [K]
        sent_token_mask: torch.Tensor,    # [K, L]
        discourse_role_ids: torch.Tensor, # [K]
        intra_doc_pos_ids: torch.Tensor,  # [K]
        numeric_match_ids: Optional[torch.Tensor] = None,  # [K]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            sentence_vecs: [K, D]
            query_vec:     [1, D]
            gate_logits:   [K]
        """
        # Chunked micro-batch forward across windows (64 windows/batch on CUDA GPU, 16 on CPU)
        num_w = input_ids.size(0)
        win_batch_size = 64 if input_ids.is_cuda else 16
        if num_w <= win_batch_size:
            token_states = self.encode_tokens(input_ids, attention_mask)  # [W, L, D]
        else:
            chunks = []
            for st in range(0, num_w, win_batch_size):
                chunks.append(self.encode_tokens(input_ids[st : st + win_batch_size], attention_mask[st : st + win_batch_size]))
            token_states = torch.cat(chunks, dim=0)

        cls_per_window = token_states[:, 0, :]  # [W, D]

        # Gather each sentence's host window hidden states -> [K, L, D]
        host_states = token_states.index_select(0, sent_window_idx)  # [K, L, D]
        host_cls = cls_per_window.index_select(0, sent_window_idx)   # [K, D]

        # Attention-weighted pooling strictly over each sentence's token span
        raw_tok_scores = self.span_attn_scorer(host_states).squeeze(-1)  # [K, L]
        masked_scores = raw_tok_scores.masked_fill(sent_token_mask <= 0.0, -1e9)
        span_weights = torch.softmax(masked_scores, dim=-1).unsqueeze(-1)  # [K, L, 1]
        pooled_sent = torch.sum(host_states * span_weights, dim=1)         # [K, D]

        num_ids = numeric_match_ids if numeric_match_ids is not None else torch.zeros_like(discourse_role_ids)
        enriched = self.sent_norm(
            pooled_sent
            + self.role_emb(discourse_role_ids)
            + self.intra_pos_emb(intra_doc_pos_ids)
            + self.numeric_emb(num_ids)
        )  # [K, D]

        gate_in = torch.cat([enriched, host_cls], dim=-1)  # [K, 2D]
        gate_logits = self.gate_head(gate_in).squeeze(-1)  # [K]

        # Relevance-weighted global query summary vector across windows -> [1, D]
        sent_probs = torch.sigmoid(gate_logits).unsqueeze(-1)  # [K, 1]
        query_vec = torch.sum(host_cls * sent_probs, dim=0, keepdim=True) / (torch.sum(sent_probs) + 1e-6)
        return enriched, query_vec, gate_logits

    def forward_with_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sent_window_idx: torch.Tensor,
        sent_token_mask: torch.Tensor,
        discourse_role_ids: torch.Tensor,
        intra_doc_pos_ids: torch.Tensor,
        numeric_match_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        token_states = self.encode_tokens(input_ids, attention_mask)
        cls_per_window = token_states[:, 0, :]
        host_states = token_states.index_select(0, sent_window_idx)
        host_cls = cls_per_window.index_select(0, sent_window_idx)

        raw_tok_scores = self.span_attn_scorer(host_states).squeeze(-1)
        masked_scores = raw_tok_scores.masked_fill(sent_token_mask <= 0.0, -1e9)
        span_weights = torch.softmax(masked_scores, dim=-1).unsqueeze(-1)
        pooled_sent = torch.sum(host_states * span_weights, dim=1)

        num_ids = numeric_match_ids if numeric_match_ids is not None else torch.zeros_like(discourse_role_ids)
        enriched = self.sent_norm(
            pooled_sent
            + self.role_emb(discourse_role_ids)
            + self.intra_pos_emb(intra_doc_pos_ids)
            + self.numeric_emb(num_ids)
        )
        gate_in = torch.cat([enriched, host_cls], dim=-1)
        gate_logits = self.gate_head(gate_in).squeeze(-1)
        sent_probs = torch.sigmoid(gate_logits).unsqueeze(-1)
        query_vec = torch.sum(host_cls * sent_probs, dim=0, keepdim=True) / (torch.sum(sent_probs) + 1e-6)
        return enriched, query_vec, gate_logits, host_states


# ==============================================================================
# Level 2: Global Cross-Doc Sentence-Graph Transformer (Order-Invariant Doc Bias)
# ==============================================================================

class SameDocBiasedSentenceLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = DynamicONNXMultiheadAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        # Learned per-head scalar bias rewarding same-document sentence interactions while
        # remaining 100% invariant to document ordering across 50+ chunks!
        self.same_doc_head_bias = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.25))

    def forward(self, x: torch.Tensor, full_same_doc_mask: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N_nodes, D] where N_nodes = 2 + M ([QUERY_NODE, STOP_NODE, cand_0 .. cand_{M-1}])
        full_same_doc_mask: [B, N_nodes, N_nodes] float32 in {0.0, 1.0}
        """
        h = self.norm1(x)
        attn_bias = full_same_doc_mask.unsqueeze(1) * self.same_doc_head_bias  # [B, H, N, N]
        x = x + self.attn(h, h, h, attn_bias=attn_bias)
        x = x + self.ffn(self.norm2(x))
        return x


class GlobalSentenceGraphModule(nn.Module):
    def __init__(self, config: HSPConfig):
        super().__init__()
        self.query_node_bias = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)
        self.stop_node_emb = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)
        self.layers = nn.ModuleList(
            [
                SameDocBiasedSentenceLayer(config.d_model, config.global_sentence_heads, config.dropout)
                for _ in range(config.global_sentence_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.verdict_head = nn.Sequential(
            nn.Linear(config.d_model * 2, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.num_verdicts),
        )

    def forward(
        self,
        cand_vecs: torch.Tensor,       # [1, M, D]
        query_vec: torch.Tensor,       # [1, D]
        same_doc_matrix: torch.Tensor, # [1, M, M]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            memory_bank:        [1, M + 1, D]  (index 0 = STOP, index 1..M = candidate sentences 0..M-1)
            decoder_init_state: [1, 1, D]
            verdict_logits:     [1, 6]
            global_cand_vecs:   [1, M, D]
        """
        bsz, m_cnt, _ = cand_vecs.shape
        q_node = query_vec.unsqueeze(1) + self.query_node_bias  # [1, 1, D]
        stop_node = self.stop_node_emb.expand(bsz, 1, -1)       # [1, 1, D]
        nodes = torch.cat([q_node, stop_node, cand_vecs], dim=1)  # [1, 2 + M, D]

        full_mask = torch.zeros((bsz, 2 + m_cnt, 2 + m_cnt), dtype=cand_vecs.dtype, device=cand_vecs.device)
        full_mask[:, 2:, 2:] = same_doc_matrix

        for layer in self.layers:
            nodes = layer(nodes, full_mask)
        nodes = self.final_norm(nodes)

        q_out = nodes[:, 0, :]            # [1, D]
        stop_out = nodes[:, 1:2, :]       # [1, 1, D]
        cands_out = nodes[:, 2:, :]       # [1, M, D]
        max_pool_cands = cands_out.max(dim=1).values

        verdict_logits = self.verdict_head(torch.cat([q_out, max_pool_cands], dim=-1))  # [1, 6]
        memory_bank = torch.cat([stop_out, cands_out], dim=1)  # [1, M + 1, D]
        decoder_init_state = q_out.unsqueeze(1)                # [1, 1, D]
        return memory_bank, decoder_init_state, verdict_logits, cands_out


# ==============================================================================
# Level 3: Autoregressive Pointer-Ordering Decoder
# ==============================================================================

class PointerDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = DynamicONNXMultiheadAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = DynamicONNXMultiheadAttention(d_model, n_heads, dropout=dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, dec_seq: torch.Tensor, memory_bank: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(dec_seq)
        dec_seq = dec_seq + self.self_attn(h, h, h, attn_bias=causal_mask)
        dec_seq = dec_seq + self.cross_attn(self.norm2(dec_seq), memory_bank, memory_bank, attn_bias=None)
        dec_seq = dec_seq + self.ffn(self.norm3(dec_seq))
        return dec_seq


class AutoregressivePointerDecoder(nn.Module):
    def __init__(self, config: HSPConfig):
        super().__init__()
        self.max_pick_steps = config.max_pick_steps
        self.step_pos_emb = nn.Embedding(config.max_pick_steps + 4, config.d_model)
        self.blocks = nn.ModuleList(
            [
                PointerDecoderBlock(config.d_model, config.pointer_decoder_heads, config.dropout)
                for _ in range(config.pointer_decoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.query_proj = nn.Linear(config.d_model, config.d_model)
        self.key_proj = nn.Linear(config.d_model, config.d_model)
        self.scale = 1.0 / math.sqrt(config.d_model)

    def forward_sequence(self, dec_inputs: torch.Tensor, memory_bank: torch.Tensor) -> torch.Tensor:
        """
        Runs all decoder steps in parallel (for teacher-forced training OR step-by-step ONNX decoding).
        dec_inputs:  [1, T, D]  (step 0 = decoder_init_state, step t = memory_bank[:, picked_{t-1}])
        memory_bank: [1, M + 1, D] (index 0 = STOP, index 1..M = candidate 0..M-1)
        Returns pointer_logits: [1, T, M + 1] (unmasked)
        """
        t_len = dec_inputs.size(1)
        steps = torch.arange(t_len, device=dec_inputs.device).unsqueeze(0)
        x = dec_inputs + self.step_pos_emb(steps)
        causal_mask = torch.triu(
            torch.full((t_len, t_len), -1e9, device=dec_inputs.device, dtype=dec_inputs.dtype),
            diagonal=1,
        ).unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
        for blk in self.blocks:
            x = blk(x, memory_bank, causal_mask)
        x = self.final_norm(x)
        q = self.query_proj(x)              # [1, T, D]
        k = self.key_proj(memory_bank)      # [1, M + 1, D]
        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [1, T, M + 1]
        return logits


# ==============================================================================
# Level 4: Neural Sub-Sentence Token / Word-Offset Span & Joiner Pointer Head
# ==============================================================================

JOINER_TOKENS: Tuple[str, ...] = (". ", ": ", ", ", "; ", ", and ")
NUM_JOINERS: int = len(JOINER_TOKENS)


class WordOffsetSpanPointer(nn.Module):
    """
    Predicts:
      1. `(token_start_logits, token_end_logits)` over each selected sentence's token span `[M_sel, L, D]`
         conditioned on `query_vec [1, D]`, pinpointing the exact answer word offsets inside each sentence.
      2. `joiner_logits [M_sel, 5]` via cross-span ordered self-attention over the `M_sel` selected spans,
         predicting how adjacent extracted word-offset spans stitch together (`. `, `: `, `, `, `; `, `, and `).
    """

    def __init__(self, config: HSPConfig):
        super().__init__()
        d = config.d_model
        n_heads = config.pointer_decoder_heads
        self.fuse_proj = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.LayerNorm(d),
        )
        self.tok_pos_emb = nn.Embedding(128, d)
        self.blocks = nn.ModuleList(
            [_ScratchEncoderBlock(d, n_heads, dropout=config.dropout) for _ in range(2)]
        )
        self.final_norm = nn.LayerNorm(d)
        self.span_head = nn.Linear(d, 2)

        # Ordered cross-span joiner predictor so span k sees span k-1 and k+1 (and distance to end)
        self.fwd_order_emb = nn.Embedding(32, d)
        self.rev_order_emb = nn.Embedding(32, d)
        self.span_summary_proj = nn.Linear(d * 3, d)
        self.cross_span_block = _ScratchEncoderBlock(d, n_heads, dropout=config.dropout)
        self.joiner_norm = nn.LayerNorm(d)
        self.joiner_head = nn.Linear(d, NUM_JOINERS)

    def forward(
        self,
        sent_token_states: torch.Tensor,  # [M_sel, L, D]
        query_vec: torch.Tensor,          # [1, D]
        sent_token_mask: torch.Tensor,    # [M_sel, L] float32 in {0.0, 1.0}
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_sel, seq_len, _ = sent_token_states.shape
        device = sent_token_states.device
        q_exp = query_vec.unsqueeze(1).expand(m_sel, seq_len, -1)
        tok_pos = torch.clamp(torch.arange(seq_len, device=device), min=0, max=127).unsqueeze(0)
        x = self.fuse_proj(torch.cat([sent_token_states, q_exp, sent_token_states * q_exp], dim=-1)) + self.tok_pos_emb(tok_pos)
        pad_bias = (1.0 - sent_token_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * (-1e9)
        for blk in self.blocks:
            x = blk(x, pad_bias)
        x = self.final_norm(x)
        logits = self.span_head(x)
        inv_mask = (1.0 - sent_token_mask.to(x.dtype)) * (-1e9)
        start_logits = logits[:, :, 0] + inv_mask  # [M_sel, L]
        end_logits = logits[:, :, 1] + inv_mask    # [M_sel, L]

        # Soft-pool start token, end token, and masked mean to represent each extracted span
        st_w = torch.softmax(start_logits, dim=-1).unsqueeze(-1)  # [M_sel, L, 1]
        en_w = torch.softmax(end_logits, dim=-1).unsqueeze(-1)    # [M_sel, L, 1]
        mask_f = sent_token_mask.to(x.dtype).unsqueeze(-1)
        mean_vec = torch.sum(x * mask_f, dim=1) / torch.clamp(torch.sum(mask_f, dim=1), min=1.0)
        st_vec = torch.sum(x * st_w, dim=1)
        en_vec = torch.sum(x * en_w, dim=1)

        idx_seq = torch.arange(m_sel, device=device)
        fwd_pos = torch.clamp(idx_seq, min=0, max=31)
        rev_pos = torch.clamp((m_sel - 1) - idx_seq, min=0, max=31)
        span_nodes = (
            self.span_summary_proj(torch.cat([st_vec, mean_vec, en_vec], dim=-1))
            + self.fwd_order_emb(fwd_pos)
            + self.rev_order_emb(rev_pos)
        ).unsqueeze(0)  # [1, M_sel, D]

        no_pad_bias = torch.zeros((1, 1, 1, m_sel), dtype=x.dtype, device=device)
        span_ctx = self.joiner_norm(self.cross_span_block(span_nodes, no_pad_bias)).squeeze(0)  # [M_sel, D]
        joiner_logits = self.joiner_head(span_ctx)  # [M_sel, 5]
        return start_logits, end_logits, joiner_logits


# ==============================================================================
# Top-Level Unified Model: HSPNet / HierarchicalSentencePointer (+ Stage-1 MLM/SOP Pretraining Heads)
# ==============================================================================

class HSPNet(nn.Module):
    def __init__(self, config: HSPConfig):
        super().__init__()
        self.config = config
        self.level1 = LocalWindowSentenceEncoder(config)
        self.level2 = GlobalSentenceGraphModule(config)
        self.level3 = AutoregressivePointerDecoder(config)
        self.level4 = WordOffsetSpanPointer(config)

        # Stage-1 Self-Supervised Pretraining Heads (MLM + Pairwise Sentence Order Prediction)
        self.mlm_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.vocab_size),
        )
        self.sop_head = nn.Linear(config.d_model * 3, 2)

    def select_top_m_candidates(
        self,
        gate_logits: torch.Tensor,
        sentences: Sequence[Dict],
        gold_ids: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """
        Selects up to M high-recall candidate global sentence IDs when K > M (e.g. K = 600 sentences),
        automatically locking in coupled parent list headers and mandatory 'However/Except' modifiers.
        """
        k_total = len(sentences)
        m_cap = self.config.max_candidates_m
        if k_total <= m_cap:
            return list(range(k_total))

        scores = gate_logits.detach().cpu().tolist()
        ranked = sorted(range(k_total), key=lambda idx: scores[idx], reverse=True)

        by_id = {int(s["id"]): s for s in sentences}
        exc_for: Dict[int, List[int]] = {}
        for idx, s in enumerate(sentences):
            if s.get("is_exception_clause") and s.get("modifies_sentence_id") is not None:
                exc_for.setdefault(int(s["modifies_sentence_id"]), []).append(idx)

        chosen: List[int] = []
        chosen_set: set[int] = set()

        def _lock(idx: int):
            if 0 <= idx < k_total and idx not in chosen_set and len(chosen) < m_cap:
                chosen_set.add(idx)
                chosen.append(idx)

        # During training, guarantee gold IDs are inside candidate pool so Level 2/3 receive gradients
        if self.training and gold_ids:
            for gid in gold_ids:
                _lock(int(gid))

        for idx in ranked:
            if len(chosen) >= m_cap:
                break
            s_meta = sentences[idx]
            p_hdr = s_meta.get("parent_header_id")
            if p_hdr is not None and int(p_hdr) in by_id:
                _lock(int(p_hdr))
            _lock(idx)
            for eid in exc_for.get(idx, []):
                _lock(eid)

        chosen.sort()
        return chosen

    @staticmethod
    def build_same_doc_matrix(passage_ids: Sequence[int], cand_indices: Sequence[int], device: torch.device) -> torch.Tensor:
        m = len(cand_indices)
        p_tensor = torch.tensor([passage_ids[i] for i in cand_indices], dtype=torch.long, device=device)
        same = (p_tensor.unsqueeze(0) == p_tensor.unsqueeze(1)).to(torch.float32)
        return same.unsqueeze(0)  # [1, M, M]

    def _sequence_log_prob(
        self,
        target_mem_indices: List[int],
        memory_bank: torch.Tensor,
        decoder_init_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes teacher-forced autoregressive pointer cross-entropy and average step log-probability
        for a sequence of memory indices `[idx_1, idx_2, ..., 0 (STOP)]` with strict non-repeating mask.
        """
        device = memory_bank.device
        # Target sequence always terminates with 0 (STOP)
        targets = list(target_mem_indices) + [0]
        t_steps = len(targets)

        dec_steps = [decoder_init_state]
        for mem_idx in target_mem_indices:
            dec_steps.append(memory_bank[:, mem_idx : mem_idx + 1, :])
        dec_in = torch.cat(dec_steps, dim=1)  # [1, T, D]

        raw_logits = self.level3.forward_sequence(dec_in, memory_bank).squeeze(0)  # [T, M + 1]

        # Build causal non-repeating mask: at step t, mask out candidates picked at steps < t (never mask STOP=0)
        selection_mask = torch.zeros_like(raw_logits)
        picked_so_far: List[int] = []
        for t in range(t_steps):
            for prev_idx in picked_so_far:
                if prev_idx > 0:
                    selection_mask[t, prev_idx] = -1e9
            if t < len(target_mem_indices):
                picked_so_far.append(target_mem_indices[t])

        masked_logits = raw_logits + selection_mask
        target_tensor = torch.tensor(targets, dtype=torch.long, device=device)
        ce_loss = F.cross_entropy(masked_logits, target_tensor)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        chosen_lp = log_probs.gather(1, target_tensor.unsqueeze(1)).squeeze(1)
        return ce_loss, chosen_lp.mean()

    def compute_loss(
        self,
        packed: PackedWindowsBatch,
        sentences: Sequence[Dict],
        gold_sentence_ids: Sequence[int],
        verdict_str: str,
        negative_sequences: Optional[Sequence[Sequence[int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        End-to-end hierarchical forward + composite 4-part loss:
        L_total = L_pointer + 0.40 * L_gate_focal + 0.30 * L_verdict + 0.25 * L_listwise_margin
        """
        device = packed.input_ids.device
        k_total = len(sentences)

        sent_vecs, query_vec, gate_logits, host_states = self.level1.forward_with_tokens(
            packed.input_ids,
            packed.attention_mask,
            packed.sent_window_idx,
            packed.sent_token_mask,
            packed.discourse_role_ids,
            packed.intra_doc_pos_ids,
            packed.numeric_match_ids,
        )

        # 1. Focal BCE Recall Gate Loss over ALL K sentences (handles K=500+ large context cleanly)
        gate_targets = torch.zeros(k_total, dtype=torch.float32, device=device)
        for gid in gold_sentence_ids:
            if 0 <= int(gid) < k_total:
                gate_targets[int(gid)] = 1.0
        bce = F.binary_cross_entropy_with_logits(gate_logits, gate_targets, reduction="none")
        probs = torch.sigmoid(gate_logits)
        p_t = probs * gate_targets + (1.0 - probs) * (1.0 - gate_targets)
        alpha_t = 0.80 * gate_targets + 0.20 * (1.0 - gate_targets)
        focal_gate_loss = (alpha_t * ((1.0 - p_t) ** 2.0) * bce).mean()

        # 2. Candidate Gating -> Level 2 Global Cross-Doc Sentence Graph
        cand_orig_ids = self.select_top_m_candidates(gate_logits, sentences, gold_ids=gold_sentence_ids)
        orig_to_mem = {orig_id: (j + 1) for j, orig_id in enumerate(cand_orig_ids)}  # +1 because 0 is STOP

        cand_idx_t = torch.tensor(cand_orig_ids, dtype=torch.long, device=device)
        cand_vecs = sent_vecs.index_select(0, cand_idx_t).unsqueeze(0)  # [1, M, D]
        same_doc = self.build_same_doc_matrix(packed.passage_ids, cand_orig_ids, device=device)

        memory_bank, dec_init, verdict_logits, _ = self.level2(cand_vecs, query_vec, same_doc)

        # 3. Verdict Head Loss
        v_target = torch.tensor([VERDICT_TO_ID.get(verdict_str, 0)], dtype=torch.long, device=device)
        verdict_loss = F.cross_entropy(verdict_logits, v_target)

        # 4. Autoregressive Pointer Ordering Loss
        gold_mem_seq = [orig_to_mem[int(g)] for g in gold_sentence_ids if int(g) in orig_to_mem][: self.config.max_pick_steps]
        ptr_loss, gold_avg_lp = self._sequence_log_prob(gold_mem_seq, memory_bank, dec_init)

        # 5. Listwise Sequence Permutation Margin Loss against hard negatives
        margin_losses: List[torch.Tensor] = []
        for neg_seq in list(negative_sequences or [])[:4]:
            neg_mem = [orig_to_mem[int(x)] for x in neg_seq if int(x) in orig_to_mem][: self.config.max_pick_steps]
            if neg_mem == gold_mem_seq:
                continue
            _, neg_avg_lp = self._sequence_log_prob(neg_mem, memory_bank, dec_init)
            margin_losses.append(F.relu(0.35 - (gold_avg_lp - neg_avg_lp)))

        rank_loss = torch.stack(margin_losses).mean() if margin_losses else torch.zeros((), device=device)

        # 6. Level-4 Sub-Sentence Word-Offset Span & Joiner Loss (sentence-local token coordinates [0..L_s-1])
        span_loss = torch.zeros((), device=device)
        valid_gids = [int(g) for g in gold_sentence_ids if 0 <= int(g) < k_total][: self.config.max_pick_steps]
        if valid_gids:
            local_slices, local_lens, tgt_starts, tgt_ends, tgt_joiners = [], [], [], [], []
            for gid in valid_gids:
                act_pos = torch.nonzero(packed.sent_token_mask[gid] > 0.5, as_tuple=False).squeeze(-1).tolist()
                if isinstance(act_pos, int):
                    act_pos = [act_pos]
                w_st, w_en = act_pos[0], act_pos[-1] + 1
                s_len = w_en - w_st
                local_slices.append(host_states[gid, w_st:w_en, :])
                local_lens.append(s_len)
                rel_s, rel_e = 0, s_len - 1
                win_row = packed.input_ids[packed.sent_window_idx[gid]]
                if int(win_row[w_st].item()) == 1031:
                    for rel_p in range(1, min(12, s_len)):
                        if int(win_row[w_st + rel_p].item()) == 1033 and rel_p + 1 <= rel_e:
                            rel_s = rel_p + 1
                            break
                tgt_starts.append(rel_s)
                tgt_ends.append(rel_e)
                tgt_joiners.append(0)

            max_sl = max(local_lens)
            b_cnt = len(valid_gids)
            loc_states = torch.zeros((b_cnt, max_sl, host_states.size(-1)), dtype=host_states.dtype, device=device)
            loc_mask = torch.zeros((b_cnt, max_sl), dtype=torch.float32, device=device)
            for bi, sl_t in enumerate(local_slices):
                l_i = local_lens[bi]
                loc_states[bi, :l_i, :] = sl_t
                loc_mask[bi, :l_i] = 1.0

            st_logits, en_logits, j_logits = self.level4(loc_states, query_vec, loc_mask)
            span_loss = (
                0.5 * F.cross_entropy(st_logits, torch.tensor(tgt_starts, dtype=torch.long, device=device))
                + 0.5 * F.cross_entropy(en_logits, torch.tensor(tgt_ends, dtype=torch.long, device=device))
                + 0.3 * F.cross_entropy(j_logits, torch.tensor(tgt_joiners, dtype=torch.long, device=device))
            )

        total_loss = ptr_loss + 0.40 * focal_gate_loss + 0.30 * verdict_loss + 0.25 * rank_loss + 0.35 * span_loss
        return {
            "loss": total_loss,
            "pointer_loss": ptr_loss.detach(),
            "gate_loss": focal_gate_loss.detach(),
            "verdict_loss": verdict_loss.detach(),
            "rank_loss": rank_loss.detach(),
            "span_loss": span_loss.detach(),
        }

    def compute_stage1_pretrain_loss(
        self,
        packed: PackedWindowsBatch,
        mlm_labels: torch.Tensor,  # [W, L] (-100 on unmasked tokens)
    ) -> torch.Tensor:
        """
        Stage-1 Self-Supervised Domain / From-Scratch Pretraining Objective:
        Masked Language Modeling (MLM) + Pairwise Sentence-Order Prediction (SOP).
        """
        token_states = self.level1.encode_tokens(packed.input_ids, packed.attention_mask)  # [W, L, D]
        mlm_logits = self.mlm_head(token_states)
        mlm_loss = F.cross_entropy(mlm_logits.view(-1, self.config.vocab_size), mlm_labels.view(-1), ignore_index=-100)

        sent_vecs, _, _ = self.level1(
            packed.input_ids,
            packed.attention_mask,
            packed.sent_window_idx,
            packed.sent_token_mask,
            packed.discourse_role_ids,
            packed.intra_doc_pos_ids,
        )
        if sent_vecs.size(0) >= 2:
            # Adjacent pairs within the same passage: half in true order (label 1), half reversed (label 0)
            pair_feats = []
            pair_lbls = []
            for idx in range(sent_vecs.size(0) - 1):
                if packed.passage_ids[idx] != packed.passage_ids[idx + 1]:
                    continue
                a, b = sent_vecs[idx], sent_vecs[idx + 1]
                if idx % 2 == 0:
                    pair_feats.append(torch.cat([a, b, a - b], dim=-1))
                    pair_lbls.append(1)
                else:
                    pair_feats.append(torch.cat([b, a, b - a], dim=-1))
                    pair_lbls.append(0)
            if pair_feats:
                sop_logits = self.sop_head(torch.stack(pair_feats, dim=0))
                sop_targets = torch.tensor(pair_lbls, dtype=torch.long, device=sent_vecs.device)
                sop_loss = F.cross_entropy(sop_logits, sop_targets)
                return mlm_loss + 0.5 * sop_loss
        return mlm_loss

    @torch.no_grad()
    def predict(
        self,
        packed: PackedWindowsBatch,
        sentences: Sequence[Dict],
        dedup_cosine_threshold: float = 0.94,
    ) -> Dict[str, object]:
        """
        Greedy / constrained autoregressive pointer decoding returning global ordered sentence IDs.
        Suppresses exact repeats AND cross-chunk duplicate sentences exceeding `dedup_cosine_threshold`.
        """
        self.eval()
        device = packed.input_ids.device
        if not sentences:
            return {"verdict": "UNANSWERABLE", "sentence_ids": [], "confidence": 1.0}

        sent_vecs, query_vec, gate_logits, host_states = self.level1.forward_with_tokens(
            packed.input_ids,
            packed.attention_mask,
            packed.sent_window_idx,
            packed.sent_token_mask,
            packed.discourse_role_ids,
            packed.intra_doc_pos_ids,
            packed.numeric_match_ids,
        )

        cand_orig_ids = self.select_top_m_candidates(gate_logits, sentences, gold_ids=None)
        cand_idx_t = torch.tensor(cand_orig_ids, dtype=torch.long, device=device)
        cand_vecs = sent_vecs.index_select(0, cand_idx_t).unsqueeze(0)  # [1, M, D]
        same_doc = self.build_same_doc_matrix(packed.passage_ids, cand_orig_ids, device=device)

        memory_bank, dec_init, verdict_logits, global_cands = self.level2(cand_vecs, query_vec, same_doc)

        verdict_probs = torch.softmax(verdict_logits, dim=-1).squeeze(0)
        v_id = int(torch.argmax(verdict_probs).item())
        verdict = ID_TO_VERDICT[v_id]

        # Normalized local sentence embeddings for cross-chunk duplicate suppression
        norm_cands = F.normalize(sent_vecs.index_select(0, cand_idx_t), p=2, dim=-1)  # [M, D]

        dec_seq = dec_init  # [1, 1, D]
        picked_mem_indices: List[int] = []
        step_confidences: List[float] = []
        blocked_mem = torch.zeros(memory_bank.size(1), dtype=torch.bool, device=device)

        for _ in range(self.config.max_pick_steps):
            all_step_logits = self.level3.forward_sequence(dec_seq, memory_bank)  # [1, t+1, M+1]
            next_logits = all_step_logits[0, -1, :].clone()                       # [M+1]
            next_logits[blocked_mem] = -1e9

            probs = torch.softmax(next_logits, dim=-1)
            chosen_mem = int(torch.argmax(probs).item())
            step_confidences.append(float(probs[chosen_mem].item()))

            if chosen_mem == 0:  # [STOP] selected
                break

            picked_mem_indices.append(chosen_mem)
            blocked_mem[chosen_mem] = True

            # Suppress near-duplicate cross-chunk copies of the sentence just picked
            cand_j = chosen_mem - 1
            sims = torch.mv(norm_cands, norm_cands[cand_j])  # [M]
            dup_cands = torch.nonzero(sims >= dedup_cosine_threshold, as_tuple=False).squeeze(-1).tolist()
            if isinstance(dup_cands, int):
                dup_cands = [dup_cands]
            for dc in dup_cands:
                # Only suppress duplicates residing in OTHER chunks so adjacent intra-chunk steps aren't blocked
                if packed.passage_ids[cand_orig_ids[dc]] != packed.passage_ids[cand_orig_ids[cand_j]]:
                    blocked_mem[dc + 1] = True

            next_vec = memory_bank[:, chosen_mem : chosen_mem + 1, :]
            dec_seq = torch.cat([dec_seq, next_vec], dim=1)

        global_ordered_ids = [cand_orig_ids[m_idx - 1] for m_idx in picked_mem_indices]

        if not global_ordered_ids:
            verdict = "UNANSWERABLE"
        elif verdict == "UNANSWERABLE" and global_ordered_ids:
            # Reconcile if pointer confidently extracted sentences while verdict head hedged
            verdict = "DIRECT"

        avg_conf = sum(step_confidences) / max(1, len(step_confidences))
        return {
            "verdict": verdict,
            "sentence_ids": global_ordered_ids,
            "confidence": round(avg_conf, 4),
        }


# Full descriptive aliases alongside compact HSPNet / HSPConfig names
HierarchicalSentencePointer = HSPNet
HierarchicalSentencePointerConfig = HSPConfig

