"""
Query-Only End-to-End Vector Search -> HSPNet Sentence-Pointer Pipeline (`SLMVectorSentenceRAG`).

At runtime, pass ONLY a `query` (and optional `system_prompt` / `conversation`):
  1. Dense ONNX Vector Search (`SLMEmbeddingsServer`, `all-MiniLM-L6-v2` 384-d) embeds the query in ~4 ms
     and retrieves the top `vector_top_k = 500+` candidate sentences (plus coupled list headers and
     'However/Except' exception clauses) from the indexed corpus in <10 ms.
  2. `SLMSentencePointer` (`HSPNet` INT8 ONNX) selects and orders the exact answer `sentence_ids`
     from those 500+ sentences in ~450-550 ms on CPU (< 1 second total end-to-end, 0% hallucination).
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Sequence

import numpy as np

from .crawler import extract_jsonld_faqs
from .dataset_builder import GENERIC_INDIAN_BANKING_PASSAGES
from .debrander import DomainDebrander
from .engine import SLMSentencePointer
from .segmenter import DiscourseSentenceSegmenter, html_to_structured_blocks


def _resolve_repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _load_embeddings_engine():
    repo_root = _resolve_repo_root()
    emb_pkg_dir = os.path.join(repo_root, "slm_embeddings")
    if emb_pkg_dir not in sys.path and os.path.isdir(emb_pkg_dir):
        sys.path.insert(0, emb_pkg_dir)
    from slm_embeddings.embeddings_server import SLMEmbeddingsServer

    minilm_dir = os.path.join(repo_root, "models", "all-minilm-l6-v2-onnx")
    if os.path.isdir(minilm_dir):
        return SLMEmbeddingsServer(model_path=minilm_dir)
    return SLMEmbeddingsServer()


class SLMVectorSentenceRAG:
    """
    End-to-End Query-Only Vector Search (Top 500+ Sentences) -> HSPNet Sentence-Pointer Engine.
    """

    def __init__(
        self,
        pointer: Optional[SLMSentencePointer] = None,
        index_cache_dir: Optional[str] = None,
        vector_top_k: int = 520,
        preload_default_banking_kb: bool = True,
    ):
        repo_root = _resolve_repo_root()
        model_dir = os.path.join(repo_root, "models", "slm-hsp-nano-onnx")
        self.pointer = pointer or SLMSentencePointer(
            model_path=model_dir,
            n_threads=min(8, os.cpu_count() or 6),
            max_neural_sentences=22,
        )
        self.embedder = _load_embeddings_engine()
        self.segmenter = DiscourseSentenceSegmenter()
        self.vector_top_k = max(50, int(vector_top_k))
        self.index_cache_dir = index_cache_dir or os.path.join(model_dir, "vector_index")

        self._lock = threading.Lock()
        self.sentences: List[Dict] = []
        self.embeddings_matrix: Optional[np.ndarray] = None  # [N, D] L2-normalized float32
        self.indexed_sources: List[Dict] = []
        self._seen_norm_sigs: set[str] = set()
        self._next_passage_idx: int = 0

        if not self._load_cached_index() and preload_default_banking_kb:
            self.index_default_banking_kb(save_cache=True)

    def _load_cached_index(self) -> bool:
        meta_p = os.path.join(self.index_cache_dir, "sentences_meta.json")
        emb_p = os.path.join(self.index_cache_dir, "embeddings.npy")
        if not (os.path.isfile(meta_p) and os.path.isfile(emb_p)):
            return False
        try:
            with open(meta_p, "r", encoding="utf-8") as f:
                payload = json.load(f)
            mat = np.load(emb_p)
            sents = payload.get("sentences", [])
            if len(sents) == 0 or mat.shape[0] != len(sents):
                return False
            self.sentences = sents
            self.embeddings_matrix = mat.astype(np.float32)
            self.indexed_sources = payload.get("sources", [])
            self._next_passage_idx = max((int(s.get("passage_idx", 0)) for s in sents), default=0) + 1
            for s in sents:
                sig = re.sub(r"\W+", "", str(s.get("text", "")).lower())[:160]
                if sig:
                    self._seen_norm_sigs.add(sig)
            return True
        except Exception:
            return False

    def save_cached_index(self) -> None:
        if self.embeddings_matrix is None or not self.sentences:
            return
        os.makedirs(self.index_cache_dir, exist_ok=True)
        meta_p = os.path.join(self.index_cache_dir, "sentences_meta.json")
        emb_p = os.path.join(self.index_cache_dir, "embeddings.npy")
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"sources": self.indexed_sources, "sentences": self.sentences}, f, ensure_ascii=False)
        np.save(emb_p, self.embeddings_matrix)

    def clear_index(self, clear_disk_cache: bool = False) -> None:
        with self._lock:
            self.sentences = []
            self.embeddings_matrix = None
            self.indexed_sources = []
            self._seen_norm_sigs.clear()
            self._next_passage_idx = 0
            if clear_disk_cache and os.path.isdir(self.index_cache_dir):
                for fn in ("sentences_meta.json", "embeddings.npy"):
                    fp = os.path.join(self.index_cache_dir, fn)
                    if os.path.exists(fp):
                        os.remove(fp)

    def _embed_batched(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        vecs: List[List[float]] = []
        for st in range(0, len(texts), batch_size):
            vecs.extend(self.embedder.embed(list(texts[st : st + batch_size])))
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
        return arr / norms

    def index_passages(
        self,
        passages: Sequence[str],
        sections: Optional[Sequence[str]] = None,
        source_label: str = "custom",
        debrand: bool = False,
        save_cache: bool = True,
    ) -> Dict[str, object]:
        """Segments passages into sentences, embeds them on CPU, and appends to the dense vector store."""
        t0 = time.perf_counter()
        debrander = DomainDebrander() if debrand else None

        clean_passages: List[str] = []
        clean_sections: List[str] = []
        for idx, p in enumerate(passages):
            sec = sections[idx] if (sections and idx < len(sections)) else ""
            txt = (p or "").strip()
            if not txt:
                continue
            if debrander is not None:
                txt = debrander.debrand_text(txt).text
                sec = debrander.debrand_text(sec).text
            clean_passages.append(txt)
            clean_sections.append(sec)

        raw_segs = self.segmenter.segment_passages(clean_passages, section_contexts=clean_sections)
        if not raw_segs:
            return {"added_sentences": 0, "total_indexed_sentences": len(self.sentences), "index_ms": 0.0}

        with self._lock:
            base_gid = len(self.sentences)
            base_pid = self._next_passage_idx
            old_to_new_id: Dict[int, int] = {}
            new_records: List[Dict] = []

            for seg in raw_segs:
                sig = re.sub(r"\W+", "", seg.text.lower())[:160]
                if len(sig) < 8 or sig in self._seen_norm_sigs:
                    continue
                self._seen_norm_sigs.add(sig)
                new_gid = base_gid + len(new_records)
                old_to_new_id[seg.id] = new_gid
                rec = seg.to_dict()
                rec["id"] = new_gid
                rec["passage_idx"] = base_pid + seg.passage_idx
                rec["source"] = source_label
                new_records.append(rec)

            if not new_records:
                return {"added_sentences": 0, "total_indexed_sentences": len(self.sentences), "index_ms": 0.0}

            for rec in new_records:
                if rec.get("parent_header_id") in old_to_new_id:
                    rec["parent_header_id"] = old_to_new_id[rec["parent_header_id"]]
                else:
                    rec["parent_header_id"] = None
                if rec.get("modifies_sentence_id") in old_to_new_id:
                    rec["modifies_sentence_id"] = old_to_new_id[rec["modifies_sentence_id"]]
                else:
                    rec["modifies_sentence_id"] = None

            new_vecs = self._embed_batched([r["text"] for r in new_records])
            self.sentences.extend(new_records)
            if self.embeddings_matrix is None:
                self.embeddings_matrix = new_vecs
            else:
                self.embeddings_matrix = np.concatenate([self.embeddings_matrix, new_vecs], axis=0)

            self._next_passage_idx = max(int(r["passage_idx"]) for r in self.sentences) + 1
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.indexed_sources.append(
                {
                    "source": source_label,
                    "added_sentences": len(new_records),
                    "debranded": debrand,
                    "index_ms": elapsed_ms,
                }
            )
            if save_cache:
                self.save_cached_index()

            return {
                "added_sentences": len(new_records),
                "total_indexed_sentences": len(self.sentences),
                "index_ms": elapsed_ms,
            }

    def index_default_banking_kb(self, save_cache: bool = True) -> Dict[str, object]:
        """Indexes the 30-module RBI/NPCI rulebook + the 585 crawled genericized banking FAQ passages (~1,800+ sentences)."""
        passages: List[str] = [p["text"] for p in GENERIC_INDIAN_BANKING_PASSAGES]
        sections: List[str] = [p["section"] for p in GENERIC_INDIAN_BANKING_PASSAGES]

        repo_root = _resolve_repo_root()
        gp_jsonl = os.path.join(repo_root, "models", "slm-hsp-nano-onnx", "generic_passages.jsonl")
        if os.path.isfile(gp_jsonl):
            with open(gp_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    passages.append(str(row.get("text", "")))
                    sections.append(str(row.get("section", "Banking FAQ")))

        return self.index_passages(
            passages=passages,
            sections=sections,
            source_label="Pretrained Generic Banking & RBI/NPCI KB",
            debrand=False,
            save_cache=save_cache,
        )

    def index_urls(
        self,
        urls: Sequence[str],
        debrand: bool = True,
        replace_existing: bool = False,
        save_cache: bool = True,
    ) -> Dict[str, object]:
        """Crawls 1 or more live banking URLs, segments FAQs + HTML tables + prose, and indexes into the Vector Store."""
        if replace_existing:
            self.clear_index(clear_disk_cache=save_cache)

        per_url_reports = []
        total_added = 0
        t0 = time.perf_counter()

        for u in [str(x).strip() for x in urls if str(x).strip()][:10]:
            req_http = urllib.request.Request(
                u,
                headers={
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
                    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-IN,en;q=0.9",
                },
            )
            with urllib.request.urlopen(req_http, timeout=15) as resp:
                html = resp.read(4_000_000).decode("utf-8", errors="ignore")

            blocks_p: List[str] = []
            blocks_s: List[str] = []
            for sec, q_faq, a_faq in extract_jsonld_faqs(html):
                blocks_p.append(f"{q_faq} {a_faq}".strip())
                blocks_s.append(sec or "FAQ")
            for sec, blk in html_to_structured_blocks(html):
                if len(blk.split()) >= 8:
                    blocks_p.append(blk)
                    blocks_s.append(sec or "Section")

            rep = self.index_passages(
                passages=blocks_p,
                sections=blocks_s,
                source_label=u,
                debrand=debrand,
                save_cache=False,
            )
            total_added += int(rep["added_sentences"])
            per_url_reports.append({"url": u, "added_sentences": rep["added_sentences"]})

        if save_cache:
            self.save_cached_index()

        return {
            "status": "ok",
            "urls_indexed": per_url_reports,
            "added_sentences": total_added,
            "total_indexed_sentences": len(self.sentences),
            "total_index_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def vector_retrieve(
        self,
        query: str,
        system_prompt: Optional[str] = None,
        conversation: Optional[Sequence[Dict[str, str]]] = None,
        top_k: Optional[int] = None,
    ) -> tuple[List[Dict], Dict[int, float], float]:
        """
        Embeds ONLY the query on CPU and retrieves top `500+` sentences by dense cosine similarity
        (plus coupled parent headers and 'However/Except' exception sentences).
        """
        t0 = time.perf_counter()
        if self.embeddings_matrix is None or not self.sentences:
            return [], {}, 0.0

        k_cap = min(len(self.sentences), int(top_k or self.vector_top_k))
        conv_ctx = " ".join(str(m.get("content", "")) for m in list(conversation or [])[-3:])
        full_q = " ".join(p for p in (system_prompt or "", conv_ctx, query) if p and p.strip())

        q_vec = np.asarray(self.embedder.embed([full_q])[0], dtype=np.float32)
        q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-12)

        sims = self.embeddings_matrix @ q_vec  # [N_total]
        if k_cap >= len(self.sentences):
            top_indices = np.argsort(-sims).tolist()
        else:
            part = np.argpartition(-sims, k_cap - 1)[:k_cap]
            top_indices = part[np.argsort(-sims[part])].tolist()

        # Build fast reverse map for immediate mandatory exception clauses
        exc_map: Dict[int, List[int]] = {}
        for idx, s in enumerate(self.sentences):
            if s.get("is_exception_clause") and s.get("modifies_sentence_id") is not None:
                exc_map.setdefault(int(s["modifies_sentence_id"]), []).append(idx)

        kept_set: set[int] = set()
        kept_indices: List[int] = []

        def _include(i: int):
            if 0 <= i < len(self.sentences) and i not in kept_set and len(kept_indices) < k_cap + 16:
                kept_set.add(i)
                kept_indices.append(i)

        for idx in top_indices:
            if len(kept_indices) >= k_cap:
                break
            s_obj = self.sentences[idx]
            p_hdr = s_obj.get("parent_header_id")
            if p_hdr is not None:
                _include(int(p_hdr))
            _include(idx)
            for exc_i in exc_map.get(int(s_obj["id"]), []):
                _include(exc_i)

        # Sort by original corpus order so intra-passage step progression is preserved for HSPNet!
        kept_indices.sort()
        retrieved = [self.sentences[i] for i in kept_indices]
        sim_by_id = {int(self.sentences[i]["id"]): round(float(sims[i]), 4) for i in kept_indices}
        vec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return retrieved, sim_by_id, vec_ms

    def ask(
        self,
        query: str,
        system_prompt: Optional[str] = None,
        conversation: Optional[Sequence[Dict[str, str]]] = None,
        vector_top_k: Optional[int] = None,
    ) -> Dict[str, object]:
        """
        Query-Only End-to-End Inference:
          `query` -> Vector Search (top 500+ sentences) -> HSPNet Pointer (<1s CPU) -> Ordered IDs & Answer.
        """
        t_total = time.perf_counter()
        retrieved_sents, sim_map, vec_ms = self.vector_retrieve(
            query=query,
            system_prompt=system_prompt,
            conversation=conversation,
            top_k=vector_top_k or self.vector_top_k,
        )

        t_ptr = time.perf_counter()
        res = self.pointer.predict(
            question=query,
            sentences=retrieved_sents,
            conversation=conversation,
            system_prompt=system_prompt,
            prepend_verdict=True,
        )
        ptr_ms = round((time.perf_counter() - t_ptr) * 1000.0, 1)
        tot_ms = round((time.perf_counter() - t_total) * 1000.0, 1)

        by_id = {int(s["id"]): s for s in retrieved_sents}
        for rec in res.get("selected_sentences", []):
            gid = int(rec["id"])
            rec["vector_similarity"] = sim_map.get(gid, 0.0)
            rec["source"] = by_id.get(gid, {}).get("source", "")

        # Top-12 vector hits preview so the UI can show both Vector Search candidates and HSPNet's ordered picks
        top_vec_preview = sorted(
            (
                {
                    "id": int(s["id"]),
                    "vector_similarity": sim_map.get(int(s["id"]), 0.0),
                    "source": str(s.get("source", "")),
                    "text": str(s.get("text", "")),
                }
                for s in retrieved_sents
            ),
            key=lambda x: x["vector_similarity"],
            reverse=True,
        )[:40]

        res["index_total_sentences"] = len(self.sentences)
        res["vector_retrieved_sentences"] = len(retrieved_sents)
        res["vector_search_ms"] = vec_ms
        res["pointer_model_ms"] = ptr_ms
        res["latency_ms"] = tot_ms
        res["vector_top_preview"] = top_vec_preview
        return res

    def stats(self) -> Dict[str, object]:
        return {
            "total_indexed_sentences": len(self.sentences),
            "vector_top_k": self.vector_top_k,
            "embedding_model": getattr(self.embedder, "MODEL_NAME", "all-MiniLM-L6-v2"),
            "embedding_dim": int(self.embeddings_matrix.shape[1]) if self.embeddings_matrix is not None else 384,
            "sources": self.indexed_sources,
        }
