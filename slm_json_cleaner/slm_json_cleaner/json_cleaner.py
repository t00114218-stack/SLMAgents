import os
import sys
import yaml
import json
import re

try:
    import onnxruntime_genai as og
except ImportError:
    og = None

def load_config() -> tuple[dict, str]:
    config_paths = [
        os.environ.get("SLM_JSON_CLEANER_CONFIG"),
        "./config.yaml",
        "../config.yaml",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    ]
    for path in config_paths:
        if path and os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return yaml.safe_load(f) or {}, os.path.abspath(path)
            except Exception:
                pass
    return {}, ""

class SLMJSONCleaner:
    """
    A local CPU-optimized JSON text sanitizer powered by a local Small Language Model (SLM)
    running via ONNX Runtime GenAI. Repair and format unstructured, broken strings into schema valid JSON structures.
    """
    def __init__(self, model_path=None, cache_dir=None, n_ctx=None, n_threads=None):
        if og is None:
            raise ImportError(
                "onnxruntime-genai is not installed. Please install it using:\n"
                "pip install onnxruntime-genai"
            )

        n_threads = n_threads or int(os.environ.get("SLM_JSON_CLEANER_N_THREADS", 4))
        self.n_ctx     = n_ctx     or int(os.environ.get("SLM_JSON_CLEANER_N_CTX", 2048))
        cache_dir = cache_dir or os.environ.get("SLM_JSON_CLEANER_CACHE_DIR")

        os.environ["OMP_NUM_THREADS"] = str(n_threads)
        os.environ["MKL_NUM_THREADS"] = str(n_threads)
            
        try:
            from slm_harness.runtime.legacy_bridge import get_shared_genai, install_smart_og_dispatch
            install_smart_og_dispatch()
            if True:
                self.model, self.tokenizer = get_shared_genai()
                if self.model and self.tokenizer:
                    self.model_path = "shared_onnx"
                    return
        except Exception:
            pass

        self.model_path = self._resolve_model_path(model_path, cache_dir)
        try:
            print(f"[SLMJSONCleaner] Loading ONNX model from: {self.model_path} (threads={n_threads})...")
            self.model = og.Model(self.model_path)
            self.tokenizer = og.Tokenizer(self.model)
        except Exception as e:
            print(f"[SLMJSONCleaner] ONNX load note: {e}")
            self.model = None
            self.tokenizer = None
        
    def _resolve_model_path(self, model_path=None, cache_dir=None) -> str:
        if model_path and os.path.exists(model_path):
            return os.path.abspath(model_path)

        shared_qwen = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models", "qwen3.5-0.8b-onnx")
        if os.path.exists(shared_qwen):
            return shared_qwen

        shared_phi = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models", "phi-3.5-mini-instruct-onnx", "cpu_and_mobile", "cpu-int4-awq-block-128-acc-level-4")
        if os.path.exists(shared_phi):
            return shared_phi

        config, config_file_path = load_config()
        model_config = config.get("models", {}).get("json_cleaner", {})
        config_path = model_config.get("path", "../../models/qwen3.5-0.8b-onnx")
        config_path = os.path.expanduser(config_path)
        
        if not os.path.isabs(config_path) and config_file_path:
            config_path = os.path.abspath(os.path.join(os.path.dirname(config_file_path), config_path))
        
        for root, dirs, files in os.walk(config_path):
            if "genai_config.json" in files:
                return root
                
        return shared_phi if os.path.exists(shared_phi) else config_path

    def _extract_json_block(self, text: str) -> str:
        if "</think>" in text:
            text = text.split("</think>")[-1].strip()
        elif "<think>" in text:
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

        match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        
        # Brace matcher fallback
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace_match:
            return brace_match.group(1).strip()
            
        return text.strip()

    @staticmethod
    def _deterministic_repair(raw_text: str, schema_dict: dict = None):
        """Deterministically repairs malformed JSON without corrupting string literals."""
        import ast
        if not raw_text or not str(raw_text).strip():
            return None, False

        # 1. Try harness RFC 8259 JSON repair first
        try:
            from slm_harness.runtime.constrained import extract_and_repair_json
            parsed, err = extract_and_repair_json(raw_text, schema=schema_dict if isinstance(schema_dict, dict) and "properties" in schema_dict else None)
            if err is None and isinstance(parsed, (dict, list)):
                return parsed, True
        except Exception:
            pass

        candidate = raw_text.strip()
        m = re.search(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL)
        if m:
            candidate = m.group(1).strip()

        # 2. Strict JSON
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, (dict, list)):
                return parsed, True
        except Exception:
            pass

        # 3. Trailing commas + unquoted keys + single quotes outside strings
        fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
        fixed = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)', r'\1"\2"\3', fixed)
        try:
            parsed = json.loads(fixed)
            if isinstance(parsed, (dict, list)):
                return parsed, True
        except Exception:
            pass

        # 4. Safe Python AST literal_eval (only replace bare true/false/null outside quotes)
        def _replace_bare_keywords(s: str) -> str:
            out = []
            in_str = False
            quote_ch = ""
            i = 0
            n = len(s)
            while i < n:
                ch = s[i]
                if in_str:
                    out.append(ch)
                    if ch == "\\" and i + 1 < n:
                        out.append(s[i + 1])
                        i += 2
                        continue
                    if ch == quote_ch:
                        in_str = False
                    i += 1
                else:
                    if ch in ('"', "'"):
                        in_str = True
                        quote_ch = ch
                        out.append(ch)
                        i += 1
                    else:
                        matched = False
                        for kw, repl in (("true", "True"), ("false", "False"), ("null", "None")):
                            if s[i : i + len(kw)] == kw:
                                prev_ok = i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_")
                                next_ok = i + len(kw) >= n or not (s[i + len(kw)].isalnum() or s[i + len(kw)] == "_")
                                if prev_ok and next_ok:
                                    out.append(repl)
                                    i += len(kw)
                                    matched = True
                                    break
                        if not matched:
                            out.append(ch)
                            i += 1
            return "".join(out)

        for cand in (fixed, candidate):
            try:
                parsed = ast.literal_eval(_replace_bare_keywords(cand))
                if isinstance(parsed, (dict, list)):
                    return parsed, True
            except Exception:
                pass
        return None, False

    def clean_json(self, malformed_text: str, schema_dict: dict = None, stream: bool = False, system_prompt: str = None, user_input: str = None, token_callback: callable = None, **kwargs):
        """
        Sanitizes raw broken JSON input strings to match a schema schema_dict.
        If stream=True, returns a token generator.
        If stream=False, runs deterministic repair first and falls back to local SLM repair if needed.
        """
        schema_dict = schema_dict or {}

        # Fast deterministic repair path (zero hallucination, <1ms, preserves string contents)
        if not stream:
            parsed_fast, ok_fast = self._deterministic_repair(malformed_text, schema_dict)
            if ok_fast:
                if token_callback:
                    try:
                        token_callback(json.dumps(parsed_fast))
                    except Exception:
                        pass
                return parsed_fast, True

        if self.model is None or self.tokenizer is None:
            parsed_fb, ok_fb = self._deterministic_repair(malformed_text, schema_dict)
            if stream:
                def _fb_stream():
                    yield json.dumps(parsed_fb) if ok_fb else "{}"
                return _fb_stream()
            if ok_fb:
                return parsed_fb, True
            return {"raw_output": malformed_text, "error": "Standard JSON decoding failed"}, False

        system_prompt = system_prompt or (
            "You are a local JSON sanitization utility.\n"
            "Analyze the malformed text and output ONLY the valid JSON object inside a ```json ... ``` code block. "
            "Never append explanations or <think> tags outside the code block."
        )

        user_prompt = (
            f"Broken Text:\n{malformed_text}\n\n"
            f"Required JSON Structure Schema:\n{json.dumps(schema_dict, indent=2)}"
        )

        full_prompt = (
            "<|im_start|>system\n"
            f"{system_prompt}<|im_end|>\n"
            "<|im_start|>user\n"
            f"{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        input_tokens = self.tokenizer.encode(full_prompt)
        max_tokens = int(os.environ.get("SLM_JSON_CLEANER_MAX_TOKENS", 3000))
        params = og.GeneratorParams(self.model)
        params.set_search_options(max_length=len(input_tokens) + max_tokens, temperature=0.2)

        if stream:
            def _stream_generator():
                generator = og.Generator(self.model, params)
                generator.append_tokens(input_tokens)
                in_think = False
                while not generator.is_done():
                    generator.generate_next_token()
                    new_tokens = generator.get_next_tokens()
                    if len(new_tokens) > 0:
                        token_id = int(new_tokens[0])
                        if token_id in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                            break
                        decoded_chunk = self.tokenizer.decode(new_tokens)
                        if "<think>" in decoded_chunk:
                            in_think = True
                            continue
                        if "</think>" in decoded_chunk:
                            in_think = False
                            continue
                        if not in_think:
                            yield decoded_chunk
            return _stream_generator()

        generator = og.Generator(self.model, params)
        generator.append_tokens(input_tokens)
        response_text = ""
        while not generator.is_done():
            generator.generate_next_token()
            new_tokens = generator.get_next_tokens()
            if len(new_tokens) > 0:
                token_id = int(new_tokens[0])
                if token_id in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                    break
                response_text += self.tokenizer.decode(new_tokens)

        json_block = self._extract_json_block(response_text)
        parsed, ok = self._deterministic_repair(json_block, schema_dict)
        if ok:
            return parsed, True

        return {"raw_output": json_block, "error": "Standard JSON decoding failed"}, False
