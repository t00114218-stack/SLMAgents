import os
import re
import sys
import yaml

try:
    import sympy as sp
except ImportError:
    sp = None

try:
    import onnxruntime_genai as og
except ImportError:
    og = None

def load_config() -> tuple[dict, str]:
    config_paths = [
        os.environ.get("SLM_MATH_CONFIG"),
        "./config.yaml",
        "../config.yaml",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"),
    ]
    for path in config_paths:
        if path and os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return yaml.safe_load(f) or {}, os.path.abspath(path)
            except Exception:
                pass
    return {}, ""

class SLMMathAgent:
    """
    A CPU-optimized Math Agent powered by a local Small Language Model (SLM)
    running via ONNX Runtime GenAI for deep step-by-step mathematical reasoning.
    """
    def __init__(self, model_path=None):
        self.config, _ = load_config()
        self.model = None
        self.tokenizer = None
        try:
            from slm_harness.runtime.legacy_bridge import get_shared_genai, install_smart_og_dispatch
            install_smart_og_dispatch()
            if True:
                self.model, self.tokenizer = get_shared_genai()
        except Exception:
            pass

    def _clean_text(self, text: str) -> str:
        if "</think>" in text:
            text = text.split("</think>")[-1].strip()
        elif "<think>" in text:
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
            text = re.sub(r'<think>.*', '', text, flags=re.DOTALL).strip()
        return text.strip()

    def _solve_symbolic(self, problem_description: str) -> tuple[bool, str]:
        """Exact deterministic SymPy solver supporting arithmetic, equations (any variable), derivatives, and integrals."""
        if sp is None:
            return False, ""
        try:
            from slm_harness.verifiers.grounding_math import try_deterministic_math_solve, verify_or_solve_sympy
            det = try_deterministic_math_solve(problem_description)
            if det and ": `" in det:
                ans = det.rsplit(": `", 1)[-1].rstrip("`")
                return True, ans
            # Try stripping leading natural-language wrappers like "Solve for y:" or "What is"
            cleaned = re.sub(
                r"^(?:please\s+)?(?:solve|evaluate|calculate|compute|simplify|find|what\s+is)(?:\s+for\s+[a-zA-Z])?\s*[:\-]?\s*",
                "",
                problem_description.strip().rstrip("?.!"),
                flags=re.IGNORECASE,
            ).strip()
            q_low = problem_description.lower()
            op = "differentiate" if ("differentiate" in q_low or "derivative" in q_low) else (
                "integrate" if ("integrate" in q_low or "integral" in q_low) else "auto"
            )
            cleaned = re.sub(r"\s+with\s+respect\s+to\s+[a-zA-Z].*$", "", cleaned, flags=re.IGNORECASE).strip()
            out = verify_or_solve_sympy(cleaned, operation=op)
            if out.passed and out.cleaned_artifact:
                return True, out.cleaned_artifact
        except Exception:
            pass
        return False, ""

    def solve(self, problem_description: str, system_prompt: str = None, user_input: str = None, token_callback: callable = None, **kwargs) -> dict:
        if not problem_description or not problem_description.strip():
            return {"success": False, "error": "Empty problem description", "response": "Please provide a mathematical equation or problem to solve."}

        # 1. Exact Symbolic SymPy Verification (100% accuracy for equations, arithmetic, calculus)
        sym_ok, sym_result = self._solve_symbolic(problem_description)
        if sym_ok and sym_result:
            resp_str = (
                f"### 📐 Mathematical Solution\n\n"
                f"**Problem**: `{problem_description.strip()}`\n\n"
                f"🎯 **Verified Exact Answer (SymPy)**: **{sym_result}**"
            )
            if token_callback:
                try:
                    token_callback(resp_str)
                except Exception:
                    pass
            return {
                "success": True,
                "problem": problem_description,
                "result": sym_result,
                "explanation": resp_str,
                "response": resp_str,
                "verified_by": "sympy",
            }

        # 2. Dynamic Neural Generation via local SLM ONNX engine for word problems
        if self.model and self.tokenizer and og is not None:
            sys_prompt = system_prompt or (
                "You are an expert mathematician and educator.\n"
                "Provide a complete, rigorous, step-by-step mathematical solution to the user's problem.\n"
                "Show all intermediate derivations, factoring/quadratic formula steps or integration steps, and conclude with the final answer clearly highlighted in bold.\n"
                "Do not think out loud or output any <think> tags. Write the final formatted mathematical explanation directly."
            )
            full_prompt = (
                "<|im_start|>system\n"
                f"{sys_prompt}<|im_end|>\n"
                "<|im_start|>user\n"
                f"{problem_description}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            try:
                input_tokens = self.tokenizer.encode(full_prompt)
                max_tokens = int(os.environ.get("SLM_MATH_MAX_TOKENS", 512))
                params = og.GeneratorParams(self.model)
                params.set_search_options(max_length=len(input_tokens) + max_tokens, temperature=0.2, repetition_penalty=1.15)
                generator = og.Generator(self.model, params)
                generator.append_tokens(input_tokens)

                tokens = []
                while not generator.is_done():
                    generator.generate_next_token()
                    new_tokens = generator.get_next_tokens()
                    if len(new_tokens) > 0:
                        tid = int(new_tokens[0])
                        if tid in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                            break
                        tok_str = self.tokenizer.decode(new_tokens)
                        tokens.append(tok_str)
                        if token_callback:
                            try:
                                token_callback(tok_str)
                            except Exception:
                                pass

                gen_text = self._clean_text("".join(tokens))
                if gen_text:
                    return {
                        "success": True,
                        "problem": problem_description,
                        "result": gen_text,
                        "explanation": gen_text,
                        "response": gen_text
                    }
            except Exception as e:
                print(f"[SLMMathAgent] Neural generation note: {e}")

        return {
            "success": False,
            "problem": problem_description,
            "result": "",
            "error": "Unable to solve problem symbolically and no local neural model is active.",
            "explanation": "",
            "response": f"Unable to solve `{problem_description}` automatically without an active math model."
        }
