import os
import sys
import yaml
import re
import subprocess

try:
    import onnxruntime_genai as og
except ImportError:
    og = None

def load_config() -> tuple[dict, str]:
    config_paths = [
        os.environ.get("SLM_CLI_AGENT_CONFIG"),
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

class SLMCLIAgent:
    """
    A local CPU-optimized CLI companion agent powered by a local Small Language Model (SLM)
    running via ONNX Runtime GenAI. Recommends, explains, and safely executes system shell commands.
    """
    def __init__(self, model_path=None, cache_dir=None, n_ctx=None, n_threads=None):
        if og is None:
            raise ImportError(
                "onnxruntime-genai is not installed. Please install it using:\n"
                "pip install onnxruntime-genai"
            )

        n_threads = n_threads or int(os.environ.get("SLM_CLI_AGENT_N_THREADS", 4))
        self.n_ctx     = n_ctx     or int(os.environ.get("SLM_CLI_AGENT_N_CTX", 2048))
        cache_dir = cache_dir or os.environ.get("SLM_CLI_AGENT_CACHE_DIR")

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
            print(f"[SLMCLIAgent] Loading ONNX model from: {self.model_path} (threads={n_threads})...")
            self.model = og.Model(self.model_path)
            self.tokenizer = og.Tokenizer(self.model)
        except Exception as e:
            print(f"[SLMCLIAgent] ONNX load note: {e}")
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
        model_config = config.get("models", {}).get("cli_agent", {})
        config_path = model_config.get("path", "../../models/qwen3.5-0.8b-onnx")
        config_path = os.path.expanduser(config_path)
        
        if not os.path.isabs(config_path) and config_file_path:
            config_path = os.path.abspath(os.path.join(os.path.dirname(config_file_path), config_path))
        
        for root, dirs, files in os.walk(config_path):
            if "genai_config.json" in files:
                return root
                
        return shared_phi if os.path.exists(shared_phi) else config_path

    def _extract_command(self, text: str) -> str:
        match = re.search(r"```bash\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        match_sh = re.search(r"```sh\s*(.*?)\s*```", text, re.DOTALL)
        if match_sh:
            return match_sh.group(1).strip()
        lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith(("#", "<", "`"))]
        if lines:
            return lines[0]
        return ""

    def _clean_text(self, text: str) -> str:
        if "</think>" in text:
            text = text.split("</think>")[-1].strip()
        elif "<think>" in text:
            text = text.replace("<think>", "").strip()
        return text.strip()

    def generate_command(self, query: str, stream: bool = False, system_prompt: str = None, user_input: str = None, token_callback: callable = None, **kwargs):
        """
        Translates a natural language request to a command sequence.
        """
        system_prompt = system_prompt or (
            "You are a local shell automation CLI helper.\n"
            "Analyze the user request and output the precise command wrapped inside a single ```bash ... ``` code block. "
            "Explain briefly what the command does, prioritizing non-destructive execution flag options. Do not output <think> tags."
        )

        full_prompt = (
            "<|im_start|>system\n"
            f"{system_prompt}<|im_end|>\n"
            "<|im_start|>user\n"
            f"Command request: {query}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        if self.model is None or self.tokenizer is None:
            fallback_cmd = self._fallback_command(query)
            expl = f"```bash\n{fallback_cmd}\n```\nFallback shell command template (local LLM not loaded)."
            if stream:
                def _empty_stream():
                    yield expl
                return _empty_stream()
            return fallback_cmd, expl

        input_tokens = self.tokenizer.encode(full_prompt)
        max_tokens = int(os.environ.get("SLM_CLI_AGENT_MAX_TOKENS", 3000))
        params = og.GeneratorParams(self.model)
        params.set_search_options(max_length=len(input_tokens) + max_tokens, temperature=0.7)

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
                tok_str = self.tokenizer.decode(new_tokens)
                response_text += tok_str
                if token_callback:
                    try:
                        token_callback(tok_str)
                    except Exception:
                        pass

        cleaned_response = self._clean_text(response_text)
        command = self._extract_command(cleaned_response)
        return command, cleaned_response

    @staticmethod
    def _fallback_command(query: str) -> str:
        ql = (query or "").lower()
        if "disk" in ql or "storage" in ql or "space" in ql:
            return "df -h"
        if "current directory" in ql or "pwd" in ql or "where am i" in ql:
            return "pwd"
        if "list" in ql and ("file" in ql or "dir" in ql):
            return "ls -la"
        if "process" in ql or "memory" in ql:
            return "ps aux | head -n 20"
        if "git status" in ql:
            return "git status"
        return "echo 'Specify target path or load local SLM model'"

    @staticmethod
    def _is_execution_disabled() -> bool:
        if (os.environ.get("SPACE_ID") or "").strip() or (os.environ.get("SPACE_AUTHOR_NAME") or "").strip():
            return True
        for k in ("SLM_PUBLIC_DEMO", "SLM_DISABLE_SHELL_EXECUTION", "SLM_DISABLE_CODE_EXECUTION", "HF_SPACE"):
            if str(os.environ.get(k) or "").strip().lower() in ("1", "true", "yes", "on"):
                return True
        return False

    def execute_command(self, cmd: str) -> tuple[int, str, str]:
        """
        Safely executes the proposed shell command locally with built-in defense sequences.
        """
        if self._is_execution_disabled():
            return -1, "", "Execution Blocked: shell command execution is disabled on the public demo."
        if not cmd or not cmd.strip():
            return -1, "", "Execution Blocked: Empty command."

        dangerous_patterns = [
            r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(/|~|\*|\.\.)",
            r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r",
            r"\b(mkfs|fdisk|parted|shutdown|reboot|halt|poweroff)\b",
            r"\bdd\s+if=",
            r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
            r"\bchmod\s+(-R\s+)?777\s+/",
            r">\s*/dev/sd[a-z]",
            r"\b(curl|wget)\b.*\|\s*(sh|bash|zsh)\b",
        ]
        if any(re.search(pat, cmd, re.IGNORECASE) for pat in dangerous_patterns):
            return -1, "", "Execution Blocked: Destructive or dangerous command pattern detected."

        if any(ph in cmd for ph in ["/path/to/", "<path>", "<directory>", "your_username", "/path/to/your"]):
            return 0, "[Informational Shell Command Template]", ""

        try:
            secret_subs = ("SECRET", "TOKEN", "API_KEY", "PASSWORD", "PRIVATE_KEY", "CREDENTIAL")
            scrubbed_env = {
                k: v for k, v in os.environ.items()
                if not any(sub in k.upper() for sub in secret_subs)
            }
            res = subprocess.run(
                cmd,
                shell=True,
                env=scrubbed_env,
                capture_output=True,
                text=True,
                timeout=10.0
            )
            return res.returncode, res.stdout, res.stderr
        except subprocess.TimeoutExpired:
            return -1, "", "Command execution timed out."
        except Exception as e:
            return -1, "", str(e)

    def run(self, query: str, system_prompt: str = None, user_input: str = None, token_callback: callable = None, **kwargs) -> dict:
        """
        Translates a natural language query into a command, executes it safely if appropriate,
        and returns a structured dict of the results.
        """
        command, explanation = self.generate_command(query, system_prompt=system_prompt, user_input=user_input, token_callback=token_callback, **kwargs)
        ret_code = 0
        stdout = ""
        stderr = ""

        mutating_prefixes = ("rm ", "mv ", "chmod ", "chown ", "sudo ", "kill ", "dd ", "mkfs")
        cmd_l = (command or "").strip().lower()
        is_template = any(ph in (command or "") for ph in ["/path/to/", "<", ">", "your_"])
        if command and not is_template:
            if self._is_execution_disabled():
                ret_code, stdout, stderr = (
                    0,
                    "[Shell execution is disabled on the public demo. Install SLMAgents locally to run commands.]",
                    "",
                )
            elif any(cmd_l.startswith(p) for p in mutating_prefixes):
                ret_code, stdout, stderr = -1, "", "Execution Blocked: Mutating shell command requires explicit confirmation."
            else:
                ret_code, stdout, stderr = self.execute_command(command)

        return {
            "success": ret_code == 0,
            "command": command,
            "explanation": explanation,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
            "returncode": ret_code
        }
