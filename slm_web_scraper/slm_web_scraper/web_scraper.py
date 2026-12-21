import os
import sys
import yaml
import json
import re

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    import onnxruntime_genai as og
except ImportError:
    og = None

def load_config():
    config_paths = [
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

class SLMWebScraper:
    """
    A local CPU-optimized Web Scraper powered by a local MIT-licensed Phi-3.5 model
    running via ONNX Runtime GenAI. Cleans raw HTML inputs locally and extracts schema-defined structures.
    """
    def __init__(self, model_path=None, cache_dir=None, n_ctx=None, n_threads=None):
        if og is None:
            raise ImportError(
                "onnxruntime-genai is not installed. Please install it using:\n"
                "pip install onnxruntime-genai"
            )

        n_threads = n_threads or int(os.environ.get("SLM_WEB_SCRAPER_N_THREADS", 4))
        self.n_ctx     = n_ctx     or int(os.environ.get("SLM_WEB_SCRAPER_N_CTX", 4096))
        cache_dir = cache_dir or os.environ.get("SLM_WEB_SCRAPER_CACHE_DIR")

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
            print(f"[SLMWebScraper] Loading ONNX model from: {self.model_path} (threads={n_threads})...")
            self.model = og.Model(self.model_path)
            self.tokenizer = og.Tokenizer(self.model)
        except Exception as e:
            print(f"[SLMWebScraper] ONNX load note: {e}")
            self.model = None
            self.tokenizer = None

    def _resolve_model_path(self, model_path=None, cache_dir=None) -> str:
        target_path = None
        if model_path:
            target_path = model_path
        elif cache_dir and os.path.exists(cache_dir):
            target_path = cache_dir
        else:
            shared_qwen = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models", "qwen3.5-0.8b-onnx")
            if os.path.exists(shared_qwen):
                return shared_qwen
            shared_phi = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models", "phi-3.5-mini-instruct-onnx", "cpu_and_mobile", "cpu-int4-awq-block-128-acc-level-4")
            if os.path.exists(shared_phi):
                return shared_phi
            config, config_file_path = load_config()
            model_config = config.get("models", {}).get("web_scraper", {})
            config_path = model_config.get("path", "../../models/qwen3.5-0.8b-onnx")
            config_path = os.path.expanduser(config_path)
            
            if not os.path.isabs(config_path) and config_file_path:
                config_path = os.path.abspath(os.path.join(os.path.dirname(config_file_path), config_path))
                
            for root, dirs, files in os.walk(config_path):
                if "genai_config.json" in files:
                    return root
                    
            target_path = shared_phi if os.path.exists(shared_phi) else config_path
            
        return target_path

    def _make_soup(self, html_content: str):
        if BeautifulSoup is None:
            return None
        try:
            return BeautifulSoup(html_content, "lxml")
        except Exception:
            try:
                return BeautifulSoup(html_content, "html.parser")
            except Exception:
                return None

    def clean_html(self, html_content: str) -> str:
        """Removes script, style, and navigation tags from HTML to optimize input context window."""
        if not html_content:
            return ""

        soup = self._make_soup(html_content)
        if soup is not None:
            # Remove non-content tags
            non_content_tags = ["script", "style", "nav", "footer", "header", "noscript", "aside", "iframe"]
            for element in soup(non_content_tags):
                try:
                    element.extract()
                except Exception:
                    pass
                
            # Clean elements by classes or IDs matching navigation/advertising terms (collect first to avoid mutating during iteration)
            to_remove = []
            for element in list(soup.find_all(True)):
                if getattr(element, "attrs", None) is None:
                    continue
                cls = element.get("class", [])
                if isinstance(cls, list):
                    cls = " ".join(cls)
                cls = str(cls).lower()
                element_id = str(element.get("id", "")).lower()

                if any(term in cls or term in element_id for term in ["menu", "nav", "sidebar", "ad-", "banner", "footer"]):
                    to_remove.append(element)
            for element in to_remove:
                try:
                    element.extract()
                except Exception:
                    pass
                    
            # Get clean text representation
            text = soup.get_text(separator="\n")
        else:
            # High-speed regex HTML strip fallback if bs4 is not available
            text = re.sub(r'<(script|style|nav|footer|header|noscript|aside|iframe)[^>]*>.*?</\1>', '', html_content, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r'<[^>]+>', ' ', text)
        
        # Strip redundant white lines
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)

    def _get_vision_parser(self):
        if not hasattr(self, "_vision_parser") or self._vision_parser is None:
            try:
                from slm_vision_parser.vision_parser import SLMVisionParser  # type: ignore
            except ImportError:
                base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                workspace_dir = os.path.dirname(base_dir)
                vision_parser_path = os.path.join(workspace_dir, "slm_vision_parser")
                if vision_parser_path not in sys.path:
                    sys.path.insert(0, vision_parser_path)
                from slm_vision_parser.vision_parser import SLMVisionParser  # type: ignore
            
            self._vision_parser = SLMVisionParser()
        return self._vision_parser

    def process_images_in_html(self, html_content: str, base_url: str = None) -> str:
        """Locates all <img> tags, downloads them, describes them via SLMVisionParser, and replaces tags with descriptions."""
        soup = self._make_soup(html_content)
        if soup is None:
            return html_content
        img_tags = soup.find_all("img")
        
        if not img_tags:
            return html_content
            
        try:
            vision = self._get_vision_parser()
        except Exception as e:
            print(f"[SLMWebScraper] Vision parser import failed: {e}. Skipping image extraction.")
            return html_content
            
        import urllib.request
        import urllib.parse
        import tempfile
        
        for img in img_tags:
            src = img.get("src", "")
            if not src:
                continue
                
            # Resolve relative URLs
            if base_url:
                src_url = urllib.parse.urljoin(base_url, src)
            else:
                src_url = src
                
            temp_path = None
            try:
                print(f"[SLMWebScraper] Extracting and parsing image: {src_url} ...")
                
                # Fetch image data
                if "slmagents.ai" in src_url or "spcv-slm-agents.hf.space" in src_url or src_url.startswith("file://") or not src_url.startswith("http"):
                    # Check locally
                    basename = src_url.split("/")[-1]
                    local_path = f"./website/{basename}"
                    if not os.path.exists(local_path):
                        local_path = f".Portal/{basename}"
                    if os.path.exists(local_path):
                        temp_path = local_path
                else:
                    headers = {"User-Agent": "Mozilla/5.0"}
                    req = urllib.request.Request(src_url, headers=headers)
                    with urllib.request.urlopen(req, timeout=8) as response:
                        img_data = response.read()
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                        f.write(img_data)
                        temp_path = f.name
                        
                if temp_path and os.path.exists(temp_path):
                    # Run vision parser
                    desc = vision.parse_image(temp_path, task="<DETAILED_CAPTION>")
                    if desc.strip():
                        desc_text = f" [Image Description: {desc.strip()}] "
                        img.replace_with(soup.new_string(desc_text))
            except Exception as e:
                print(f"[SLMWebScraper] Failed to parse image {src}: {e}")
            finally:
                # Only remove downloaded temp files
                if temp_path and temp_path.startswith(tempfile.gettempdir()) and os.path.exists(temp_path):
                    os.remove(temp_path)
                    
        return str(soup)

    def describe_tables_in_html(self, html_content: str) -> str:
        """Finds all <table> elements and describes them using the local model (or deterministic text fallback), replacing them in-place."""
        soup = self._make_soup(html_content)
        if soup is None:
            return html_content
        tables = soup.find_all("table")
        if not tables:
            return html_content
        if self.model is None or self.tokenizer is None:
            for table in tables:
                rows = []
                for tr in table.find_all("tr"):
                    cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                    if any(cells):
                        rows.append(" | ".join(cells))
                if rows:
                    table.replace_with(soup.new_string(" [Table: " + "; ".join(rows) + "] "))
            return str(soup)
            
        for table in tables:
            table_str = str(table)
            
            # Phi-3.5 instructions for translating tabular DOM tree to natural text paragraph
            system_prompt = (
                "You are an offline HTML table explainer.\n"
                "Read the HTML table and generate a natural language text description summarizing the columns, rows, entries, and parameters clearly. Do not output markdown tables or pipes."
            )
            user_prompt = f"HTML Table:\n{table_str}\n\nGenerate a clean natural language paragraph describing this table:"
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            full_prompt = ""
            for msg in messages:
                full_prompt += f"<|{msg['role']}|>\n{msg['content']}<|end|>\n"
            full_prompt += "<|assistant|>\n"
            
            try:
                input_tokens = self.tokenizer.encode(full_prompt)
                max_tokens = int(os.environ.get("SLM_WEB_SCRAPER_MAX_TOKENS", 3000))
                params = og.GeneratorParams(self.model)
                params.set_search_options(max_length=len(input_tokens) + max_tokens, temperature=0.7)
                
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
                
                desc = response_text.strip()
                if desc:
                    table.replace_with(soup.new_string(f" [Table Description: {desc}] "))
            except Exception as e:
                print(f"[SLMWebScraper] Table description failed: {e}")
                
        return str(soup)

    def scrape_url(self, url: str, schema_dict: dict = None, max_retries: int = 3, system_prompt: str = None, user_input: str = None):
        """Fetches html from URL and extracts cleaned main content text, avoiding navigation/menus and ads."""
        if "slmagents.ai" in url or "spcv-slm-agents.hf.space" in url or "localhost" in url:
            basename = url.split("/")[-1]
            if not basename:
                basename = "index.html"
            local_path = f"./website/{basename}"
            if not os.path.exists(local_path):
                local_path = f".Portal/{basename}"
            
            with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
                html_content = f.read()
        else:
            import urllib.request
            headers = {"User-Agent": "Mozilla/5.0"}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                html_content = response.read().decode("utf-8", errors="ignore")
                
        html_content = self.process_images_in_html(html_content, base_url=url)
        html_content = self.describe_tables_in_html(html_content)
        if schema_dict is None:
            return self.clean_html(html_content)
            
        return self.scrape(html_content, schema_dict, max_retries)

    def _extract_json(self, text: str) -> str:
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace_match:
            return brace_match.group(1).strip()
        return text.strip()

    def scrape(self, html_or_url: str = "", schema_dict: dict = None, max_retries: int = 3, url: str = None, token_callback: callable = None, **kwargs) -> dict:
        """Strips HTML content or fetches URL and parses the remainder into a schema compliant JSON structure with live token streaming."""
        target_url = url or (html_or_url.strip() if isinstance(html_or_url, str) and html_or_url.strip().startswith("http") else None)
        if target_url:
            if token_callback:
                try:
                    token_callback(f"🕷️ **Scraping URL**: `{target_url}`...\n\n")
                except Exception:
                    pass
            cleaned_text = self.scrape_url(target_url, schema_dict=None)
        else:
            html_content = html_or_url or ""
            html_content = self.process_images_in_html(html_content)
            html_content = self.describe_tables_in_html(html_content)
            cleaned_text = self.clean_html(html_content)

        if schema_dict is None:
            schema_dict = {"summary": "Overview of page", "content": "Cleaned page content"}

        if self.model is None or self.tokenizer is None:
            lines = [l for l in cleaned_text.splitlines() if l.strip()]
            out = {}
            for k in schema_dict.keys():
                kl = str(k).lower()
                if kl in ("title", "heading", "name") and lines:
                    out[k] = lines[0]
                elif kl in ("summary", "overview"):
                    out[k] = " ".join(lines[:3])[:400]
                else:
                    out[k] = cleaned_text[:2000]
            return out
        
        system_prompt = (
            "You are a local Web Scraper utility.\n"
            "Analyze the cleaned web text and extract the data to populate a structured JSON block matching the target schema. "
            "IMPORTANT: Output actual extracted data. Never copy schema type descriptors (such as 'string', 'integer', 'boolean') or templates. "
            "Return the final completed JSON inside a ```json ... ``` code block. Never output explanation headers or footers."
        )

        user_prompt = (
            f"Web Page Content:\n{cleaned_text[:8000]}\n\n"
            f"Target JSON Schema Structure to Populate:\n{json.dumps(schema_dict, indent=2)}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        for attempt in range(max_retries):
            full_prompt = ""
            for msg in messages:
                full_prompt += f"<|{msg['role']}|>\n{msg['content']}<|end|>\n"
            full_prompt += "<|assistant|>\n"

            input_tokens = self.tokenizer.encode(full_prompt)
            max_tokens = int(os.environ.get("SLM_WEB_SCRAPER_MAX_TOKENS", 3000))
            params = og.GeneratorParams(self.model)
            params.set_search_options(max_length=len(input_tokens) + max_tokens, temperature=0.7)
            
            generator = og.Generator(self.model, params)
            generator.append_tokens(input_tokens)
            
            response_text = ""
            while not generator.is_done():
                generator.generate_next_token()
                new_tokens = generator.get_next_tokens()
                if len(new_tokens) > 0:
                    token_id = int(new_tokens[0])
                    if token_id in (151643, 151645, 248046, 248044, 248045, 32000, 32007) or token_id >= 151936:
                        break
                    tok_str = self.tokenizer.decode(new_tokens)
                    response_text += tok_str
                    if token_callback:
                        try:
                            token_callback(tok_str)
                        except Exception:
                            pass

            json_block = self._extract_json(response_text)
            try:
                parsed = json.loads(json_block)
                return parsed
            except Exception as e:
                messages.append({"role": "assistant", "content": response_text})
                messages.append({
                    "role": "user",
                    "content": f"JSON syntax failed with error: {e}. Correct formatting errors and return valid schema block inside ```json ```."
                })

        return {"error": "Scraping failed to align with schema dict specifications"}

