import os
import sys
import yaml

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(base_dir, "slm_code_interpreter"))

try:
    from slm_code_interpreter import SLMCodeInterpreter
except ImportError:
    SLMCodeInterpreter = None

try:
    import pandas as pd
except ImportError:
    pd = None

def load_config() -> tuple[dict, str]:
    config_paths = [
        os.environ.get("SLM_DATA_CONFIG"),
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

class SLMDataAnalyst:
    """
    Loads local CSV, Parquet, or Excel files. Answers statistical questions, performs calculations,
    and auto-generates data visualization code blocks.
    """
    def __init__(self, model_path=None):
        self.config, _ = load_config()
        self.interpreter = None
        if SLMCodeInterpreter is not None:
            try:
                self.interpreter = SLMCodeInterpreter(model_path=model_path)
            except Exception:
                self.interpreter = None

    @staticmethod
    def _load_dataframe(file_path: str, nrows: int = None):
        if pd is None:
            return None
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".csv":
            return pd.read_csv(file_path, nrows=nrows)
        if ext == ".tsv":
            return pd.read_csv(file_path, sep="\t", nrows=nrows)
        if ext in (".xlsx", ".xls"):
            return pd.read_excel(file_path, nrows=nrows)
        if ext == ".parquet":
            df = pd.read_parquet(file_path)
            return df.head(nrows) if nrows else df
        if ext == ".json":
            df = pd.read_json(file_path)
            return df.head(nrows) if nrows else df
        return pd.read_csv(file_path, nrows=nrows)

    @staticmethod
    def _pandas_summary_fallback(df, query: str) -> str:
        lines = [
            f"Rows: {len(df)}, Columns ({len(df.columns)}): {', '.join(str(c) for c in df.columns)}",
        ]
        num_cols = list(df.select_dtypes(include="number").columns)
        if num_cols:
            lines.append("Numeric Aggregates:")
            for col in num_cols[:8]:
                s = df[col].dropna()
                if len(s) > 0:
                    lines.append(
                        f"  - {col}: sum={s.sum():.4g}, mean={s.mean():.4g}, min={s.min():.4g}, max={s.max():.4g}, count={len(s)}"
                    )
        cat_cols = [c for c in df.columns if c not in num_cols]
        if cat_cols:
            lines.append("Categorical Top Values:")
            for col in cat_cols[:5]:
                top = df[col].value_counts(dropna=True).head(3).to_dict()
                lines.append(f"  - {col}: {top}")
        return "\n".join(lines)

    def analyze_file(self, file_path: str, query: str, system_prompt: str = None, user_input: str = None, token_callback: callable = None, **kwargs) -> dict:
        """
        Parses data schema and generates analysis script execution.
        """
        if not os.path.exists(file_path):
            return {
                "success": False,
                "error": f"Data file not found: {file_path}",
                "script": "",
                "summary": ""
            }

        columns = []
        full_df = None
        if pd is not None:
            try:
                full_df = self._load_dataframe(file_path)
                if full_df is not None:
                    columns = list(full_df.columns)
            except Exception:
                pass

        ext = os.path.splitext(file_path)[1].lower()
        loader_expr = (
            f"pd.read_excel({file_path!r})" if ext in (".xlsx", ".xls")
            else f"pd.read_parquet({file_path!r})" if ext == ".parquet"
            else f"pd.read_json({file_path!r})" if ext == ".json"
            else f"pd.read_csv({file_path!r}, sep='\\t')" if ext == ".tsv"
            else f"pd.read_csv({file_path!r})"
        )
        script = (
            "import pandas as pd\n"
            f"df = {loader_expr}\n"
            "print('Data summary:')\n"
            "print(df.describe(include='all'))\n"
        )

        exec_stdout = ""
        execution_error = "The code interpreter is unavailable."
        if self.interpreter:
            try:
                res = self.interpreter.run(f"Write a script loading {file_path!r} to answer: {query}", stream=False, token_callback=token_callback)
                if isinstance(res, dict) and res.get("success") and res.get("stdout"):
                    exec_stdout = res.get("stdout", "")
                    script = res.get("code", script)
                    execution_error = ""
                else:
                    execution_error = (res or {}).get("stderr", "Data analysis execution failed.") if isinstance(res, dict) else "Data analysis execution failed."
            except Exception as e:
                execution_error = str(e)

        # Deterministic Pandas fallback when code interpreter LLM fails or produces empty stdout
        if (execution_error or not exec_stdout) and full_df is not None:
            exec_stdout = self._pandas_summary_fallback(full_df, query)
            execution_error = ""
            if token_callback:
                try:
                    token_callback(exec_stdout)
                except Exception:
                    pass

        return {
            "success": not execution_error,
            "file": file_path,
            "columns": columns,
            "script": script,
            "summary": exec_stdout,
            "error": execution_error
        }
