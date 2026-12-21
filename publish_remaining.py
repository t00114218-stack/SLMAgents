import glob
import os
import subprocess
import sys
import urllib.request

AGENTS = [
    "slm-sentence-pointer", "slm-text-to-sql", "slm-embeddings", "slm-math",
    "slm-security", "slm-json-cleaner", "slm-data", "slm-pdf", "slm-memory",
    "slm-task-planner", "slm-git-repo-manager", "slm-vision-parser",
    "slm-email", "slm-meeting", "slm-pkb", "slm-web-scraper", "slm-web-agent",
    "slm-search-orchestrator", "slm-translation", "slm-voice",
    "slm-cli-agent", "slm-code-interpreter", "slm-db-migration",
    "slm-document-parser", "slm-orchestrator", "slm-rag", "slm-summarizer",
]

DIR_MAP = {
    name: name.replace("-", "_") for name in AGENTS
}
DIR_MAP["slm-data"] = "slm_data"

def get_published_packages():
    print("Checking published packages on PyPI using JSON API...")
    published = []
    for name in AGENTS:
        url = f"https://pypi.org/pypi/{name}/json"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response:
                if response.status == 200:
                    published.append(name)
        except Exception:
            pass
    return published

def main():
    published = get_published_packages()
    remaining = [name for name in AGENTS if name not in published]
    
    print(f"\nStatus:")
    print(f"  Published: {len(published)}/{len(AGENTS)}")
    print(f"  Remaining: {len(remaining)}/{len(AGENTS)}")
    
    if not remaining:
        print("\nAll packages are already published! 🎉")
        return

    print("\nPackages to publish:")
    for name in remaining:
        print(f"  - {name} (directory: {DIR_MAP[name]})")

    token = os.environ.get("TWINE_PASSWORD")
    if not token:
        token = input("\nEnter your PyPI token (starts with pypi-): ").strip()
        if not token:
            print("Token required to upload. Aborting.")
            return

    os.environ["TWINE_USERNAME"] = "__token__"
    os.environ["TWINE_PASSWORD"] = token

    print("\nStarting upload...")
    for name in remaining:
        dir_name = DIR_MAP[name]
        dist_files = sorted(glob.glob(f"{dir_name}/dist/*"))
        if not dist_files:
            print(f"Skipping {name}: no dist files found in {dir_name}/dist/")
            continue
        print(f"\nUploading {name}...")
        try:
            subprocess.run(
                [sys.executable, "-m", "twine", "upload", "--non-interactive", "--skip-existing"] + dist_files,
                check=True
            )
            print(f"Successfully uploaded {name}!")
        except subprocess.CalledProcessError as e:
            print(f"Failed to upload {name}: {e}")
            print("Stopping due to rate limit or upload error.")
            break

if __name__ == "__main__":
    main()
