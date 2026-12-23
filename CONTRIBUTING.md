# Contributing to SLMAgents

Thank you for helping build **SLMAgents**!

> **Our Mission — AI for All People at Zero Cost:** Make capable, private AI available to everyone on everyday laptop and server CPUs — running 100% offline with zero GPU requirement, zero cloud subscriptions, and `$0` API token cost.

Whether you want to test SLMAgents on your laptop CPU, add a new specialist offline agent, improve quantized CPU inference speed, or fix a bug, every contribution is welcome.

---

## Ways to Contribute (From 5 Minutes to Deep Systems Work)

1. **Share a 5-Minute CPU Hardware Benchmark (`good first issue`)**
   - Run `./slm doctor` and `./slm bench` on your machine (Intel, AMD Ryzen, Apple Silicon M1–M5, Windows 11, Ubuntu/Fedora/Arch, or ARM64 Linux) and open a [CPU Benchmark Report](../../issues/new?template=cpu_benchmark_report.md).
2. **Build a New Pure-CPU Agent or Skill (`15–30 minutes`)**
   - Propose or add a new offline specialist agent or reusable harness skill that runs strictly within CPU & RAM watermarks (`0 GPU`, `$0` cloud API dependencies).
3. **Quantization, Runtime & Packaging Improvements**
   - `llama.cpp` GGUF (`n_gpu_layers=0`) and INT4/INT8 ONNX Runtime CPU optimizations (`AVX2`, `AVX-512 VNNI`, `ARM NEON`).
   - Docker Compose recipes, Homebrew/Winget/AppImage packaging, and MCP client integrations (`./slm mcp-serve`).
4. **Pick Up an Open Issue**
   - Browse starter tasks at **[`github.com/t00114218-stack/SLMAgents/contribute`](https://github.com/t00114218-stack/SLMAgents/contribute)**.

---

## Local Development Quickstart

1. **Fork & Clone**
   ```bash
   git clone https://github.com/<your-username>/SLMAgents.git
   cd SLMAgents
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Verify Your CPU Environment**
   ```bash
   ./slm doctor
   ```

3. **Create a Feature Branch**
   ```bash
   git checkout -b feat/your-feature-name
   ```

4. **Design Principles for All Contributions**
   - **Pure-CPU First (`0 GPU`)**: Every feature must run cleanly on standard multi-core CPUs (`n_gpu_layers=0` / `CPUExecutionProvider`) without requiring CUDA or paid external API keys.
   - **Respect RAM Watermarks**: Keep `lite` (`<= 2.5 GB`), `balanced` (`<= 4.7 GB`), and `power` (`<= 8.5 GB`) profile budgets intact.
   - **Zero Secrets in Commits**: Never commit API keys, tokens, or `.env` files.

5. **Run Unit Tests Before Opening a Pull Request**
   ```bash
   python -m unittest discover -s tests -p "test_*.py" -v
   ```

6. **Open a Pull Request**
   - Push your branch to your fork and open a Pull Request against `main` with a short summary of what you built or fixed and your `./slm doctor` output.

---

## Community & Questions

- **GitHub Discussions**: Ask architecture questions, share ideas, or vote on upcoming offline agents in [Discussions](https://github.com/t00114218-stack/SLMAgents/discussions).
- **Releases**: Click **Watch → Custom → Releases** at the top of the repo to get notified when new CPU models and standalone OS installers ship.
