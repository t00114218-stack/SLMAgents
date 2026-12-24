# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Instead, please report security findings privately using either of the following channels:

1. **GitHub Private Vulnerability Reporting** on [`SLMAgentsLab/SLMAgents`](https://github.com/SLMAgentsLab/SLMAgents/security/advisories/new) (preferred), or
2. **Email**: `suryaprakash.c.v@gmail.com` with subject `[SECURITY] SLMAgents`.

Please include affected file paths/endpoints, reproduction steps, and potential impact. We aim to acknowledge reports within 48 hours and coordinate disclosure once a fix is deployed.

## Security Architecture Notes

- **Public Cloud Demo (`SLM_PUBLIC_DEMO=1` / Hugging Face Spaces)**: Server-side Python execution, shell command execution, and administrative/local-workspace routes are disabled, and containers run as an unprivileged non-root user (`slmuser`, UID `1000`).
- **Local Execution (`127.0.0.1`)**: Local API and IDE helper servers bind to loopback (`127.0.0.1`), enforce per-session authentication tokens and strict `Origin` / `Content-Type: application/json` validation, and run generated Python inside an isolated environment with scrubbed environment variables and CPython runtime audit hooks blocking host filesystem, network, and subprocess escapes.
