"""
Comprehensive Security Regression Tests for SLMAgents:
  1. `run_code_safely()` isolation: scrubs secrets, blocks host file reads/writes, blocks network sockets,
     blocks child processes/FFI, and blocks execution completely in public demo mode (`SLM_PUBLIC_DEMO=1`).
  2. FastAPI (`main.py`) route security: blocks unauthenticated `/api/run_agent` & `/api/system/update/*`,
     blocks cross-origin CORS & CSRF attempts, enforces `Content-Type: application/json`, blocks SSRF internal URLs,
     disables administrative/workspace routes on the public demo, and permits authenticated same-origin / Bearer flows.
  3. Port `8085` helper (`slm_code_interpreter.server`): enforces per-session token, `Host`, `Origin`, and `Content-Type`.
  4. `Dockerfile`: enforces non-root `USER slmuser` (UID `1000`) and `SLM_PUBLIC_DEMO=1`.
"""

from __future__ import annotations

import http.client
import json
import os
import socketserver
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class SecurityHardeningTests(unittest.TestCase):
    def test_01_run_code_safely_isolates_secrets_filesystem_network_and_subprocesses(self):
        from slm_code_interpreter.executor import run_code_safely

        with patch.dict(
            os.environ,
            {
                "SLM_PUBLIC_DEMO": "0",
                "SPACE_ID": "",
                "HF_TOKEN": "hf_test_secret_do_not_leak_999",
                "GITHUB_TOKEN": "ghp_test_secret_do_not_leak_999",
            },
            clear=False,
        ):
            # 1. Pure computation & local scratch file inside sandbox CWD succeed
            rc_ok, out_ok, err_ok = run_code_safely(
                "import functools, json, math\n"
                "with open('scratch.txt', 'w') as f:\n"
                "    f.write('ok_42')\n"
                "print(open('scratch.txt').read(), int(math.sqrt(144)))\n"
            )
            self.assertEqual(rc_ok, 0, msg=err_ok)
            self.assertEqual(out_ok.strip(), "ok_42 12")

            # 2. Parent environment secrets are completely scrubbed
            rc_env, out_env, _ = run_code_safely(
                "import os\n"
                "print(os.environ.get('HF_TOKEN', 'CLEAN'), os.environ.get('GITHUB_TOKEN', 'CLEAN'))\n"
            )
            self.assertEqual(rc_env, 0)
            self.assertEqual(out_env.strip(), "CLEAN CLEAN")

            # 3. Reading host files outside sandbox directory is blocked
            main_py_path = os.path.join(REPO_ROOT, "main.py")
            rc_read, _, err_read = run_code_safely(f"print(open({main_py_path!r}).read()[:50])")
            self.assertNotEqual(rc_read, 0)
            self.assertIn("PermissionError", err_read)

            # 4. Writing outside sandbox directory is blocked
            rc_write, _, err_write = run_code_safely("open('/tmp/slm_unauthorized_probe.txt', 'w').write('x')")
            self.assertNotEqual(rc_write, 0)
            self.assertIn("PermissionError", err_write)

            # 5. Network socket creation/connection is blocked
            rc_net, _, err_net = run_code_safely(
                "import socket\n"
                "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "s.connect(('1.1.1.1', 80))\n"
            )
            self.assertNotEqual(rc_net, 0)
            self.assertIn("PermissionError", err_net)

            # 6. Spawning child processes is blocked
            rc_sub, _, err_sub = run_code_safely("import subprocess\nsubprocess.run(['id'])")
            self.assertNotEqual(rc_sub, 0)
            self.assertIn("PermissionError", err_sub)

            # 7. Infinite/slow loops are killed cleanly on timeout
            rc_to, _, err_to = run_code_safely("import time\ntime.sleep(5)\n", timeout=0.6)
            self.assertEqual(rc_to, -1)
            self.assertIn("Timeout", err_to)

    def test_02_public_demo_mode_disables_code_cli_and_verifier_execution(self):
        from slm_cli_agent.cli_agent import SLMCLIAgent
        from slm_code_interpreter.executor import run_code_safely
        from slm_harness.verifiers.code_sql_json import verify_python_code

        with patch.dict(os.environ, {"SLM_PUBLIC_DEMO": "1"}, clear=False):
            rc, out, err = run_code_safely("print('should_not_run')")
            self.assertEqual(rc, -1)
            self.assertEqual(out, "")
            self.assertIn("disabled on the public demo", err)

            cli = SLMCLIAgent.__new__(SLMCLIAgent)
            rc_cli, _, err_cli = cli.execute_command("pwd")
            self.assertEqual(rc_cli, -1)
            self.assertIn("disabled on the public demo", err_cli)

            ver = verify_python_code("```python\nraise SystemExit('must_not_execute')\n```", execute=True)
            self.assertTrue(ver.passed)
            self.assertIn("disabled on public demo", str(ver.output))

    def test_03_fastapi_auth_cors_csrf_public_demo_and_ssrf_guards(self):
        import main
        from slm_harness.governance.http_security import get_or_create_server_api_token

        api_token = get_or_create_server_api_token()

        with TestClient(main.app) as unauth_client:
            # 1. Unauthenticated /api/run_agent is rejected with 401
            r_run = unauth_client.post(
                "/api/run_agent",
                json={"agent_key": "code_interpreter", "inputs": {"instruction": "print(1)"}},
            )
            self.assertEqual(r_run.status_code, 401)

            # 2. Unauthenticated /api/system/update/push & /pull are rejected
            r_push = unauth_client.post("/api/system/update/push", json={"message": "pwn"})
            self.assertIn(r_push.status_code, (401, 403))

            r_pull = unauth_client.post("/api/system/update/pull", json={"force": True})
            self.assertIn(r_pull.status_code, (401, 403))

            # 3. Evil cross-origin CORS preflight & POST are rejected
            r_preflight = unauth_client.options(
                "/api/run_agent",
                headers={
                    "Origin": "https://evil-attacker.example",
                    "Access-Control-Request-Method": "POST",
                },
            )
            self.assertNotEqual(r_preflight.headers.get("access-control-allow-origin"), "*")
            self.assertNotEqual(
                r_preflight.headers.get("access-control-allow-origin"),
                "https://evil-attacker.example",
            )

            r_csrf_origin = unauth_client.post(
                "/api/run_agent",
                headers={
                    "Origin": "https://evil-attacker.example",
                    "Authorization": f"Bearer {api_token}",
                },
                json={"agent_key": "math_agent", "inputs": {"query": "2+2"}},
            )
            self.assertEqual(r_csrf_origin.status_code, 403)

            # 4. Non-JSON Content-Type (form/text CSRF) is rejected with 415
            r_text = unauth_client.post(
                "/api/run_agent",
                content='{"agent_key":"math_agent"}',
                headers={
                    "Content-Type": "text/plain",
                    "Authorization": f"Bearer {api_token}",
                },
            )
            self.assertEqual(r_text.status_code, 415)

            # 5. Public read-only endpoints remain accessible
            r_stats = unauth_client.get("/api/health")
            self.assertEqual(r_stats.status_code, 200)

            # 6. Same-origin loopback browser cookie + X-SLM-Token bootstrap works cleanly
            with patch.dict(os.environ, {"SLM_PUBLIC_DEMO": "0", "SLM_REQUIRE_API_TOKEN": "0", "SPACE_ID": ""}, clear=False):
                r_home = unauth_client.get("/index.html", headers={"Sec-Fetch-Site": "none"})
                self.assertEqual(r_home.status_code, 200)
                self.assertIn("slm_session", r_home.cookies)

                r_sess = unauth_client.get("/api/auth/session", headers={"Sec-Fetch-Site": "same-origin"})
                self.assertEqual(r_sess.status_code, 200)
                ui_tok = r_sess.json()["ui_token"]
                self.assertTrue(ui_tok.startswith("ui1."))

            # 7. Public demo mode blocks local builder / update routes even with valid UI token
            with patch.dict(os.environ, {"SLM_PUBLIC_DEMO": "1"}, clear=False):
                r_demo_pull = unauth_client.post(
                    "/api/system/update/pull",
                    headers={"Authorization": f"Bearer {api_token}"},
                    json={"force": False},
                )
                self.assertEqual(r_demo_pull.status_code, 403)

                r_demo_builder = unauth_client.post(
                    "/api/projects/builder/browse-dirs",
                    headers={"Authorization": f"Bearer {api_token}"},
                    json={"path": "/"},
                )
                self.assertEqual(r_demo_builder.status_code, 403)

            # 8. SSRF protection rejects loopback and cloud metadata URLs on /api/sentence-pointer/crawl
            for bad_url in ("http://127.0.0.1:7860/", "http://169.254.169.254/latest/meta-data/", "file:///etc/passwd"):
                r_ssrf = unauth_client.post(
                    "/api/sentence-pointer/crawl",
                    headers={"Authorization": f"Bearer {api_token}"},
                    json={"urls": [bad_url]},
                )
                self.assertEqual(r_ssrf.status_code, 400, msg=f"Expected 400 for {bad_url}")

    def test_04_local_helper_server_8085_enforces_token_origin_host_and_content_type(self):
        import slm_code_interpreter.server as helper_srv

        with patch.dict(os.environ, {"SLM_PUBLIC_DEMO": "0", "SPACE_ID": ""}, clear=False):
            httpd = socketserver.TCPServer(("127.0.0.1", 0), helper_srv.CodeInterpreterRequestHandler)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                # 1. Unauthenticated POST /execute -> 401
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("POST", "/execute", body=b'{"instruction":"print(1)"}', headers={"Content-Type": "application/json"})
                resp1 = conn.getresponse()
                resp1.read()
                self.assertEqual(resp1.status, 401)
                conn.close()

                # 2. Browser Origin header -> 403 even with valid token
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST",
                    "/execute",
                    body=b'{"instruction":"print(1)"}',
                    headers={
                        "Content-Type": "application/json",
                        "Origin": "https://malicious.site",
                        "Authorization": f"Bearer {helper_srv._SESSION_TOKEN}",
                    },
                )
                resp2 = conn.getresponse()
                resp2.read()
                self.assertEqual(resp2.status, 403)
                conn.close()

                # 3. DNS rebinding Host header -> 403
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.putrequest("POST", "/execute", skip_host=True)
                conn.putheader("Host", "rebind-attacker.example")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Authorization", f"Bearer {helper_srv._SESSION_TOKEN}")
                conn.putheader("Content-Length", "25")
                conn.endheaders(b'{"instruction":"print(1)"}')
                resp3 = conn.getresponse()
                resp3.read()
                self.assertEqual(resp3.status, 403)
                conn.close()

                # 4. text/plain Content-Type -> 415
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST",
                    "/execute",
                    body=b'{"instruction":"print(1)"}',
                    headers={
                        "Content-Type": "text/plain",
                        "Authorization": f"Bearer {helper_srv._SESSION_TOKEN}",
                    },
                )
                resp4 = conn.getresponse()
                resp4.read()
                self.assertEqual(resp4.status, 415)
                conn.close()

                # 5. Authenticated GET /status -> 200
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "GET",
                    "/status",
                    headers={"Authorization": f"Bearer {helper_srv._SESSION_TOKEN}"},
                )
                resp5 = conn.getresponse()
                body5 = json.loads(resp5.read().decode("utf-8"))
                self.assertEqual(resp5.status, 200)
                self.assertTrue(body5.get("authenticated"))
                conn.close()
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_05_dockerfile_runs_as_non_root_with_public_demo_lock(self):
        dockerfile_path = os.path.join(REPO_ROOT, "Dockerfile")
        with open(dockerfile_path, encoding="utf-8") as df:
            content = df.read()
        self.assertIn("useradd -m -u 1000", content)
        self.assertIn("USER slmuser", content)
        self.assertIn("SLM_PUBLIC_DEMO=1", content)


if __name__ == "__main__":
    unittest.main()
