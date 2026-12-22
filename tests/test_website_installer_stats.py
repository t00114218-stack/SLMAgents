import os
import tempfile
import unittest

from slm_harness.telemetry.website_installer_stats import (
    classify_installer_target,
    collect_website_installer_download_stats,
    normalize_referer_page,
    record_website_installer_download,
    should_count_download_request,
)


class TestWebsiteInstallerStats(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.stats_file = os.path.join(self._tmpdir.name, "website_downloads.json")
        self._old_env = os.environ.get("SLM_WEBSITE_DOWNLOADS_FILE")
        os.environ["SLM_WEBSITE_DOWNLOADS_FILE"] = self.stats_file

    def tearDown(self) -> None:
        if self._old_env is None:
            os.environ.pop("SLM_WEBSITE_DOWNLOADS_FILE", None)
        else:
            os.environ["SLM_WEBSITE_DOWNLOADS_FILE"] = self._old_env
        self._tmpdir.cleanup()

    def test_range_and_probe_deduplication(self) -> None:
        self.assertTrue(should_count_download_request("", "Mozilla/5.0"))
        self.assertTrue(should_count_download_request("bytes=0-", "Mozilla/5.0"))
        self.assertTrue(should_count_download_request("bytes=0-1048575", "Mozilla/5.0"))
        # Continuation chunks and tiny 64B probes must not increment counter
        self.assertFalse(should_count_download_request("bytes=1048576-2097151", "Mozilla/5.0"))
        self.assertFalse(should_count_download_request("bytes=0-63", "Mozilla/5.0"))
        self.assertFalse(should_count_download_request("", "SLMAgents-Check"))
        self.assertFalse(should_count_download_request("", "SLMAgents-Daily-Downloads-Tracker/2.1"))

    def test_record_os_and_agent_downloads_with_page_attribution(self) -> None:
        self.assertEqual(classify_installer_target("macos-dmg"), "macos_installer")
        self.assertEqual(classify_installer_target("windows"), "windows_installer")
        self.assertEqual(classify_installer_target("linux"), "linux_installer")
        self.assertEqual(classify_installer_target("agent-macos", agent="rag"), "agent_macos")
        self.assertEqual(normalize_referer_page("https://www.slmagents.ai/"), "index.html")
        self.assertEqual(normalize_referer_page("https://www.slmagents.ai/rag.html?x=1"), "rag.html")

        record_website_installer_download("macos-dmg", referer="https://www.slmagents.ai/", user_agent="Mozilla/5.0")
        record_website_installer_download("windows", referer="https://www.slmagents.ai/index.html", user_agent="Mozilla/5.0")
        record_website_installer_download("linux", referer="https://www.slmagents.ai/cli.html", user_agent="Mozilla/5.0")
        record_website_installer_download("agent-macos", agent="rag", referer="https://www.slmagents.ai/rag.html", user_agent="Mozilla/5.0")
        record_website_installer_download("agent-windows", agent="sql", referer="https://www.slmagents.ai/sql.html", user_agent="Mozilla/5.0")
        # Continuation chunk should be ignored
        record_website_installer_download("windows", referer="https://www.slmagents.ai/", range_header="bytes=65536-131071", user_agent="Mozilla/5.0")

        stats = collect_website_installer_download_stats(include_local=True, fetch_remote_portal=False)
        self.assertEqual(stats["macos_installer"], 1)
        self.assertEqual(stats["windows_installer"], 1)
        self.assertEqual(stats["linux_installer"], 1)
        self.assertEqual(stats["agent_installers"], 2)
        self.assertEqual(stats["agent_macos"], 1)
        self.assertEqual(stats["agent_windows"], 1)
        self.assertEqual(stats["total_downloads"], 5)
        self.assertEqual(stats["downloads_24h"], 5)
        self.assertEqual(stats["by_agent"], {"rag": 1, "sql": 1})
        self.assertEqual(stats["by_page"]["index.html"], 2)
        self.assertEqual(stats["by_page"]["rag.html"], 1)

    def test_lossless_merge_across_container_restarts(self) -> None:
        # Container A records 3 downloads and gets persisted into traffic_history.json
        record_website_installer_download("macos-dmg", referer="https://www.slmagents.ai/", user_agent="Mozilla/5.0")
        record_website_installer_download("windows", referer="https://www.slmagents.ai/", user_agent="Mozilla/5.0")
        record_website_installer_download("agent-linux", agent="orchestrator", referer="https://www.slmagents.ai/orchestrator.html", user_agent="Mozilla/5.0")
        persisted_snapshot = collect_website_installer_download_stats(include_local=True, fetch_remote_portal=False)
        self.assertEqual(persisted_snapshot["total_downloads"], 3)

        # Idempotent re-merge with same container instance_id must stay 3 (never 6)
        remerged = collect_website_installer_download_stats(prev_stats=persisted_snapshot, include_local=True, fetch_remote_portal=False)
        self.assertEqual(remerged["total_downloads"], 3)

        # Simulate container rebuild on Hugging Face Spaces (local disk wiped -> brand-new instance_id)
        os.remove(self.stats_file)
        after_restart_zero = collect_website_installer_download_stats(prev_stats=persisted_snapshot, include_local=True, fetch_remote_portal=False)
        self.assertEqual(after_restart_zero["total_downloads"], 3)

        # First download after container rebuild must immediately advance 3 -> 4!
        record_website_installer_download("linux", referer="https://www.slmagents.ai/", user_agent="Mozilla/5.0")
        after_new_dl = collect_website_installer_download_stats(prev_stats=persisted_snapshot, include_local=True, fetch_remote_portal=False)
        self.assertEqual(after_new_dl["total_downloads"], 4)
        self.assertEqual(after_new_dl["linux_installer"], 1)
        self.assertEqual(after_new_dl["macos_installer"], 1)

    def test_realtime_sse_pub_sub_broadcast(self) -> None:
        from slm_harness.telemetry.realtime_sync import (
            broadcast_downloads_snapshot,
            subscribe_downloads,
            unsubscribe_downloads,
        )

        os.environ["SLM_OFFLINE"] = "1"
        sub_q = subscribe_downloads()
        try:
            record_website_installer_download("windows", referer="https://www.slmagents.ai/", user_agent="Mozilla/5.0")
            stats = collect_website_installer_download_stats(include_local=True, fetch_remote_portal=False)
            payload = {"ecosystem_total_with_mirrors": 13741 + stats["total_downloads"], "website_installers": stats}
            broadcast_downloads_snapshot(payload)
            received = sub_q.get(timeout=1.0)
            self.assertEqual(received["ecosystem_total_with_mirrors"], 13742)
            self.assertEqual(received["website_installers"]["windows_installer"], 1)
        finally:
            unsubscribe_downloads(sub_q)
            os.environ.pop("SLM_OFFLINE", None)


if __name__ == "__main__":
    unittest.main()
