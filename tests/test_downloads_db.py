import os
import sqlite3
import tempfile
import unittest

from slm_harness.telemetry.downloads_db import (
    _connect_db,
    _merge_external_sqlite_db_locked,
    _recompute_summary_locked,
    create_clean_sqlite_backup_bytes,
    ensure_downloads_db_initialized,
    export_github_daily_clones_from_db,
    get_dashboard_snapshot_from_db,
    get_website_installer_stats_from_db,
    ingest_traffic_history_dict_into_db,
    record_ide_plugin_download_in_db,
    record_installer_download_in_db,
)


class TestDownloadsSQLiteDB(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "downloads_telemetry.db")
        self._old_db_env = os.environ.get("SLM_DOWNLOADS_DB_PATH")
        self._old_offline = os.environ.get("SLM_OFFLINE")
        self._old_empty = os.environ.get("SLM_EMPTY_TEST_DB")
        os.environ["SLM_DOWNLOADS_DB_PATH"] = self.db_path
        os.environ["SLM_OFFLINE"] = "1"
        os.environ["SLM_EMPTY_TEST_DB"] = "1"

    def tearDown(self) -> None:
        for key, old_val in (
            ("SLM_DOWNLOADS_DB_PATH", self._old_db_env),
            ("SLM_OFFLINE", self._old_offline),
            ("SLM_EMPTY_TEST_DB", self._old_empty),
        ):
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val
        self._tmpdir.cleanup()

    def _seed_13744_baseline(self) -> None:
        ensure_downloads_db_initialized(self.db_path)
        ingest_traffic_history_dict_into_db(
            {
                "pypi": {
                    "packages": [
                        {"name": "slm-orchestrator", "with_mirrors": 12684, "without_mirrors": 3348, "month": 1160, "week": 1041, "day": 958}
                    ]
                },
                "huggingface": {
                    "models": [
                        {"id": "slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF", "downloads_all_time": 707, "downloads_30d": 688, "likes": 4}
                    ]
                },
                "source_daily_clones": {
                    "src_0123456789ab": {
                        "2026-12-22": {"count": 285, "uniques": 124}
                    }
                },
                "ide_plugins": {
                    "direct_portal": 3,
                },
                "website_installers": {
                    "sessions": {
                        "prod_seed": {
                            "macos_installer": 5,
                            "windows_installer": 3,
                            "linux_installer": 2,
                            "agent_macos": 20,
                            "agent_windows": 22,
                            "agent_linux": 13,
                            "by_agent": {"orchestrator": 4, "rag": 4},
                            "by_page": {"index.html": 65},
                            "daily": {"2026-12-22": 65},
                        }
                    }
                },
            },
            db_path=self.db_path,
        )

    def test_ingest_and_read_13744_from_sqlite_db(self) -> None:
        self._seed_13744_baseline()
        snap = get_dashboard_snapshot_from_db(self.db_path)
        self.assertEqual(snap["storage_backend"], "sqlite_wal")
        self.assertEqual(snap["ecosystem_total_with_mirrors"], 13744)
        self.assertEqual(snap["pypi"]["totals"]["with_mirrors"], 12684)
        self.assertEqual(snap["huggingface"]["total_downloads"], 707)
        self.assertEqual(snap["github"]["total_downloads"], 285)
        self.assertEqual(snap["ide_plugins"]["total_downloads"], 3)
        self.assertEqual(snap["website_installers"]["total_downloads"], 65)
        self.assertEqual(snap["github"]["repos"][0]["repo"], "t00114218-stack/SLMAgents")

    def test_atomic_installer_and_plugin_increments_and_monotonic_guard(self) -> None:
        self._seed_13744_baseline()
        rev0 = get_dashboard_snapshot_from_db(self.db_path)["db_revision"]

        # 1. Record OS installer download -> 13745
        snap1 = record_installer_download_in_db(
            "windows",
            referer="https://www.slmagents.ai/",
            user_agent="Mozilla/5.0",
            db_path=self.db_path,
        )
        self.assertIsNotNone(snap1)
        assert snap1 is not None
        self.assertEqual(snap1["ecosystem_total_with_mirrors"], 13745)
        self.assertEqual(snap1["website_installers"]["windows_installer"], 4)
        self.assertEqual(snap1["website_installers"]["total_downloads"], 66)
        self.assertGreater(snap1["db_revision"], rev0)

        # 2. Continuation HTTP Range chunk and synthetic probe must NOT increment DB
        ignored_range = record_installer_download_in_db(
            "windows",
            range_header="bytes=65536-131071",
            user_agent="Mozilla/5.0",
            db_path=self.db_path,
        )
        self.assertIsNone(ignored_range)
        ignored_probe = record_installer_download_in_db(
            "macos-dmg",
            user_agent="SLMAgents-Check/1.0",
            db_path=self.db_path,
        )
        self.assertIsNone(ignored_probe)

        # 3. Record individual agent bundle -> 13746
        snap2 = record_installer_download_in_db(
            "agent-macos",
            agent="rag",
            referer="https://www.slmagents.ai/rag.html",
            user_agent="Mozilla/5.0",
            db_path=self.db_path,
        )
        assert snap2 is not None
        self.assertEqual(snap2["ecosystem_total_with_mirrors"], 13746)
        self.assertEqual(snap2["website_installers"]["by_agent"]["rag"], 5)

        # 4. Attempt to ingest a stale/lower upstream snapshot -> DB must enforce MAX and stay 13746!
        ingest_traffic_history_dict_into_db(
            {
                "pypi": {"packages": [{"name": "slm-orchestrator", "with_mirrors": 9000, "without_mirrors": 1000}]},
                "huggingface": {"models": [{"id": "slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF", "downloads_all_time": 100}]},
            },
            db_path=self.db_path,
        )
        after_stale = get_dashboard_snapshot_from_db(self.db_path)
        self.assertEqual(after_stale["ecosystem_total_with_mirrors"], 13746)

        # 5. Direct IDE plugin download -> 13747
        snap3 = record_ide_plugin_download_in_db("vscode_vsix", user_agent="Mozilla/5.0", db_path=self.db_path)
        assert snap3 is not None
        self.assertEqual(snap3["ecosystem_total_with_mirrors"], 13747)

        # Verify append-only `download_events` table recorded all 3 real downloads
        conn = sqlite3.connect(self.db_path)
        try:
            ev_cnt = conn.execute("SELECT COUNT(*) FROM download_events").fetchone()[0]
            self.assertEqual(ev_cnt, 3)
        finally:
            conn.close()

    def test_sqlite_online_backup_and_container_rebuild_restore(self) -> None:
        self._seed_13744_baseline()
        record_installer_download_in_db("macos-dmg", referer="https://www.slmagents.ai/", user_agent="Mozilla/5.0", db_path=self.db_path)
        record_installer_download_in_db("linux", referer="https://www.slmagents.ai/", user_agent="Mozilla/5.0", db_path=self.db_path)
        self.assertEqual(get_dashboard_snapshot_from_db(self.db_path)["ecosystem_total_with_mirrors"], 13746)

        # Take online SQLite backup bytes (exact mechanism uploaded to slmagents/slm-website-telemetry)
        backup_bytes = create_clean_sqlite_backup_bytes(self.db_path)
        backup_file = os.path.join(self._tmpdir.name, "cloud_downloads_telemetry.db")
        with open(backup_file, "wb") as bf:
            bf.write(backup_bytes)

        # Simulate container wipe: brand-new empty DB on new instance
        rebuilt_db = os.path.join(self._tmpdir.name, "rebuilt_container.db")
        ensure_downloads_db_initialized(rebuilt_db)
        conn = _connect_db(rebuilt_db)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            _merge_external_sqlite_db_locked(conn, backup_file, "2026-12-22T22:00:00Z")
            _recompute_summary_locked(conn, now_iso="2026-12-22T22:00:00Z")
            conn.execute("COMMIT;")
        finally:
            conn.close()

        restored = get_dashboard_snapshot_from_db(rebuilt_db)
        self.assertEqual(restored["ecosystem_total_with_mirrors"], 13746)
        web = get_website_installer_stats_from_db(rebuilt_db)
        self.assertEqual(web["total_downloads"], 67)
        self.assertEqual(web["macos_installer"], 6)
        self.assertEqual(web["linux_installer"], 3)
        clones = export_github_daily_clones_from_db(rebuilt_db)
        self.assertEqual(clones["src_0123456789ab"]["2026-12-22"]["count"], 285)


if __name__ == "__main__":
    unittest.main()
