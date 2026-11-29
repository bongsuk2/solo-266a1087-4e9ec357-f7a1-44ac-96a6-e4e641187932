"""End-to-end checks for the WAL reclamation console.

Run with:  python -m unittest discover -s tests -v
Requires Flask (requirements.txt).
"""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
import threading
import time
import unittest

from walreclaim.app import create_app
from walreclaim.db import MigrationCancelled, MigrationError, Store


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "w.sqlite")
        self.export_dir = os.path.join(self.tmp.name, "exports")

    def make_store(self, **kwargs) -> Store:
        store = Store(self.db_path, self.export_dir, **kwargs)
        self.addCleanup(store.close)
        store.initialise()
        store.seed_demo_data(120)
        return store

    def make_client(self, store: Store):
        app = create_app(store)
        app.config.update(TESTING=True)
        return app.test_client()

    def open_report(self, client, scope: str = "all") -> str:
        response = client.post("/reports", data={"scope": scope})
        self.assertEqual(response.status_code, 302)
        m = re.search(r"/report/([0-9a-f]{32})", response.headers["Location"])
        self.assertIsNotNone(m)
        return m.group(1)


class TestReadings(Base):
    def test_record_and_correct(self):
        store = self.make_store()
        client = self.make_client(store)

        response = client.post(
            "/readings",
            data={
                "equipment_id": "1",
                "value": "42.5",
                "unit": "bar",
                "taken_at": "2026-11-29T10:00",
                "note": "巡检",
                "recorded_by": "E01",
            },
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn("读数已录入", body)
        self.assertIn("42.5 bar", body)
        self.assertIn("2026-11-29T10:00:00Z", body)

        reading = store.get_reading(1)
        self.assertIsNotNone(reading)

        response = client.post(
            "/readings/1/correct",
            data={
                "value": "77.7",
                "unit": "bar",
                "taken_at": "2026-11-29T09:00",
                "note": "传感器漂移补正",
            },
            follow_redirects=True,
        )
        self.assertIn("已补正", response.get_data(as_text=True))
        corrected = store.get_reading(1)
        self.assertEqual(corrected["value"], 77.7)
        self.assertEqual(corrected["taken_at"], "2026-11-29T09:00:00Z")
        self.assertIsNotNone(corrected["corrected_at"])

    def test_invalid_reading_is_rejected(self):
        store = self.make_store()
        client = self.make_client(store)
        response = client.post(
            "/readings",
            data={
                "equipment_id": "1",
                "value": "not-a-number",
                "unit": "bar",
                "taken_at": "2026-11-29T10:00",
            },
            follow_redirects=True,
        )
        self.assertIn("录入失败", response.get_data(as_text=True))
        # Demo data has 120 readings; the rejected insert must add none.
        conn = sqlite3.connect(self.db_path)
        try:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM readings").fetchone()[0], 120
            )
        finally:
            conn.close()

    def test_correct_missing_reading_404s(self):
        client = self.make_client(self.make_store())
        self.assertEqual(client.get("/readings/999999/correct").status_code, 404)
        self.assertEqual(client.post("/readings/999999/correct", data={}).status_code, 404)


class TestPaging(Base):
    def test_pages_are_stable_and_bounded(self):
        store = self.make_store()
        client = self.make_client(store)
        token = self.open_report(client)

        first = client.get(f"/report/{token}?page=1")
        self.assertEqual(first.status_code, 200)
        body = first.get_data(as_text=True)
        self.assertIn("共 120 行", body)
        self.assertIn("第 1 / 6 页", body)

        last = client.get(f"/report/{token}?page=6").get_data(as_text=True)
        self.assertIn("第 6 / 6 页", last)
        beyond = client.get(f"/report/{token}?page=99").get_data(as_text=True)
        self.assertIn("第 6 / 6 页", beyond)

    def test_report_of_unknown_equipment_is_rejected(self):
        store = self.make_store()
        client = self.make_client(store)
        response = client.post(
            "/reports", data={"scope": "eq:99999"}, follow_redirects=True
        )
        self.assertIn("无法打开报表", response.get_data(as_text=True))

    def test_unknown_token(self):
        client = self.make_client(self.make_store())
        self.assertEqual(client.get("/report/" + "0" * 32).status_code, 404)
        self.assertEqual(client.get("/report/nope").status_code, 404)


class TestWalPinning(Base):
    def test_open_report_pins_wal_and_migration_releases_it(self):
        store = self.make_store()
        session = store.open_report("all")
        for i in range(80):
            store.add_reading(
                equipment_id=1,
                value=i,
                unit="bar",
                taken_at="2026-11-29T02:00:00Z",
                note="",
                recorded_by="op",
            )
        self.assertGreater(store.wal_state()["wal_bytes"], 0)
        busy = store.checkpoint_truncate()
        self.assertTrue(busy["busy"])
        self.assertFalse(busy["truncated"])

        path = session.migrate()
        self.assertTrue(os.path.isfile(path))
        self.assertFalse(session.in_tx)
        # No other reader: truncate must now succeed immediately.
        freed = store.checkpoint_truncate()
        self.assertFalse(freed["busy"])
        self.assertTrue(freed["truncated"])
        self.assertEqual(store.wal_state()["wal_bytes"], 0)

    def test_busy_checkpoint_is_retryable(self):
        store = self.make_store()
        blocked = store.open_report("all")
        moving = store.open_report("all")
        for i in range(40):
            store.add_reading(
                equipment_id=1,
                value=i,
                unit="bar",
                taken_at="2026-11-29T03:00:00Z",
                note="",
                recorded_by="op",
            )
        moving.migrate()
        self.assertFalse(store.checkpoint_truncate()["truncated"])
        store.drop_session(blocked.token)
        self.assertTrue(store.checkpoint_truncate()["truncated"])

    def test_report_gone_after_close(self):
        store = self.make_store()
        client = self.make_client(store)
        token = self.open_report(client)
        client.post(f"/report/{token}/close")
        self.assertEqual(client.get(f"/report/{token}").status_code, 404)


class TestMigrationBehaviour(Base):
    def test_report_keeps_original_snapshot_after_migration(self):
        store = self.make_store()
        client = self.make_client(store)
        token = self.open_report(client)
        opened = client.get(f"/report/{token}?page=1").get_data(as_text=True)

        # New readings and corrections after the report was opened.
        for i in range(30):
            store.add_reading(
                equipment_id=2,
                value=100 + i,
                unit="bar",
                taken_at="2026-11-29T04:00:00Z",
                note="post-open",
                recorded_by="op",
            )
        store.correct_reading(
            reading_id=1, value=1.23, unit="bar", taken_at=None, note="corrected"
        )

        response = client.post(f"/report/{token}/migrate", follow_redirects=False)
        self.assertEqual(response.status_code, 302)
        self.assertIn("checkpoint=ok", response.headers["Location"])

        after = client.get(f"/report/{token}?page=1")
        self.assertEqual(after.status_code, 200)
        body = after.get_data(as_text=True)
        self.assertIn("读快照已迁出", body)
        self.assertIn("共 120 行", body)  # not 150
        # Corrected value must not show up in the migrated snapshot.
        self.assertNotIn("1.23", body)

        # Pages that were never fetched before the migration still work and
        # still reflect the original snapshot.
        late = client.get(f"/report/{token}?page=6")
        self.assertEqual(late.status_code, 200)
        self.assertIn("第 6 / 6 页", late.get_data(as_text=True))

        # The URL survives a full app restart: restored from the snapshot file.
        fresh = self.make_client(Store(self.db_path, self.export_dir))
        restored = fresh.get(f"/report/{token}?page=2")
        self.assertEqual(restored.status_code, 200)
        self.assertIn("读快照已迁出", restored.get_data(as_text=True))

    def test_paging_and_writes_work_while_migrating(self):
        store = self.make_store(batch_size=10, batch_delay=0.01)
        client = self.make_client(store)
        token = self.open_report(client)

        errors: list[BaseException] = []

        def migrate():
            try:
                client.post(f"/report/{token}/migrate")
            except BaseException as exc:  # pragma: no cover - diagnostic
                errors.append(exc)

        worker = threading.Thread(target=migrate)
        worker.start()
        # Interleave page views and a write with the migration.
        for page_no in (2, 3, 4, 5):
            response = client.get(f"/report/{token}?page={page_no}")
            self.assertEqual(response.status_code, 200)
        add = client.post(
            "/readings",
            data={
                "equipment_id": "3",
                "value": "66.6",
                "unit": "bar",
                "taken_at": "2026-11-29T05:00",
                "recorded_by": "op",
            },
            follow_redirects=True,
        )
        self.assertIn("读数已录入", add.get_data(as_text=True))
        worker.join(timeout=10)
        self.assertFalse(errors)
        self.assertIn("读快照已迁出", client.get(f"/report/{token}").get_data(as_text=True))

    def test_failed_migration_keeps_original_read_transaction(self):
        store = self.make_store(simulate_export_failure=True)
        client = self.make_client(store)
        token = self.open_report(client)
        before = client.get(f"/report/{token}?page=1").get_data(as_text=True)

        response = client.post(f"/report/{token}/migrate", follow_redirects=True)
        body = response.get_data(as_text=True)
        self.assertIn("迁出失败", body)
        self.assertIn("继续使用原读事务", body)
        self.assertIn("上次迁出未完成", body)
        session = store.get_session(token)
        self.assertTrue(session.in_tx)
        self.assertIsNone(session.snapshot_path)
        # No partial file left behind.
        self.assertEqual(
            [n for n in os.listdir(self.export_dir) if n.endswith(".sqlite")], []
        )
        # Paging and writes still work on the original transaction.
        self.assertEqual(client.get(f"/report/{token}?page=2").status_code, 200)
        add = client.post(
            "/readings",
            data={
                "equipment_id": "1",
                "value": "9.9",
                "unit": "bar",
                "taken_at": "2026-11-29T06:00",
            },
            follow_redirects=True,
        )
        self.assertIn("读数已录入", add.get_data(as_text=True))
        self.assertIn("共 120 行", before)
        # Still pinned, so truncation is still blocked.
        self.assertFalse(store.checkpoint_truncate()["truncated"])

    def test_double_migration_is_refused(self):
        store = self.make_store()
        session = store.open_report("all")
        session.migrate()
        with self.assertRaises(MigrationError):
            session.migrate()


class TestCloseMigrationRace(Base):
    """Closing a report while its snapshot is being migrated."""

    def _start_slow_migration(self, client, token):
        """Run a migration on a worker thread and wait until it is mid-copy."""
        store = client.application.config["STORE"]
        session = store.get_session(token)
        result: dict = {}

        def run():
            try:
                result["path"] = session.migrate()
            except BaseException as exc:  # pragma: no cover - diagnostic
                result["error"] = exc

        worker = threading.Thread(target=run)
        worker.start()
        deadline = time.time() + 10
        while time.time() < deadline:
            if session.migrating:
                break
            time.sleep(0.005)
        self.assertTrue(session.migrating, "migration did not start")
        return worker, result

    def _snapshot_files(self):
        return sorted(
            n for n in os.listdir(self.export_dir) if n.endswith(".sqlite")
        )

    def test_close_while_migrating_publishes_nothing(self):
        store = self.make_store(batch_size=5, batch_delay=0.05)
        client = self.make_client(store)
        token = self.open_report(client)
        worker, result = self._start_slow_migration(client, token)

        close = client.post(f"/report/{token}/close", follow_redirects=True)
        self.assertIn("原链接已失效", close.get_data(as_text=True))
        # The close releases the read transaction immediately, without
        # waiting for the whole snapshot copy to finish.
        self.assertEqual(store.open_pin_count(), 0)
        self.assertNotIn(token, [s["token"] for s in store.live_sessions()])

        worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        self.assertIsInstance(result.get("error"), MigrationCancelled)
        # Nothing was published: no downloadable file, no restorable link.
        self.assertEqual(self._snapshot_files(), [])
        self.assertEqual(client.get(f"/report/{token}").status_code, 404)
        self.assertEqual(client.get(f"/report/{token}/snapshot").status_code, 404)

        # A restart must not bring the link back either.
        fresh = self.make_client(Store(self.db_path, self.export_dir))
        self.assertEqual(fresh.get(f"/report/{token}").status_code, 404)
        self.assertEqual(fresh.get(f"/report/{token}/snapshot").status_code, 404)
        self.assertIn("没有对应的打开会话", fresh.get(f"/report/{token}").get_data(as_text=True))

    def test_close_after_publish_keeps_link_and_hides_from_list(self):
        store = self.make_store()
        client = self.make_client(store)
        token = self.open_report(client)
        response = client.post(f"/report/{token}/migrate", follow_redirects=False)
        self.assertEqual(response.status_code, 302)

        close = client.post(f"/report/{token}/close", follow_redirects=True)
        self.assertIn("已从值班列表移除", close.get_data(as_text=True))
        self.assertIn("仍在原链接可访问", close.get_data(as_text=True))

        # Off the watch list ...
        self.assertNotIn(token, [s["token"] for s in store.live_sessions()])
        # ... but the link keeps paging and downloading.
        page = client.get(f"/report/{token}?page=2")
        self.assertEqual(page.status_code, 200)
        self.assertIn("第 2 / 6 页", page.get_data(as_text=True))
        page.close()
        download = client.get(f"/report/{token}/snapshot")
        self.assertEqual(download.status_code, 200)
        download.close()

        # Visiting the link or downloading must not re-list the report.
        self.assertNotIn(token, [s["token"] for s in store.live_sessions()])
        self.assertNotIn(
            token,
            [s["token"] for s in store.live_sessions() if s["migrated"]],
        )
        index = client.get("/").get_data(as_text=True)
        self.assertNotIn("关闭报表", index)

    def test_migrate_during_race_reports_cancellation_not_failure(self):
        store = self.make_store(batch_size=5, batch_delay=0.05)
        client = self.make_client(store)
        token = self.open_report(client)
        worker, result = self._start_slow_migration(client, token)
        store.drop_session(token)
        worker.join(timeout=10)
        self.assertIsInstance(result.get("error"), MigrationCancelled)
        self.assertEqual(self._snapshot_files(), [])

        # A second migrate on the dead link is rejected as closed, not as a
        # failure that leaves a usable read transaction.
        response = client.post(f"/report/{token}/migrate", follow_redirects=True)
        self.assertIn("已关闭", response.get_data(as_text=True))

    def test_close_releases_tx_before_snapshot_finishes(self):
        store = self.make_store(batch_size=5, batch_delay=0.05)
        client = self.make_client(store)
        token = self.open_report(client)
        for i in range(30):
            store.add_reading(
                equipment_id=1,
                value=i,
                unit="bar",
                taken_at="2026-11-29T10:00:00Z",
                note="",
                recorded_by="op",
            )
        worker, result = self._start_slow_migration(client, token)
        mid = store.checkpoint_truncate()
        self.assertTrue(mid["busy"])
        self.assertFalse(mid["truncated"])
        store.drop_session(token)
        # The pinned transaction is gone right away; truncation succeeds.
        self.assertTrue(store.checkpoint_truncate()["truncated"])
        worker.join(timeout=10)
        self.assertIsInstance(result.get("error"), MigrationCancelled)
        self.assertEqual(self._snapshot_files(), [])

    def test_paging_and_writes_work_before_close_during_migration(self):
        store = self.make_store(batch_size=5, batch_delay=0.05)
        client = self.make_client(store)
        token = self.open_report(client)
        worker, result = self._start_slow_migration(client, token)

        page = client.get(f"/report/{token}?page=3")
        self.assertEqual(page.status_code, 200)
        self.assertIn("正在迁出快照", page.get_data(as_text=True))
        add = client.post(
            "/readings",
            data={
                "equipment_id": "2",
                "value": "12.5",
                "unit": "bar",
                "taken_at": "2026-11-29T11:00",
            },
            follow_redirects=True,
        )
        self.assertIn("读数已录入", add.get_data(as_text=True))
        correct = client.post(
            "/readings/1/correct",
            data={"value": "13.5"},
            follow_redirects=True,
        )
        self.assertIn("已补正", correct.get_data(as_text=True))

        worker.join(timeout=10)
        self.assertNotIn("error", result)
        self.assertTrue(os.path.isfile(result["path"]))

    def test_failed_migration_after_close_does_not_resurrect(self):
        store = self.make_store(simulate_export_failure=True)
        client = self.make_client(store)
        token = self.open_report(client)
        client.post(f"/report/{token}/close", follow_redirects=True)
        response = client.post(f"/report/{token}/migrate", follow_redirects=True)
        self.assertIn("已关闭", response.get_data(as_text=True))
        self.assertEqual(self._snapshot_files(), [])
        self.assertEqual(client.get(f"/report/{token}").status_code, 404)

    def test_restored_snapshot_link_never_reenters_watch_list(self):
        store = self.make_store()
        client = self.make_client(store)
        token = self.open_report(client)
        client.post(f"/report/{token}/migrate", follow_redirects=True)
        # Simulate a restart: a fresh store knows nothing in memory.
        fresh_store = Store(self.db_path, self.export_dir)
        self.addCleanup(fresh_store.close)
        fresh = self.make_client(fresh_store)
        self.assertIn("读快照已迁出", fresh.get(f"/report/{token}?page=1").get_data(as_text=True))
        download = fresh.get(f"/report/{token}/snapshot")
        self.assertEqual(download.status_code, 200)
        download.close()
        self.assertEqual(fresh_store.live_sessions(), [])
        self.assertEqual(fresh_store.open_pin_count(), 0)

        # Closing a restored link leaves the published snapshot in place.
        response = fresh.post(f"/report/{token}/close", follow_redirects=True)
        self.assertIn("仍在原链接可访问", response.get_data(as_text=True))
        self.assertEqual(fresh.get(f"/report/{token}?page=1").status_code, 200)


class TestMaintenancePages(Base):
    def test_checkpoint_ok_and_busy_banners(self):
        store = self.make_store()
        client = self.make_client(store)
        token = self.open_report(client)
        for i in range(40):
            store.add_reading(
                equipment_id=1,
                value=i,
                unit="bar",
                taken_at="2026-11-29T07:00:00Z",
                note="",
                recorded_by="op",
            )
        busy = client.post(
            "/maintenance/checkpoint",
            data={"next": "/maintenance"},
            follow_redirects=True,
        )
        self.assertIn("WAL 截断受阻", busy.get_data(as_text=True))
        self.assertIn("重试截断", busy.get_data(as_text=True))

        client.post(f"/report/{token}/close")
        ok = client.post(
            "/maintenance/checkpoint",
            data={"next": "/maintenance"},
            follow_redirects=True,
        )
        self.assertIn("WAL 截断成功", ok.get_data(as_text=True))

    def test_migration_shows_truncate_result_on_report(self):
        store = self.make_store()
        client = self.make_client(store)
        token = self.open_report(client)
        for i in range(40):
            store.add_reading(
                equipment_id=1,
                value=i,
                unit="bar",
                taken_at="2026-11-29T08:00:00Z",
                note="",
                recorded_by="op",
            )
        response = client.post(f"/report/{token}/migrate", follow_redirects=True)
        self.assertIn("WAL 截断成功", response.get_data(as_text=True))

        blocker = self.open_report(client)
        blocker_token = self.open_report(client)
        for i in range(40):
            store.add_reading(
                equipment_id=1,
                value=i,
                unit="bar",
                taken_at="2026-11-29T09:00:00Z",
                note="",
                recorded_by="op",
            )
        response = client.post(
            f"/report/{blocker_token}/migrate", follow_redirects=True
        )
        self.assertIn("WAL 截断受阻", response.get_data(as_text=True))
        self.assertIn("重试截断", response.get_data(as_text=True))

    def test_grow_wal_endpoint(self):
        store = self.make_store()
        client = self.make_client(store)
        before = store.wal_state()["wal_bytes"]
        response = client.post(
            "/maintenance/grow", data={"count": "50"}, follow_redirects=True
        )
        self.assertEqual(response.status_code, 200)
        self.assertGreater(store.wal_state()["wal_bytes"], before)

    def test_healthz(self):
        client = self.make_client(self.make_store())
        response = client.get("/healthz")
        self.assertEqual(response.status_code, 200)
        self.assertIn("wal_bytes", response.get_json())


if __name__ == "__main__":
    unittest.main()
