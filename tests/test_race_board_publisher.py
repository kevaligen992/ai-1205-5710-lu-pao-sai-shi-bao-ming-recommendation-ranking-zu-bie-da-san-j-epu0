"""Tests for the race_board_publisher: cutoff drop, reschedule ordering, snapshots, prefix."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from marathon_race_rank.lottery_cutoff_decay import (
    RegistrationWindowInput,
    WindowStatus,
)
from marathon_race_rank.pipeline import (
    MarathonRankingPipeline,
    candidate_from_dict,
    runner_from_dict,
)
from marathon_race_rank.race_board_publisher import (
    RescheduleRequest,
    RescheduleStatus,
)


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _load_board_fixture() -> dict:
    import json

    return json.loads((SAMPLE_DIR / "race_board_reschedule.json").read_text(encoding="utf-8"))


def _build_pipeline(tmp: Path) -> tuple[MarathonRankingPipeline, dict]:
    payload = _load_board_fixture()
    pipe = MarathonRankingPipeline(db_path=tmp / "board.sqlite3")
    return pipe, payload


def _race_inputs(payload: dict):
    runner = runner_from_dict(payload["runner"])
    candidates = [candidate_from_dict(c) for c in payload["candidates"]]
    return runner, candidates


class TestRaceBoardPublisher(unittest.TestCase):
    def test_same_batch_ranks_compared_before_and_after_cutoff(self) -> None:
        """The identical candidate batch is ranked on both boards; a cutoff race drops out."""
        with tempfile.TemporaryDirectory() as tmp:
            pipe, payload = _build_pipeline(Path(tmp))
            runner, candidates = _race_inputs(payload)

            before = pipe.publish_race_board(runner, candidates, payload["before_now_utc"], top_k=6)
            after = pipe.publish_race_board(runner, candidates, payload["after_now_utc"], top_k=6)

            before_ids = {e["race_id"] for e in before["full_slate"]}
            after_ids = {e["race_id"] for e in after["full_slate"]}
            candidate_ids = {c.race_id for c in candidates}
            # Both boards freeze the identical candidate batch into their snapshots.
            before_snap = pipe.board_service.get_snapshot(before["snapshot_id"])
            after_snap = pipe.board_service.get_snapshot(after["snapshot_id"])
            self.assertEqual({w["race_id"] for w in before_snap["windows"]}, candidate_ids)
            self.assertEqual({w["race_id"] for w in after_snap["windows"]}, candidate_ids)
            # board-full-a closes exactly at 2026-04-11T10:00Z: present before, dropped after.
            self.assertIn("board-full-a", before_ids)
            self.assertNotIn("board-full-a", after_ids)
            self.assertIn("board-full-a", after["dropped_closed_race_ids"])

    def test_cutoff_at_exact_close_is_dropped_even_within_same_minute(self) -> None:
        """A race whose reg_close equals now is CLOSED even if an OPEN result was cached seconds earlier."""
        with tempfile.TemporaryDirectory() as tmp:
            pipe, payload = _build_pipeline(Path(tmp))
            window = RegistrationWindowInput(
                race_id="board-full-a",
                reg_open_utc="2026-04-01T00:00:00Z",
                reg_close_utc="2026-04-11T10:00:00Z",
            )

            # First evaluation earlier inside the same minute caches an OPEN result.
            early = pipe.cutoff_service.score_cutoffs([window], now_utc="2026-04-11T09:59:30Z")[0]
            self.assertEqual(early.window_status, WindowStatus.OPEN)

            at_close = pipe.cutoff_service.score_cutoffs([window], now_utc="2026-04-11T10:00:00Z")[0]
            self.assertEqual(at_close.window_status, WindowStatus.CLOSED_CUTOFF)
            self.assertFalse(at_close.cache_hit)

    def test_late_old_reschedule_cannot_overwrite_newer_registration_time(self) -> None:
        """A lower/equal revision arriving late is rejected and never changes the window."""
        with tempfile.TemporaryDirectory() as tmp:
            pipe, payload = _build_pipeline(Path(tmp))
            runner, candidates = _race_inputs(payload)
            for raw in payload["reschedules"]:
                receipt = pipe.admit_race_reschedule(
                    RescheduleRequest(
                        race_id=raw["race_id"],
                        revision=raw["revision"],
                        new_reg_open_utc=raw["new_reg_open_utc"],
                        new_reg_close_utc=raw["new_reg_close_utc"],
                        effective_at_utc=raw["effective_at_utc"],
                        reason=raw.get("reason", ""),
                    )
                )
                if raw["race_id"] == "board-half-b" and raw["revision"] == 1:
                    self.assertEqual(receipt["status"], RescheduleStatus.STALE_REJECTED)
                    self.assertEqual(receipt["applied_revision"], 2)

            after = pipe.publish_race_board(runner, candidates, payload["after_now_utc"], top_k=6)
            half_b = next(e for e in after["full_slate"] if e["race_id"] == "board-half-b")
            # The winning window must be revision 2 (close 04-25), not the stale rev 1 (04-15).
            self.assertEqual(half_b["source_revision"], 2)
            snapshot = pipe.board_service.get_snapshot(after["snapshot_id"])
            frozen_b = next(w for w in snapshot["windows"] if w["race_id"] == "board-half-b")
            self.assertEqual(frozen_b["reg_close_utc"], "2026-04-25T12:00:00Z")
            self.assertEqual(frozen_b["source_revision"], 2)

    def test_pending_reschedule_makes_race_unsettled_and_holds_later_ranks(self) -> None:
        """The publishable prefix stops at the first unsettled race; later settled ranks are held."""
        with tempfile.TemporaryDirectory() as tmp:
            pipe, payload = _build_pipeline(Path(tmp))
            runner, candidates = _race_inputs(payload)
            for raw in payload["reschedules"]:
                pipe.admit_race_reschedule(
                    RescheduleRequest(
                        race_id=raw["race_id"],
                        revision=raw["revision"],
                        new_reg_open_utc=raw["new_reg_open_utc"],
                        new_reg_close_utc=raw["new_reg_close_utc"],
                        effective_at_utc=raw["effective_at_utc"],
                        reason=raw.get("reason", ""),
                    )
                )
            before = pipe.publish_race_board(runner, candidates, payload["before_now_utc"], top_k=6)
            prefix_ids = [e["race_id"] for e in before["publishable_prefix"]]
            # First three ranks are settled; rank 4 (half-b) has a pending reschedule.
            self.assertEqual(prefix_ids, ["board-full-a", "board-full-e", "board-half-f"])
            held = {e["race_id"]: e for e in before["full_slate"] if not e["publishable"]}
            self.assertIn("board-trail-d", held)  # settled but behind an unsettled rank
            self.assertEqual(held["board-trail-d"]["hold_reason"], "PENDING_RESCHEDULE_AHEAD")
            # Settled-only board is a concrete safe alternative the system can release in full.
            self.assertTrue(all(e["settled"] for e in before["settled_slate"]))

    def test_board_and_ordering_records_share_one_snapshot_batch(self) -> None:
        """Every board rank traces to a frozen snapshot row with the same registration times."""
        with tempfile.TemporaryDirectory() as tmp:
            pipe, payload = _build_pipeline(Path(tmp))
            runner, candidates = _race_inputs(payload)
            board = pipe.publish_race_board(runner, candidates, payload["before_now_utc"], top_k=6)
            snapshot = pipe.board_service.get_snapshot(board["snapshot_id"])
            self.assertEqual(snapshot["header"]["board_id"], board["board_id"])
            snap_race_ids = {w["race_id"] for w in snapshot["windows"]}
            for entry in board["full_slate"]:
                self.assertIn(entry["race_id"], snap_race_ids)
            # A second board gets its own immutable snapshot; the first is unchanged.
            first_close = {
                w["race_id"]: w["reg_close_utc"] for w in snapshot["windows"]
            }
            pipe.publish_race_board(runner, candidates, payload["after_now_utc"], top_k=6)
            snapshot_again = pipe.board_service.get_snapshot(board["snapshot_id"])
            self.assertEqual(
                first_close, {w["race_id"]: w["reg_close_utc"] for w in snapshot_again["windows"]}
            )

    def test_concurrent_reschedule_against_board_keeps_one_consistent_batch(self) -> None:
        """A reschedule committed during publication cannot split a board across two time batches."""
        with tempfile.TemporaryDirectory() as tmp:
            pipe, payload = _build_pipeline(Path(tmp))
            runner, candidates = _race_inputs(payload)
            errors: list[Exception] = []

            def publish_repeatedly() -> None:
                try:
                    for i in range(25):
                        out = pipe.publish_race_board(
                            runner, candidates, payload["before_now_utc"], top_k=6
                        )
                        snap = pipe.board_service.get_snapshot(out["snapshot_id"])
                        frozen = {w["race_id"]: w for w in snap["windows"]}
                        for entry in out["full_slate"]:
                            row = frozen[entry["race_id"]]
                            self.assertEqual(entry["source_revision"], row["source_revision"])
                            self.assertEqual(entry["settled"], bool(row["settled"]))
                except Exception as exc:  # pragma: no cover - surfaced via assertion
                    errors.append(exc)

            def reschedule_repeatedly() -> None:
                try:
                    for i in range(25):
                        pipe.admit_race_reschedule(
                            RescheduleRequest(
                                race_id="board-half-b",
                                revision=100 + i,
                                new_reg_open_utc="2026-04-01T00:00:00Z",
                                new_reg_close_utc=f"2026-05-{1 + (i % 28):02d}T00:00:00Z",
                                effective_at_utc="2026-05-01T00:00:00Z",
                            )
                        )
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            t1 = threading.Thread(target=publish_repeatedly)
            t2 = threading.Thread(target=reschedule_repeatedly)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            self.assertEqual(errors, [])

    def test_effective_reschedule_changes_urgency_and_rank_after_it_takes_effect(self) -> None:
        """Once a reschedule becomes effective, the board reflects the new window revision."""
        with tempfile.TemporaryDirectory() as tmp:
            pipe, payload = _build_pipeline(Path(tmp))
            runner, candidates = _race_inputs(payload)
            before = pipe.publish_race_board(runner, candidates, payload["before_now_utc"], top_k=6)
            for raw in payload["reschedules"]:
                pipe.admit_race_reschedule(
                    RescheduleRequest(
                        race_id=raw["race_id"],
                        revision=raw["revision"],
                        new_reg_open_utc=raw["new_reg_open_utc"],
                        new_reg_close_utc=raw["new_reg_close_utc"],
                        effective_at_utc=raw["effective_at_utc"],
                        reason=raw.get("reason", ""),
                    )
                )
            after = pipe.publish_race_board(runner, candidates, payload["after_now_utc"], top_k=6)
            half_b_before = next(e for e in before["full_slate"] if e["race_id"] == "board-half-b")
            half_b_after = next(e for e in after["full_slate"] if e["race_id"] == "board-half-b")
            self.assertEqual(half_b_before["source_revision"], 0)
            self.assertEqual(half_b_after["source_revision"], 2)
            self.assertTrue(half_b_after["settled"])


if __name__ == "__main__":
    unittest.main()
