"""Bookable-race board publisher with reschedule-aware snapshots and safe prefix release."""

from __future__ import annotations

import threading
import uuid
from typing import Any, Sequence

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.distance_tier_spread import (
    DistanceTierSpreadService,
    RerankCandidateInput,
)
from marathon_race_rank.lottery_cutoff_decay import (
    LotteryCutoffService,
    RegistrationWindowInput,
    WindowStatus,
)
from marathon_race_rank.marathon_rerank_log import MarathonRerankLogService
from marathon_race_rank.organizer_cap_window import OrganizerCapService, PriorityRule
from marathon_race_rank.pace_utility_scorer import (
    PaceUtilityService,
    RaceCandidate,
    RunnerProfile,
)
from marathon_race_rank.race_board_publisher.contracts import (
    BoardEntry,
    BoardPublication,
    RescheduleReceipt,
    RescheduleRequest,
    RescheduleStatus,
)
from marathon_race_rank.runner_fatigue_guard import (
    FatigueFusionInput,
    RunnerFatigueService,
)


class RaceBoardPublisherService:
    """Publishes a bookable-race board whose ordering is pinned to one frozen time snapshot."""

    def __init__(
        self,
        store: RaceSQLiteStore,
        pace_service: PaceUtilityService,
        cutoff_service: LotteryCutoffService,
        fatigue_service: RunnerFatigueService,
        spread_service: DistanceTierSpreadService,
        cap_service: OrganizerCapService,
        log_service: MarathonRerankLogService,
    ) -> None:
        self.store = store
        self.pace_service = pace_service
        self.cutoff_service = cutoff_service
        self.fatigue_service = fatigue_service
        self.spread_service = spread_service
        self.cap_service = cap_service
        self.log_service = log_service
        # Serializes reschedule admission against board snapshot capture in this process.
        self._board_lock = threading.RLock()

    # ------------------------------------------------------------------
    # Reschedule intake
    # ------------------------------------------------------------------

    def admit_reschedule(self, request: RescheduleRequest) -> RescheduleReceipt:
        """Admit a reschedule request, rejecting stale revisions inside one transaction."""
        if request.revision < 0:
            raise ValueError("revision must be a non-negative monotonic integer")
        reschedule_id = f"rs-{uuid.uuid4().hex[:12]}"
        with self._board_lock:
            result = self.store.admit_reschedule(
                reschedule_id=reschedule_id,
                race_id=request.race_id,
                revision=request.revision,
                new_reg_open_utc=request.new_reg_open_utc,
                new_reg_close_utc=request.new_reg_close_utc,
                effective_at_utc=request.effective_at_utc,
                reason=request.reason,
            )
        return RescheduleReceipt(
            race_id=request.race_id,
            revision=request.revision,
            status=str(result["status"]),
            effective_at_utc=request.effective_at_utc,
            applied_revision=int(result["applied_revision"]),
            detail=(
                "revision not greater than applied revision; old record kept out of the window"
                if result["status"] == RescheduleStatus.STALE_REJECTED
                else "reschedule admitted as pending; applied at board time once effective"
            ),
        )

    # ------------------------------------------------------------------
    # Board publication
    # ------------------------------------------------------------------

    def publish_board(
        self,
        runner: RunnerProfile,
        candidates: Sequence[RaceCandidate],
        now_utc: str,
        top_k: int = 8,
        rules: Sequence[PriorityRule] | None = None,
    ) -> BoardPublication:
        """Freeze one batch of registration times and compute full, settled, and safe boards."""
        with self._board_lock:
            return self._publish_board_locked(runner, candidates, now_utc, top_k, rules)

    def _publish_board_locked(
        self,
        runner: RunnerProfile,
        candidates: Sequence[RaceCandidate],
        now_utc: str,
        top_k: int,
        rules: Sequence[PriorityRule] | None,
    ) -> BoardPublication:
        board_id = f"board-{uuid.uuid4().hex[:10]}"
        snapshot_id = f"snap-{uuid.uuid4().hex[:12]}"

        # Seed the organizer's original (revision 0) window only when no window exists yet,
        # so an already-applied reschedule is never silently overwritten by request payloads.
        fallback_windows: dict[str, tuple[str, str]] = {}
        for cand in candidates:
            fallback_windows[cand.race_id] = (cand.reg_open_utc, cand.reg_close_utc)
            if self.store.get_race_window(cand.race_id) is None:
                self.store.upsert_race_window(
                    cand.race_id, cand.reg_open_utc, cand.reg_close_utc, applied_revision=0
                )

        # Promote any reschedule whose effective moment has arrived before freezing.
        self.store.apply_due_reschedules(now_utc)

        # Single IMMEDIATE transaction: every ordering row below references this snapshot.
        frozen_rows = self.store.resolve_board_windows(
            race_ids=[c.race_id for c in candidates],
            fallback_windows=fallback_windows,
            now_utc=now_utc,
            snapshot_id=snapshot_id,
            board_id=board_id,
        )
        frozen_by_id = {row["race_id"]: row for row in frozen_rows}

        pace_results = self.pace_service.score_batch(runner, candidates)
        pace_by_id = {res.race_id: res for res in pace_results}
        in_dist_cands = [c for c in candidates if not pace_by_id[c.race_id].ood_rejected]

        windows = [
            RegistrationWindowInput(
                race_id=c.race_id,
                reg_open_utc=frozen_by_id[c.race_id]["reg_open_utc"],
                reg_close_utc=frozen_by_id[c.race_id]["reg_close_utc"],
            )
            for c in in_dist_cands
        ]
        cutoff_results = self.cutoff_service.score_cutoffs(windows, now_utc=now_utc)
        cutoff_by_id = {res.race_id: res for res in cutoff_results}

        open_cands = [
            c for c in in_dist_cands if cutoff_by_id[c.race_id].window_status == WindowStatus.OPEN
        ]
        dropped_closed = [
            c.race_id
            for c in in_dist_cands
            if cutoff_by_id[c.race_id].window_status != WindowStatus.OPEN
        ]

        quota_plan = self.cap_service.allocate_tier_quotas(total_slots=top_k, rules=rules)
        org_caps, _ = self.cap_service.resolve_organizer_caps(rules=rules)

        full_items = self._diversify(
            open_cands, pace_by_id, cutoff_by_id, top_k, quota_plan.allocated, org_caps
        )
        settled_cands = [c for c in open_cands if frozen_by_id[c.race_id]["settled"]]
        settled_items = self._diversify(
            settled_cands, pace_by_id, cutoff_by_id, top_k, quota_plan.allocated, org_caps
        )

        unsettled_ids = tuple(
            c.race_id for c in open_cands if not frozen_by_id[c.race_id]["settled"]
        )

        full_slate = self._to_entries(full_items, frozen_by_id, cutoff_by_id)
        settled_slate = self._to_entries(settled_items, frozen_by_id, cutoff_by_id)

        # Safe prefix: stop at the first unsettled rank. Reusing later ranks is unsafe because
        # a pending reschedule changes urgency and tier-spread outcomes for every other race.
        prefix: list[BoardEntry] = []
        marked: list[BoardEntry] = []
        prefix_open = True
        for entry in full_slate:
            if prefix_open and entry.settled:
                prefix.append(entry)
                marked.append(entry)
            else:
                prefix_open = False
                reason = entry.hold_reason or "PENDING_RESCHEDULE_AHEAD"
                marked.append(
                    BoardEntry(
                        rank=entry.rank,
                        race_id=entry.race_id,
                        distance_tier=entry.distance_tier,
                        organizer_id=entry.organizer_id,
                        mmr_score=entry.mmr_score,
                        window_state=entry.window_state,
                        source_revision=entry.source_revision,
                        settled=entry.settled,
                        publishable=False,
                        hold_reason=(
                            "PENDING_RESCHEDULE" if not entry.settled else reason
                        ),
                    )
                )

        ranked_ids = [e.race_id for e in full_items]
        cand_by_id = {c.race_id: c for c in open_cands}
        if ranked_ids:
            rel_map = {
                rid: max(0.0, 3.0 * pace_by_id[rid].calibrated_prob + cutoff_by_id[rid].normalized_urgency)
                for rid in ranked_ids
            }
            feat_vecs = [self._feature_vec(c, pace_by_id, cutoff_by_id) for c in open_cands]
            vec_by_id = {c.race_id: vec for c, vec in zip(open_cands, feat_vecs)}
            metrics = self.log_service.evaluate_single(
                ranked_ids=ranked_ids,
                relevance_map=rel_map,
                feature_vectors=[vec_by_id[rid] for rid in ranked_ids],
                tiers=[cand_by_id[rid].distance_tier for rid in ranked_ids],
                k=top_k,
            )
            # The audit run shares the board id, linking ordering records to the frozen snapshot.
            self.log_service.record_rerank_run(
                run_id=board_id,
                runner_id=runner.runner_id,
                edition_id=self._active_edition()[0],
                config_hash=self._active_edition()[1],
                input_count=len(candidates),
                output_count=len(full_items),
                ood_rejected_count=len(candidates) - len(in_dist_cands),
                closed_cutoff_count=len(dropped_closed),
                metrics=metrics,
                ranked_race_ids=ranked_ids,
            )

        return BoardPublication(
            board_id=board_id,
            snapshot_id=snapshot_id,
            now_utc=now_utc,
            full_slate=tuple(marked),
            settled_slate=tuple(settled_slate),
            publishable_prefix=tuple(prefix),
            dropped_closed_race_ids=tuple(dropped_closed),
            unsettled_race_ids=unsettled_ids,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _active_edition(self) -> tuple[str, str]:
        active = self.store.get_active_policy() or {"edition_id": "ed-default", "config_hash": "0"}
        return str(active["edition_id"]), str(active["config_hash"])

    @staticmethod
    def _feature_vec(cand: RaceCandidate, pace_by_id: dict, cutoff_by_id: dict) -> tuple[float, ...]:
        pace_r = pace_by_id[cand.race_id]
        cut_r = cutoff_by_id[cand.race_id]
        return (
            cand.distance_km / 50.0,
            cand.elevation_gain_m / 2000.0,
            pace_r.pb_qual_prob,
            cut_r.normalized_urgency,
        )

    def _diversify(
        self,
        open_cands: Sequence[RaceCandidate],
        pace_by_id: dict,
        cutoff_by_id: dict,
        top_k: int,
        tier_quotas: dict[str, int] | None,
        org_caps: dict[str, int] | None,
    ) -> list:
        if not open_cands:
            return []
        fusion_inputs = [
            FatigueFusionInput(
                race_id=c.race_id,
                utility_score=pace_by_id[c.race_id].calibrated_prob,
                urgency_score=cutoff_by_id[c.race_id].normalized_urgency,
                historical_slot=c.historical_slot,
                propensity_override=c.historical_propensity,
                prior_exposures=c.prior_exposures,
                dismissed_count=c.dismissed_count,
            )
            for c in open_cands
        ]
        debiased = self.fatigue_service.fuse_and_penalize(fusion_inputs)
        debiased_by_id = {res.race_id: res for res in debiased}
        spread_inputs = [
            RerankCandidateInput(
                race_id=c.race_id,
                distance_tier=c.distance_tier,
                organizer_id=c.organizer_id,
                city=c.city,
                base_score=debiased_by_id[c.race_id].fused_score,
                feature_vec=self._feature_vec(c, pace_by_id, cutoff_by_id),
            )
            for c in open_cands
        ]
        return self.spread_service.rerank(
            candidates=spread_inputs,
            top_k=top_k,
            tier_quotas=tier_quotas,
            organizer_caps=org_caps,
        )

    def _to_entries(self, items: Sequence, frozen_by_id: dict, cutoff_by_id: dict) -> list[BoardEntry]:
        entries: list[BoardEntry] = []
        for item in items:
            frozen = frozen_by_id[item.race_id]
            settled = bool(frozen["settled"])
            pending = frozen["pending_revision"]
            entries.append(
                BoardEntry(
                    rank=item.rank_position,
                    race_id=item.race_id,
                    distance_tier=item.distance_tier,
                    organizer_id=item.organizer_id,
                    mmr_score=item.mmr_score,
                    window_state=cutoff_by_id[item.race_id].window_status,
                    source_revision=int(frozen["source_revision"]),
                    settled=settled,
                    publishable=settled,
                    hold_reason="" if settled else f"PENDING_RESCHEDULE_REV_{pending}",
                )
            )
        return entries

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        """Expose the frozen registration-time batch backing a published board."""
        return self.store.get_board_snapshot(snapshot_id)
