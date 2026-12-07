"""Policy-version-aware lottery cutoff urgency service with cache invalidation."""

from __future__ import annotations

from typing import Sequence

from marathon_race_rank.core import RaceSQLiteStore
from marathon_race_rank.lottery_cutoff_decay.contracts import (
    CutoffPolicy,
    CutoffUrgencyResult,
    RegistrationWindowInput,
    WindowStatus,
)
from marathon_race_rank.lottery_cutoff_decay.cutoff_urgency import (
    classify_registration_window,
    compute_exponential_urgency,
    min_max_normalize_urgencies,
    parse_utc_timestamp,
)


def _minute_contains_boundary(now_epoch: float, boundary_epoch: float) -> bool:
    """Return True when boundary_epoch falls inside the same minute bucket as now_epoch.

    Minute-bucket caching is unsafe for such races: any earlier ``now`` in that same
    minute could have cached an OPEN result even though ``now == reg_close`` (or the
    open boundary) has since been reached. The strict half-open interval must therefore
    be re-evaluated exactly instead of reusing the intra-minute cache entry.
    """
    if boundary_epoch <= 0.0:
        return False
    return int(now_epoch // 60) == int(boundary_epoch // 60)


class LotteryCutoffService:
    """Computes cutoff urgency boosts and invalidates cached curves on policy updates."""

    MODULE_NAME = "lottery_cutoff_decay"

    def __init__(
        self,
        store: RaceSQLiteStore | None = None,
        policy: CutoffPolicy | None = None,
    ) -> None:
        self.store = store
        self.policy = policy or CutoffPolicy()
        self._active_stamp: tuple[str, str] = ("ed-default", "0")
        self._cache: dict[tuple[str, str, str, int], tuple[str, float, float]] = {}
        self.invalidation_count: int = 0
        self.sync_policy_from_store()

    def sync_policy_from_store(self) -> tuple[str, str]:
        """Synchronize urgency policy and invalidate stale cache if store stamp changed."""
        if self.store is None:
            return self._active_stamp
        active = self.store.get_active_policy()
        if active is None:
            return self._active_stamp
        stamp = (str(active["edition_id"]), str(active["config_hash"]))
        if stamp != self._active_stamp:
            payload = active.get("payload", {})
            self.policy = CutoffPolicy(
                half_life_hours=float(payload.get("cutoff_half_life_hours", self.policy.half_life_hours)),
                max_boost=float(payload.get("cutoff_max_boost", self.policy.max_boost)),
                surge_threshold_hours=float(
                    payload.get("cutoff_surge_threshold_hours", self.policy.surge_threshold_hours)
                ),
                surge_multiplier=float(payload.get("cutoff_surge_multiplier", self.policy.surge_multiplier)),
            )
            self.invalidate_cache(stamp[0], stamp[1])
        return self._active_stamp

    def invalidate_cache(
        self,
        edition_id: str,
        config_hash: str,
        new_policy: CutoffPolicy | None = None,
    ) -> None:
        """Clear cached urgency computations and advance active policy stamp."""
        if new_policy is not None:
            self.policy = new_policy
        self._cache.clear()
        self._active_stamp = (edition_id, config_hash)
        self.invalidation_count += 1
        if self.store is not None:
            self.store.record_cache_epoch(self.MODULE_NAME, edition_id, config_hash)

    def score_cutoffs(
        self,
        windows: Sequence[RegistrationWindowInput],
        now_utc: str,
    ) -> list[CutoffUrgencyResult]:
        """Evaluate registration window statuses and normalized urgency boosts."""
        if not windows:
            return []
        self.sync_policy_from_store()
        now_epoch = parse_utc_timestamp(now_utc)
        now_minute_bucket = int(now_epoch // 60)
        edition_id, config_hash = self._active_stamp
        stamp_label = f"{edition_id}:{config_hash}"

        raw_records: list[tuple[str, str, float, float, bool]] = []
        raw_boosts: list[float] = []

        for item in windows:
            cache_key = (edition_id, config_hash, item.race_id, now_minute_bucket)
            open_epoch = parse_utc_timestamp(item.reg_open_utc)
            close_epoch = parse_utc_timestamp(item.reg_close_utc)
            boundary_in_minute = _minute_contains_boundary(
                now_epoch, open_epoch
            ) or _minute_contains_boundary(now_epoch, close_epoch)
            cached = self._cache.get(cache_key)
            if cached is not None and not boundary_in_minute:
                status, rem_hours, boost = cached
                cache_hit = True
            else:
                status, rem_hours = classify_registration_window(now_epoch, open_epoch, close_epoch)
                boost = compute_exponential_urgency(rem_hours, self.policy) if status == WindowStatus.OPEN else 0.0
                if not boundary_in_minute:
                    self._cache[cache_key] = (status, rem_hours, boost)
                cache_hit = False
            raw_records.append((item.race_id, status, rem_hours, boost, cache_hit))
            raw_boosts.append(boost)

        norm_boosts = min_max_normalize_urgencies(raw_boosts)
        return [
            CutoffUrgencyResult(
                race_id=race_id,
                window_status=status,
                remaining_hours=rem_hours,
                urgency_boost=boost,
                normalized_urgency=norm_val,
                policy_version=stamp_label,
                cache_hit=cache_hit,
            )
            for (race_id, status, rem_hours, boost, cache_hit), norm_val in zip(raw_records, norm_boosts)
        ]
