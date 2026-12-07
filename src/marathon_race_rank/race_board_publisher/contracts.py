"""Data contracts for the bookable-race board, reschedule ledger, and publishable prefix."""

from __future__ import annotations

from dataclasses import dataclass, field


class RescheduleStatus:
    """Lifecycle states of a race reschedule record."""

    PENDING = "PENDING"          # accepted, but effective_at is still in the future
    APPLIED = "APPLIED"          # effective time reached; window now governs the race
    STALE_REJECTED = "STALE_REJECTED"  # revision <= current applied revision; never overwrites


class WindowState:
    """Resolved registration-window state used for board filtering."""

    UPCOMING = "UPCOMING"
    OPEN = "OPEN"
    CLOSED_CUTOFF = "CLOSED_CUTOFF"
    INVALID_WINDOW = "INVALID_WINDOW"


@dataclass(frozen=True)
class RescheduleRequest:
    """Organizer-issued registration-window change carrying a monotonic revision.

    ``revision`` is the organizer's monotonic change counter. A late-arriving record
    whose revision is not greater than the already-applied revision must be rejected,
    so an old reschedule can never overwrite a newer registration time.
    """

    race_id: str
    revision: int
    new_reg_open_utc: str
    new_reg_close_utc: str
    effective_at_utc: str
    reason: str = ""


@dataclass(frozen=True)
class RescheduleReceipt:
    """Outcome of attempting to admit a reschedule record into the ledger."""

    race_id: str
    revision: int
    status: str
    effective_at_utc: str
    applied_revision: int
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "race_id": self.race_id,
            "revision": self.revision,
            "status": self.status,
            "effective_at_utc": self.effective_at_utc,
            "applied_revision": self.applied_revision,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class EffectiveWindow:
    """Registration window resolved for a race at board-publication time.

    ``source_revision`` is 0 for the organizer's original window and > 0 for an
    applied reschedule. ``pending_revision`` is set when a newer reschedule has been
    admitted but is not yet effective, making the race unsettled (unpublishable).
    """

    race_id: str
    reg_open_utc: str
    reg_close_utc: str
    source_revision: int
    pending_revision: int | None
    settled: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "race_id": self.race_id,
            "reg_open_utc": self.reg_open_utc,
            "reg_close_utc": self.reg_close_utc,
            "source_revision": self.source_revision,
            "pending_revision": self.pending_revision,
            "settled": self.settled,
        }


@dataclass(frozen=True)
class BoardEntry:
    """One rank on the published board, tagged with the frozen snapshot and stability."""

    rank: int
    race_id: str
    distance_tier: str
    organizer_id: str
    mmr_score: float
    window_state: str
    source_revision: int
    settled: bool
    publishable: bool
    hold_reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "race_id": self.race_id,
            "distance_tier": self.distance_tier,
            "organizer_id": self.organizer_id,
            "mmr_score": round(self.mmr_score, 6),
            "window_state": self.window_state,
            "source_revision": self.source_revision,
            "settled": self.settled,
            "publishable": self.publishable,
            "hold_reason": self.hold_reason,
        }


@dataclass(frozen=True)
class BoardPublication:
    """Full board plus the system-decided prefix that is safe to release early."""

    board_id: str
    snapshot_id: str
    now_utc: str
    full_slate: tuple[BoardEntry, ...] = field(default_factory=tuple)
    settled_slate: tuple[BoardEntry, ...] = field(default_factory=tuple)
    publishable_prefix: tuple[BoardEntry, ...] = field(default_factory=tuple)
    dropped_closed_race_ids: tuple[str, ...] = field(default_factory=tuple)
    unsettled_race_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "board_id": self.board_id,
            "snapshot_id": self.snapshot_id,
            "now_utc": self.now_utc,
            "full_slate": [e.to_dict() for e in self.full_slate],
            "settled_slate": [e.to_dict() for e in self.settled_slate],
            "publishable_prefix": [e.to_dict() for e in self.publishable_prefix],
            "publishable_count": len(self.publishable_prefix),
            "dropped_closed_race_ids": list(self.dropped_closed_race_ids),
            "unsettled_race_ids": list(self.unsettled_race_ids),
        }
