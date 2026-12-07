# Technical Specification (`marathon_race_rank`)

## 1. Domain Contracts & Data Structures

- **RunnerProfile** (`pace_utility_scorer/contracts.py`):
  - `target_distance_km: float`, `weekly_mileage_km: float`, `pb_marathon_min: float`, `pb_half_min: float`, `elevation_tolerance_m: float`, `preferred_tiers: tuple[str, ...]`, `calibration_temperature: float > 0`.
- **RaceCandidate** (`pace_utility_scorer/contracts.py`):
  - `sport_type` must belong to `{"road_running", "marathon", "half_marathon", "10k_road", "trail_running"}`.
  - `distance_tier` belongs to `{"Full 42k", "Half 21k", "10k", "Trail 50k"}`.
  - `reg_open_utc`, `reg_close_utc`: ISO-8601 timestamps normalized to UTC epoch seconds (`Z` or explicit offset).
- **Rerank Output & Audit Receipt** (`marathon_rerank_log/contracts.py`):
  - `RankingMetrics` always carries `status_code` in `{"OK", "EMPTY_CANDIDATES", "ZERO_RELEVANT_RACES", "SINGLETON_LIST"}` and explicit `empty_query_count` / `zero_rel_count`.

## 2. Core Mathematical & Algorithmic Definitions

1. **Riegel PB Projection & Qualification Probability**:
   - $T_{\text{proj}} = T_{\text{base}} \cdot (D_{\text{race}} / D_{\text{base}})^{1.06} + 0.012 \cdot \max(0, \text{elev\_gain} - 150)$
   - $P(\text{qual}) = \sigma((T_{\text{qual}} - T_{\text{proj}}) / 12.0)$ using overflow-safe sigmoid.
2. **Stabilized Softmax & Temperature Calibration**:
   - $z_i = \text{logit}_i / T$, $m = \max_j z_j$, $p_i = \frac{\exp(z_i - m)}{\sum_j \exp(z_j - m)}$, $\text{LogSumExp} = m + \ln \sum_j \exp(z_j - m)$.
   - Tolerance against 60-digit `Decimal` oracle: `atol < 1e-6` even on logits reaching `±500`.
   - Helmholtz free energy $E(x) = -T \cdot \text{LogSumExp}(z)$; non-running or out-of-manifold events trigger `ood_rejected = True`.
3. **Half-Open Registration Window & Exponential Cutoff Decay**:
   - Active iff $t_{\text{open}} \le t_{\text{now}} < t_{\text{close}}$.
   - Remaining hours $h = (t_{\text{close}} - t_{\text{now}}) / 3600$.
   - Urgency boost $u(h) = \min(\text{cap}, B_{\max} \cdot \exp(-\ln 2 \cdot h / h_{1/2}) \cdot m_{\text{surge}}(h))$.
4. **Hamilton Largest-Remainder Quota Conservation**:
   - Allocates $\lfloor s_k \rfloor$ then distributes remaining slots by descending fractional remainder $s_k - \lfloor s_k \rfloor$ respecting caps $c_k$, asserting $\sum_k a_k = \min(N, \sum_k c_k)$.
5. **Welford Z-Score Fusion & IPS Position Debiasing**:
   - $p_{\text{pos}} = \max(p_{\min}, \text{slot}^{-\alpha})$, $w_{\text{ips}} = 1 / p_{\text{pos}}$.
   - Debiased utility $u' = u \cdot (1 + 0.35 \ln(w_{\text{ips}}))$.
   - Each channel is Welford Z-score normalized before linear combination $S = w_u Z(u') + w_c Z(c) + w_f Z(f)$, guaranteeing invariance to positive constant scaling of any raw channel.
6. **Sliding-Window MMR Diversification**:
   - Iteratively selects $i^* = \arg\max_{i \in \text{eligible}} [\lambda S_i - (1 - \lambda) \max_{j \in R} \text{sim}(i, j) - \gamma \cdot \text{freq}_{\text{win}}(\text{tier}_i)]$, enforcing `max_per_tier_in_window` over the trailing `window_size - 1` slots.
7. **Empty-Safe Ranking Metrics**:
   - $\text{NDCG}@K = \text{DCG}@K / \text{IDCG}@K$ when $\text{IDCG}@K > 0$; returns `(0.0, ZERO_RELEVANT_RACES)` or `(0.0, EMPTY_CANDIDATES)` otherwise.
   - $\text{ILD}$ computes mean pairwise cosine distance for $n \ge 2$ and returns `(0.0, SINGLETON_LIST)` or `(0.0, EMPTY_CANDIDATES)` for $n < 2$.
8. **Bookable-Race Board, Reschedule Ledger & Snapshot Prefix Release** (`race_board_publisher`):
   - A board is computed from one frozen batch of registration windows: `resolve_board_windows` copies every race's effective window into `board_snapshot_windows` inside a single `BEGIN IMMEDIATE` transaction, so the board order and its audit rows share one `snapshot_id` and can never straddle a concurrent reschedule commit.
   - Reschedule admission is monotonic: a record is `STALE_REJECTED` whenever `revision <= max(applied_revision, max admitted revision)`, so a late-arriving old reschedule can never overwrite a newer registration time. Admitted records stay `PENDING`; `apply_due_reschedules(now_utc)` promotes the highest-due revision only when `effective_at_utc <= now_utc`.
   - Cutoff minute-bucket caching is bypassed whenever `reg_open` or `reg_close` falls inside `now`'s minute bucket; the strict half-open interval is re-evaluated exactly, so a race at `now == reg_close` drops off the board even when an OPEN result was cached earlier in the same minute.
   - The publishable prefix is the maximal head of the full slate in which every race is *settled* (no `PENDING` reschedule). Scanning stops at the first unsettled rank; all later ranks are marked provisional even if individually settled, because a pending reschedule changes other races' urgency and tier-spread outcomes.

## 3. Policy Versioning & Cache Invalidation Propagation

- `race_rank_versioner` validates the 6-stage pipeline DAG for acyclicity (`validate_stage_dag`), computes a 16-hex SHA-256 `config_hash` over canonical sorted JSON, commits `(edition_id, config_hash)` to SQLite WAL (`policy_versions`), and synchronously invalidates caches in `lottery_cutoff_decay`, `distance_tier_spread`, and `organizer_cap_window` while recording an immutable transition event in `marathon_rerank_log`.
- Any downstream service invoked independently also compares its local `_active_stamp` against `store.get_active_policy()` and flushes stale cached entries automatically.
