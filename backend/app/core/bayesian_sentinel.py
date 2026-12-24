from __future__ import annotations
from copy import deepcopy
from typing import Any, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.core.blackout_ingestion import _cell_id_to_rc

UNBURNED, BURNING, BURNED = 0, 1, 2
NEIGHBORS_8 = [
    (-1, -1, 141.421), (-1, 0, 100.0), (-1, 1, 141.421),
    (0, -1, 100.0), (0, 1, 100.0),
    (1, -1, 141.421), (1, 0, 100.0), (1, 1, 141.421),
]


def calibrate_spread_from_transitions(transitions_df: pd.DataFrame) -> dict[str, Any]:
    """Fit logistic spread model on core_reference/historical_transitions.csv."""
    cols = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
    X = transitions_df[cols].to_numpy(dtype=np.float64)
    y = transitions_df["ignited_next_step"].to_numpy(dtype=np.int32)
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(X, y)
    return {"model": clf, "features": cols, "intercept": float(clf.intercept_[0]), "coef": clf.coef_[0].tolist()}


def fit_thermal_likelihoods_cal01(
    thermal_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    n_bins: int = 10,
) -> dict[str, np.ndarray]:
    """
    Fit binned P(Y | BURNING) and P(Y | NOT_BURNING) on CAL01 only
    with Laplace smoothing (eps=1e-3).
    """
    merged = thermal_df.merge(
        truth_df[["scenario_id", "cutoff_step", "cell_id", "burning_now"]],
        left_on=["scenario_id", "event_step", "cell_id"],
        right_on=["scenario_id", "cutoff_step", "cell_id"],
        how="inner",
    ).dropna(subset=["thermal_norm"])

    bins = np.linspace(0.0, 1.0 + 1e-9, n_bins + 1)
    burn_vals = merged.loc[merged["burning_now"] == 1, "thermal_norm"].to_numpy()
    non_vals = merged.loc[merged["burning_now"] == 0, "thermal_norm"].to_numpy()

    h_burn, _ = np.histogram(burn_vals, bins=bins)
    h_non, _ = np.histogram(non_vals, bins=bins)

    p_burn = (h_burn + 1.0) / (h_burn.sum() + n_bins)
    p_non = (h_non + 1.0) / (h_non.sum() + n_bins)
    return {"p_burn": p_burn.astype(np.float64), "p_non": p_non.astype(np.float64), "bins": bins}


def _likelihood_ratio(thermal_norm: float, lik: dict[str, np.ndarray]) -> tuple[float, float]:
    idx = int(np.clip(np.floor(thermal_norm * len(lik["p_burn"])), 0, len(lik["p_burn"]) - 1))
    return float(lik["p_burn"][idx]), float(lik["p_non"][idx])


def propagate_dbn_step(
    probs: np.ndarray,
    fuel_density: np.ndarray,
    burnout_rate: float = 0.28,
    base_spread: float = 0.22,
) -> np.ndarray:
    """
    Vectorized 64x64x3 DBN transition:
    - UNBURNED -> BURNING via 8-neighbour burning probability
    - BURNING -> BURNED at burnout_rate
    - BURNED stays BURNED
    """
    p_u, p_b, p_d = probs[:, :, 0], probs[:, :, 1], probs[:, :, 2]
    no_ignite = np.ones((64, 64), dtype=np.float64)

    for dr, dc, dist_m in NEIGHBORS_8:
        nbr_b = np.roll(p_b, shift=(dr, dc), axis=(0, 1))
        if dr == 1: nbr_b[0, :] = 0.0
        elif dr == -1: nbr_b[-1, :] = 0.0
        if dc == 1: nbr_b[:, 0] = 0.0
        elif dc == -1: nbr_b[:, -1] = 0.0
        diag_pen = 0.707 if (dr != 0 and dc != 0) else 1.0
        p_edge = np.clip(base_spread * fuel_density * diag_pen * nbr_b, 0.0, 0.95)
        no_ignite *= (1.0 - p_edge)

    p_ignite = 1.0 - no_ignite
    new_u = p_u * (1.0 - p_ignite)
    new_b = p_u * p_ignite + p_b * (1.0 - burnout_rate)
    new_d = p_d + p_b * burnout_rate

    out = np.stack([new_u, new_b, new_d], axis=-1)
    row_sums = np.maximum(out.sum(axis=-1, keepdims=True), 1e-12)
    return (out / row_sums).astype(np.float64)


def fuse_observations_log_odds(
    prior: np.ndarray,
    packets: list[dict[str, Any]],
    w_trust: dict[str, float],
    lik: dict[str, np.ndarray],
) -> np.ndarray:
    """Reliability-weighted log-odds Bayesian fusion (deduplicated per source/cell)."""
    out = prior.copy()
    seen: set[tuple[str, str]] = set()
    eps = 1e-6

    for p in packets:
        val = p.get("thermal_norm")
        if val is None or np.isnan(val):
            continue
        key = (str(p["source_id"]), str(p["cell_id"]))
        if key in seen:
            continue
        seen.add(key)

        r, c = _cell_id_to_rc(p["cell_id"])
        pb, pn = _likelihood_ratio(float(val), lik)
        w = w_trust.get(str(p["source_id"]), 0.5)
        llr = w * np.log((pb + eps) / (pn + eps))

        p_burn = float(np.clip(out[r, c, BURNING], eps, 1.0 - eps))
        logit_new = np.log(p_burn / (1.0 - p_burn)) + llr
        p_burn_new = float(1.0 / (1.0 + np.exp(-np.clip(logit_new, -12.0, 12.0))))

        rem = max(eps, out[r, c, UNBURNED] + out[r, c, BURNED])
        scale = (1.0 - p_burn_new) / rem
        out[r, c, BURNING] = p_burn_new
        out[r, c, UNBURNED] *= scale
        out[r, c, BURNED] *= scale

    return out


class BayesianSentinelEngine:
    """
    FIREGUARD SENTINEL:
    - 12-step bounded-lag OOSM replay
    - Immutable checkpoint snapshots
    - Leave-One-Source-Out (LOSO) shadow-state sensor reliability
    - Monotonic Monte Carlo forecasting for new_affected_3 and new_affected_6
    """

    def __init__(
        self,
        fuel_density_grid: np.ndarray,
        sources: list[str],
        lik: dict[str, np.ndarray],
        initial_ignition_cell: str = "C2015",
        use_loso_trust: bool = True,
        use_oosm: bool = True,
        max_lag: int = 12,
    ) -> None:
        self.fuel_density = fuel_density_grid
        self.sources = list(sources)
        self.lik = lik
        self.use_loso_trust = use_loso_trust
        self.use_oosm = use_oosm
        self.max_lag = max_lag

        init_probs = np.zeros((64, 64, 3), dtype=np.float64)
        init_probs[:, :, UNBURNED] = 1.0
        ir, ic = _cell_id_to_rc(initial_ignition_cell)
        init_probs[ir, ic] = [0.0, 1.0, 0.0]

        self.init_probs = init_probs
        self.live_states: dict[int, np.ndarray] = {0: init_probs.copy()}
        self.shadow_states: dict[str, dict[int, np.ndarray]] = {
            s: {0: init_probs.copy()} for s in self.sources
        }
        self.buffer_packets: dict[int, list[dict[str, Any]]] = {}
        self.w_trust: dict[str, float] = {s: 0.5 for s in self.sources}
        self.trust_history: dict[int, dict[str, float]] = {0: self.w_trust.copy()}
        self.checkpoint_snapshots: dict[int, np.ndarray] = {}

    def run_until(
        self,
        packets_df: pd.DataFrame,
        max_step: int,
        checkpoints: list[int],
    ) -> dict[int, np.ndarray]:
        for t in range(0, max_step + 1):
            # Strictly causal: ONLY packets with available_step == t
            arriving = packets_df[
                (packets_df["available_step"] == t) & (packets_df["event_step"] <= t)
            ].to_dict(orient="records")

            if t > 0:
                if self.use_oosm and arriving:
                    e_min = max(1, min(int(p["event_step"]) for p in arriving))
                    e_min = max(e_min, t - self.max_lag)
                else:
                    e_min = t

                for p in arriving:
                    ev = int(p["event_step"]) if self.use_oosm else t
                    self.buffer_packets.setdefault(ev, []).append(p)

                for s in range(e_min, t + 1):
                    w_at_s = self.trust_history.get(s - 1, self.w_trust)
                    prior = propagate_dbn_step(self.live_states[s - 1], self.fuel_density)
                    self.live_states[s] = fuse_observations_log_odds(
                        prior, self.buffer_packets.get(s, []), w_at_s, self.lik
                    )
                    if self.use_loso_trust:
                        for src in self.sources:
                            sh_prior = propagate_dbn_step(self.shadow_states[src][s - 1], self.fuel_density)
                            sh_pkts = [p for p in self.buffer_packets.get(s, []) if p["source_id"] != src]
                            self.shadow_states[src][s] = fuse_observations_log_odds(
                                sh_prior, sh_pkts, w_at_s, self.lik
                            )

                # Once-per-step LOSO trust update on lagged packets (event_step == t - 1)
                if self.use_loso_trust and t >= 2:
                    for src in self.sources:
                        lag_pkts = [
                            p for p in self.buffer_packets.get(t - 1, [])
                            if p["source_id"] == src and p["available_step"] <= t
                            and p.get("thermal_norm") is not None and not np.isnan(p["thermal_norm"])
                        ]
                        scores = []
                        for p in lag_pkts:
                            r, c = _cell_id_to_rc(p["cell_id"])
                            p_ref = float(self.shadow_states[src][t - 1][r, c, BURNING])
                            if abs(p_ref - 0.5) >= 0.05:
                                pb, pn = _likelihood_ratio(float(p["thermal_norm"]), self.lik)
                                l_obs = p_ref * pb + (1.0 - p_ref) * pn
                                skill = float(1.0 / (1.0 + np.exp(-np.log(max(l_obs, 1e-6) / 0.1))))
                                scores.append(skill)
                        if len(scores) >= 3:
                            self.w_trust[src] = float(np.clip(0.95 * self.w_trust[src] + 0.05 * np.mean(scores), 0.10, 0.95))
            self.trust_history[t] = self.w_trust.copy()

            if t in checkpoints and t not in self.checkpoint_snapshots:
                self.checkpoint_snapshots[t] = deepcopy(self.live_states[t])

        return self.checkpoint_snapshots


def forecast_monotonic_mc(
    snapshot: np.ndarray,
    fuel_density: np.ndarray,
    n_rollouts: int = 100,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Monotonic Monte Carlo rollouts from checkpoint posterior snapshot.
    Guarantees A_{k+h} >= A_k in every rollout.
    """
    rng = np.random.default_rng(seed)
    p_burn_now = snapshot[:, :, BURNING]
    p_aff_now = np.clip(snapshot[:, :, BURNING] + snapshot[:, :, BURNED], 0.0, 1.0)

    new_3_sum = np.zeros((64, 64), dtype=np.float64)
    new_6_sum = np.zeros((64, 64), dtype=np.float64)

    for _ in range(n_rollouts):
        aff_0 = rng.random((64, 64)) < p_aff_now
        burning = (rng.random((64, 64)) < p_burn_now) & aff_0
        aff_curr = aff_0.copy()
        base_spread = float(np.clip(0.22 + rng.normal(0.0, 0.03), 0.05, 0.50))

        for step in range(1, 7):
            next_burning = np.zeros((64, 64), dtype=bool)
            for dr, dc, _ in NEIGHBORS_8:
                nbr_b = np.roll(burning, shift=(dr, dc), axis=(0, 1))
                if dr == 1: nbr_b[0, :] = False
                elif dr == -1: nbr_b[-1, :] = False
                if dc == 1: nbr_b[:, 0] = False
                elif dc == -1: nbr_b[:, -1] = False
                diag_pen = 0.707 if (dr != 0 and dc != 0) else 1.0
                p_edge = np.clip(base_spread * fuel_density * diag_pen, 0.0, 0.95)
                next_burning |= (nbr_b & (~aff_curr) & (rng.random((64, 64)) < p_edge))

            aff_curr = aff_curr | next_burning  # Monotonicity enforced
            burning = next_burning
            if step == 3:
                new_3_sum += (~aff_0 & aff_curr)
            elif step == 6:
                new_6_sum += (~aff_0 & aff_curr)

    return {
        "burning_now": p_burn_now,
        "affected_now": p_aff_now,
        "new_affected_3": new_3_sum / float(n_rollouts),
        "new_affected_6": new_6_sum / float(n_rollouts),
    }


def evaluate_cal01_temporal(
    tables: dict[str, pd.DataFrame],
    n_rollouts: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Temporal evaluation on CAL01:
    - Fit thermal likelihoods on checkpoints [18, 30, 42] ONLY.
    - Evaluate on held-out checkpoints [54, 66] ONLY.
    """
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_score, recall_score
    from app.core.blackout_ingestion import clean_terrain_table, normalize_thermal_packets

    cleaned_ter, _ = clean_terrain_table(tables["core_reference/terrain.csv"])
    fuel_grid = cleaned_ter["fuel_density"].to_numpy(dtype=np.float64).reshape(64, 64)

    tp_cal = normalize_thermal_packets(
        tables["thermal_packets.csv"][tables["thermal_packets.csv"]["scenario_id"] == "CAL01"]
    )
    truth_cal = tables["calibration_truth.csv"][tables["calibration_truth.csv"]["scenario_id"] == "CAL01"]

    fit_truth = truth_cal[truth_cal["cutoff_step"].isin([18, 30, 42])]
    lik = fit_thermal_likelihoods_cal01(tp_cal[tp_cal["event_step"] <= 42], fit_truth)

    sources = sorted(tables["sensor_sources.csv"]["source_id"].astype(str).unique().tolist())
    eng = BayesianSentinelEngine(fuel_grid, sources, lik, initial_ignition_cell="C2015")
    snaps = eng.run_until(tp_cal, max_step=66, checkpoints=[54, 66])

    metrics_by_cp: dict[int, dict[str, Any]] = {}
    for cp in (54, 66):
        fc = forecast_monotonic_mc(snaps[cp], fuel_grid, n_rollouts=n_rollouts, seed=seed)
        t_cp = truth_cal[truth_cal["cutoff_step"] == cp].sort_values("cell_id")
        cp_m = {}
        for target in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
            y_true = t_cp[target].to_numpy(dtype=np.int32)
            y_prob = np.clip(fc[target].reshape(-1), 1e-6, 1.0 - 1e-6)
            y_pred = (y_prob >= 0.5).astype(np.int32)
            inter = int(np.sum((y_pred == 1) & (y_true == 1)))
            union = int(np.sum((y_pred == 1) | (y_true == 1)))
            cp_m[target] = {
                "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
                "log_loss": round(float(log_loss(y_true, y_prob, labels=[0, 1])), 5),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if y_true.sum() > 0 else None,
                "iou": round(float(inter / union) if union > 0 else 0.0, 4),
            }
        metrics_by_cp[cp] = cp_m

    return {"fit_checkpoints": [18, 30, 42], "eval_checkpoints": [54, 66], "metrics": metrics_by_cp}
