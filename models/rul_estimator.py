"""Stage C: Remaining Useful Life via survival analysis on COMPONENT-LIFE records.

Requires real records: component install time, end time, and whether the end was a true
degradation endpoint (event_observed=True) or a censoring (still in service, preventive
swap, machine retired).  Without >= min_component_lives such rows, training is refused.

RUL and P(fail within H) come from the same conditional survival curve:
    P(fail in next H h | survived to age a) = 1 - S(a+H) / S(a)
Age is measured in OPERATING hours (spindle/EXECUTION active time), not wall-clock.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd


class InsufficientLives(RuntimeError):
    pass


def _to_utc(ts):
    if ts is None:
        return None
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def operating_hours_between(state: pd.Series, start: pd.Timestamp, end: pd.Timestamp,
                            observed_until: pd.Timestamp) -> tuple[float, float]:
    """Active hours inside [start, end] from an event-driven operating-state series (index=ts).
    Returns (active_hours, coverage) where coverage = fraction of the interval the state series
    actually covers. Hours outside monitored time are UNKNOWN, not zero: low coverage => do not use."""
    start = _to_utc(start)
    end = _to_utc(end)
    observed_until = _to_utc(observed_until)
    end = min(end, observed_until)
    if end <= start or state is None or state.empty:
        return 0.0, 0.0
    s = state.sort_index()
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    else:
        s.index = s.index.tz_convert("UTC")
    ns = lambda x: pd.Timestamp(x).as_unit("ns").value
    s.index = s.index.as_unit("ns")
    idx = s.index.append(pd.DatetimeIndex([pd.Timestamp(end).as_unit("ns")]))
    lo, hi = ns(start), ns(end)
    a = np.maximum(s.index.asi8, lo)
    b = np.minimum(idx.asi8[1:], hi)
    overlap_h = np.clip(b - a, 0, None) / 3.6e12
    active = float(overlap_h[(s.values == "active")].sum())
    first = max(s.index[0].value, lo)
    coverage = max(0.0, (hi - first) / max(hi - lo, 1))
    return active, float(coverage)


def assess_lives(lives: pd.DataFrame, cfg: dict) -> dict:
    r = cfg["rul"]
    n, ev = len(lives), int(lives["event"].sum()) if len(lives) else 0
    reasons = []
    if n == 0:
        status = "not_trained"; reasons.append("no component-life records")
    else:
        status = "trainable"
        if n < r["min_component_lives"]:
            status = "insufficient_data"; reasons.append(f"{n} lives < {r['min_component_lives']}")
        if ev < r["min_observed_failures"]:
            status = "insufficient_data"; reasons.append(f"{ev} observed endpoints < {r['min_observed_failures']}")
    return {"status": status, "n_lives": n, "n_events": ev, "n_censored": n - ev, "reasons": reasons}


class LifelinesSurvWrapper:
    def __init__(self, aft_model, feature_cols):
        self.aft = aft_model
        self.cols = feature_cols

    def predict_survival_function(self, df):
        cols_to_use = [c for c in self.cols[:5] if c in df.columns]
        sf = self.aft.predict_survival_function(df[cols_to_use])
        fns = []
        for col in sf.columns:
            times = sf.index.values
            probs = sf[col].values
            def make_fn(t_arr, p_arr):
                def fn(t):
                    idx = np.searchsorted(t_arr, t)
                    if idx >= len(p_arr): return 0.0
                    return float(p_arr[idx])
                fn.x = t_arr
                return fn
            fns.append(make_fn(times, probs))
        return fns


class BuiltinWeibullSurvWrapper:
    """Zero-dependency Weibull AFT survival model using NumPy/SciPy."""

    def __init__(self, feature_cols: list[str], max_horizon_h: float = 2000.0):
        self.cols = feature_cols
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.beta0_: float = 0.0
        self.k_: float = 1.0
        self.max_horizon_h = float(max_horizon_h)

    def fit(self, X: pd.DataFrame, duration_h: np.ndarray, event: np.ndarray):
        from scipy.optimize import minimize

        t = np.clip(np.asarray(duration_h, dtype=float), 1e-4, None)
        ev = np.asarray(event, dtype=float)
        if self.cols:
            X_num = X[self.cols].astype(float).copy()
            X_num = X_num.fillna(X_num.median()).fillna(0.0)
            arr = X_num.to_numpy(dtype=float)
            self.means_ = arr.mean(axis=0)
            self.stds_ = np.where(arr.std(axis=0) > 1e-9, arr.std(axis=0), 1.0)
            Xs = (arr - self.means_) / self.stds_
        else:
            Xs = np.zeros((len(t), 0), dtype=float)
            self.means_ = np.zeros(0, dtype=float)
            self.stds_ = np.ones(0, dtype=float)

        log_t = np.log(t)
        init_b0 = float(np.log(max(np.median(t), 1e-3)))
        p = Xs.shape[1]
        x0 = np.concatenate([[init_b0, 0.0], np.zeros(p, dtype=float)])
        reg = 1.0

        def nll(params: np.ndarray) -> float:
            b0 = params[0]
            k = float(np.exp(np.clip(params[1], -3.0, 3.0)))
            b = params[2:]
            log_scale = np.clip(b0 + (Xs @ b if p else 0.0), -15.0, 15.0)
            z = np.clip(log_t - log_scale, -20.0, 20.0)
            kz = np.clip(k * z, -30.0, 30.0)
            ll = ev * (np.log(k) + (k - 1.0) * z - log_scale) - np.exp(kz)
            penalty = reg * (float(np.sum(b ** 2)) + 0.1 * float(params[1] ** 2))
            return -float(np.sum(ll)) + penalty

        res = minimize(nll, x0, method="L-BFGS-B")
        self.beta0_ = float(res.x[0])
        self.k_ = float(np.exp(np.clip(res.x[1], -3.0, 3.0)))
        self.beta_ = np.asarray(res.x[2:], dtype=float)
        self.max_horizon_h = max(self.max_horizon_h, float(np.max(t)) * 5.0)
        return self

    def predict_survival_function(self, df: pd.DataFrame):
        if self.cols:
            X_num = df[self.cols].astype(float).copy()
            for i, c in enumerate(self.cols):
                X_num[c] = X_num[c].fillna(self.means_[i])
            Xs = (X_num.to_numpy(dtype=float) - self.means_) / self.stds_
            log_scales = np.clip(self.beta0_ + Xs @ self.beta_, -15.0, 15.0)
        else:
            log_scales = np.full(len(df), self.beta0_, dtype=float)

        scales = np.exp(log_scales)
        fns = []
        for sc in scales:
            # Fine grid near short horizons plus smooth extension beyond max_horizon_h
            hi = max(self.max_horizon_h, float(sc) * ((-np.log(1e-4)) ** (1.0 / self.k_)))
            hi = min(max(hi, 100.0), 50000.0)
            t_arr = np.unique(np.concatenate([
                np.linspace(0.0, min(10.0, hi), 200),
                np.linspace(min(10.0, hi), hi, 400),
            ]))
            p_arr = np.exp(-((t_arr / sc) ** self.k_))

            def make_fn(ta, pa, scale_val, k_val):
                def fn(t):
                    if t <= 0:
                        return 1.0
                    return float(np.exp(-((float(t) / scale_val) ** k_val)))
                fn.x = ta
                return fn

            fns.append(make_fn(t_arr, p_arr, float(sc), self.k_))
        return fns


@dataclass
class RULEstimator:
    cfg: dict
    backend: str = "rsf"          # 'rsf' (Random Survival Forest) | 'gbs' (gradient boosted) | 'cox' | 'weibull_aft'
    model: object = None
    feature_cols: list[str] = field(default_factory=list)
    trained_at: str | None = None

    def _make(self):
        try:
            from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
            from sksurv.linear_model import CoxPHSurvivalAnalysis
            return {"rsf": lambda: RandomSurvivalForest(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1),
                    "gbs": lambda: GradientBoostingSurvivalAnalysis(random_state=0),
                    "cox": lambda: CoxPHSurvivalAnalysis(alpha=1.0)}.get(self.backend, lambda: None)()
        except ImportError:
            return None

    def fit(self, X: pd.DataFrame, duration_h: np.ndarray, event: np.ndarray, feature_cols: list[str]):
        """One row per component life: features at a reference age, duration in operating hours,
        event=1 for a true degradation endpoint, 0 if right-censored."""
        if len(X) < self.cfg["rul"]["min_component_lives"] or int(np.sum(event)) < self.cfg["rul"]["min_observed_failures"]:
            raise InsufficientLives("not enough component lives / observed endpoints")
        self.feature_cols = feature_cols

        model_inst = self._make()
        if model_inst is not None:
            from sksurv.util import Surv
            self.model = model_inst.fit(X[feature_cols].fillna(X[feature_cols].median()),
                                          Surv.from_arrays(np.asarray(event, bool), np.asarray(duration_h, float)))
        else:
            try:
                from lifelines import WeibullAFTFitter
                cols_sub = feature_cols[:min(5, len(feature_cols))]
                surv_df = X[cols_sub].fillna(X[cols_sub].median()).copy()
                surv_df["duration"] = np.asarray(duration_h, float)
                surv_df["event"] = np.asarray(event, int)
                aft = WeibullAFTFitter()
                aft.fit(surv_df, duration_col="duration", event_col="event")
                self.model = LifelinesSurvWrapper(aft, cols_sub)
            except ImportError:
                # Select up to 8 highest-variance numeric features for stable Weibull AFT fit
                X_sub = X[feature_cols].astype(float)
                variances = X_sub.var(numeric_only=True).dropna().sort_values(ascending=False)
                cols_sub = [c for c in variances.index[:8] if variances[c] > 0]
                self.model = BuiltinWeibullSurvWrapper(cols_sub).fit(X_sub, duration_h, event)
                self.backend = "weibull_aft"

        self.trained_at = datetime.now(timezone.utc).isoformat()
        return self

    def predict(self, X: pd.DataFrame, age_h: float, horizons_h=(1, 6, 24, 72)) -> list[dict]:
        X_aligned = X.reindex(columns=self.feature_cols).astype(float)
        fns = self.model.predict_survival_function(X_aligned)
        res = []
        for fn in fns:
            s_a = float(fn(min(max(age_h, fn.x[0]), fn.x[-1])))
            if s_a <= 1e-6:
                res.append({"rul_median_h": 0.0, "note": "model says component is past its learned life"}); continue
            grid = fn.x[fn.x >= age_h]
            cond = np.array([float(fn(g)) for g in grid]) / s_a
            def q(p):   # hours until conditional survival drops to p
                hit = np.where(cond <= p)[0]
                return float(grid[hit[0]] - age_h) if len(hit) else None   # None = beyond observed horizon
            pf = {h: float(1 - fn(min(age_h + h, fn.x[-1])) / s_a) for h in horizons_h}
            res.append({"rul_p10_h": q(0.9), "rul_median_h": q(0.5), "rul_p90_h": q(0.1),
                        "p_fail_within_h": pf,
                        "note": "quantiles describe the model's survival distribution; None = beyond training horizon"})
        return res

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "RULEstimator":
        return joblib.load(path)
