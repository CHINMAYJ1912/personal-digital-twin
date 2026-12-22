"""Personal Digital Twin: learned behaviour->state dynamics, Monte-Carlo what-if simulation, decision engine."""
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error as mae, r2_score
from sklearn.inspection import permutation_importance

CONTROL = ["sleep", "caffeine", "exercise", "screen", "meetings", "workload", "social"]
LAG = ["prev_stress", "prev_mood", "prev_prod", "prev_sleep", "sleep_3d", "stress_3d"]
BASE = CONTROL + ["weekend"] + LAG
OUT = ["stress", "mood", "productivity"]
LIMITS = {"sleep": (3, 10), "caffeine": (0, 8), "exercise": (0, 150), "screen": (1, 16), "meetings": (0, 8), "workload": (0, 10), "social": (0, 8)}
NOISE = {"sleep": .6, "caffeine": .7, "exercise": 15, "screen": 1.0, "meetings": .5, "workload": 1.0, "social": .6}  # day-to-day adherence variability
BURN_T = 6.0  # 3-day mean stress threshold = burnout-risk event

SCENARIOS = {
    "Baseline (keep current habits)": {},
    "Sleep +1 h": {"sleep": 1},
    "Exercise +30 min": {"exercise": 30},
    "Caffeine -2 cups": {"caffeine": -2},
    "Meetings -1.5 h": {"meetings": -1.5},
    "Screen time -2 h": {"screen": -2},
    "Social time +1 h": {"social": 1},
    "Wellness bundle (sleep+1, ex+30, caf-1, screen-1.5)": {"sleep": 1, "exercise": 30, "caffeine": -1, "screen": -1.5},
    "Overwork (workload+2, sleep-1)": {"workload": 2, "sleep": -1},
}

def add_lags(df):
    d = df.copy()
    d["prev_stress"], d["prev_mood"], d["prev_prod"], d["prev_sleep"] = [d[c].shift(1) for c in ("stress", "mood", "productivity", "sleep")]
    d["sleep_3d"] = d.sleep.shift(1).rolling(3).mean(); d["stress_3d"] = d.stress.shift(1).rolling(3).mean()
    return d.dropna().reset_index(drop=True)

class DigitalTwin:
    def __init__(self, seed=0): self.seed = seed; self.models, self.eval_models, self.resid, self.holdout = {}, {}, {}, {}
    def _mk(self): return GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=self.seed)
    def _f(self, t): return BASE if t == "stress" else BASE + ["stress"]

    def fit(self, daily, holdout=0.2):
        d = add_lags(daily); c = int(len(d) * (1 - holdout)); tr, te = d.iloc[:c], d.iloc[c:]; metrics = {}
        for t in OUT:
            f = self._f(t); m = self._mk().fit(tr[f].values, tr[t].values); p = m.predict(te[f].values)
            prev = te["prev_prod" if t == "productivity" else "prev_" + t]
            metrics[t] = {"MAE": mae(te[t], p), "R2": r2_score(te[t], p), "MAE_yesterday_baseline": mae(te[t], prev),
                          "MAE_mean_baseline": mae(te[t], np.full(len(te), tr[t].mean()))}
            self.resid[t] = float(np.std(te[t].values - p)); self.eval_models[t] = m
            self.holdout[t] = (te.date.values, te[f].values, te[t].values, p)
            self.models[t] = self._mk().fit(d[f].values, d[t].values)  # final twin uses all data
        return metrics

    def importance(self, t):
        _, X, y, _ = self.holdout[t]
        r = permutation_importance(self.eval_models[t], X, y, n_repeats=15, random_state=0)
        return pd.Series(r.importances_mean, index=self._f(t)).sort_values(ascending=False)

    def baseline(self, daily, window=28):
        r = daily.tail(window)
        return {k: {c: float(r[r.weekend == f][c].mean()) for c in CONTROL} for k, f in (("weekday", 0), ("weekend", 1))}

    def simulate(self, daily, delta=None, days=7, n_paths=300, seed=1):
        """Monte-Carlo roll-out of the next `days` days. Same seed => common random numbers across scenarios."""
        rng = np.random.default_rng(seed); delta = delta or {}; base = self.baseline(daily); n = n_paths; last = daily.tail(3)
        sl, st = np.tile(last.sleep.values, (n, 1)), np.tile(last.stress.values, (n, 1))
        pm, pp = np.full(n, last.mood.iloc[-1]), np.full(n, last.productivity.iloc[-1])
        start = daily.date.iloc[-1] + pd.Timedelta(days=1); S, M, P = (np.zeros((n, days)) for _ in range(3))
        for k in range(days):
            wk = int((start + pd.Timedelta(days=k)).dayofweek >= 5); b = base["weekend" if wk else "weekday"]
            ctrl = {c: np.clip(b[c] + delta.get(c, 0) + rng.normal(0, NOISE[c], n), *LIMITS[c]) for c in CONTROL}
            X = np.column_stack([ctrl[c] for c in CONTROL] + [np.full(n, wk), st[:, -1], pm, pp, sl[:, -1], sl.mean(1), st.mean(1)])
            s = np.clip(self.models["stress"].predict(X) + rng.normal(0, self.resid["stress"], n), 0, 10)
            X2 = np.column_stack([X, s])
            m = np.clip(self.models["mood"].predict(X2) + rng.normal(0, self.resid["mood"], n), 0, 10)
            p = np.clip(self.models["productivity"].predict(X2) + rng.normal(0, self.resid["productivity"], n), 0, 10)
            S[:, k], M[:, k], P[:, k] = s, m, p
            sl = np.column_stack([sl[:, 1:], ctrl["sleep"]]); st = np.column_stack([st[:, 1:], s]); pm, pp = m, p
        return {"stress": S, "mood": M, "productivity": P, "dates": pd.date_range(start, periods=days)}

    @staticmethod
    def summarize(sim):
        S, M, P = sim["stress"], sim["mood"], sim["productivity"]
        roll = np.stack([S[:, i:i + 3].mean(1) for i in range(S.shape[1] - 2)], 1)
        burn = (roll >= BURN_T).any(1)
        util = (P + 0.8 * M - S).mean(1) - 5 * burn   # decision utility: reward output & mood, penalise stress/burnout
        return {"stress": S.mean(), "mood": M.mean(), "productivity": P.mean(), "burnout_risk": burn.mean(), "utility": util.mean(), "_u": util}

    def recommend(self, daily, scenarios=SCENARIOS, days=7, n_paths=300):
        res = {k: self.summarize(self.simulate(daily, v, days, n_paths)) for k, v in scenarios.items()}
        b = res[list(scenarios)[0]]
        rows = [{"scenario": k, "utility": r["utility"], "Δutility": r["utility"] - b["utility"],
                 "P(better than baseline)": float((r["_u"] > b["_u"]).mean()), "stress": r["stress"], "mood": r["mood"],
                 "productivity": r["productivity"], "burnout_risk": r["burnout_risk"]} for k, r in res.items()]
        return pd.DataFrame(rows).sort_values("utility", ascending=False).reset_index(drop=True)

def explain(rec):
    b = rec[rec.scenario.str.startswith("Baseline")].iloc[0]; top = rec.iloc[0]
    if top.scenario.startswith("Baseline"): return "Your current routine is already the best option among those tested."
    return (f"Recommended: '{top.scenario}'. Over the next 7 days the twin forecasts stress {b.stress:.1f}→{top.stress:.1f}, "
            f"mood {b.mood:.1f}→{top.mood:.1f}, productivity {b.productivity:.1f}→{top.productivity:.1f}, and burnout risk "
            f"{b.burnout_risk:.0%}→{top.burnout_risk:.0%} (better than baseline in {top['P(better than baseline)']:.0%} of simulated futures).")
