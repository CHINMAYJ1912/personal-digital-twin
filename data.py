"""Synthetic personal-behaviour data (privacy-safe stand-in for wearable/phone/calendar logs)."""
import numpy as np, pandas as pd

ACTS = ["sleep", "work", "meeting", "exercise", "leisure", "social", "commute", "meal"]

def generate_daily(n_days=365, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows, ps, pc = [], 4.0, 1.5
    for d in dates:
        wk = int(d.dayofweek >= 5)
        workload = np.clip(rng.normal(2.5 if wk else 6.5, 1.5), 0, 10)
        meetings = 0.0 if wk else np.clip(rng.normal(1.5 + 0.15 * workload, 0.9), 0, 6)
        anomaly = int(rng.random() < 0.03)
        sleep = np.clip(rng.normal(7 + 0.7 * wk - 0.15 * pc - 0.12 * (ps - 4), 0.8), 3, 10)
        if anomaly: sleep = rng.uniform(2.5, 4.0)
        caffeine = float(np.clip(np.round(rng.normal(1.2 + 0.25 * max(ps - 4, 0) + 0.3 * max(7 - sleep, 0), 0.8)), 0, 6))
        exercise = float(np.clip(rng.normal(40 if wk else 25, 20), 0, 120) * (rng.random() > 0.3))
        screen = np.clip(rng.normal(6 + 0.25 * workload + wk, 1.2), 2, 14)
        social = np.clip(rng.normal(2.5 if wk else 1.0, 0.9), 0, 6)
        steps = int(max(1500, 3000 + exercise * 90 + rng.normal(0, 1500)))
        stress = np.clip(1.5 + 0.4 * workload + 0.35 * meetings + 0.25 * caffeine - 0.5 * (sleep - 7)
                         - 0.02 * exercise - 0.2 * social + 0.3 * (ps - 4) + 0.1 * (screen - 7)
                         + 2 * anomaly + rng.normal(0, 0.5), 0, 10)
        mood = np.clip(6.5 + 0.4 * (sleep - 7) + 0.012 * exercise + 0.3 * social - 0.35 * (stress - 4) + rng.normal(0, 0.5), 0, 10)
        prod = np.clip(4.5 + 0.15 * workload + 0.35 * (sleep - 7) - 0.25 * (stress - 4) - 0.3 * meetings
                       + 0.012 * exercise - 0.15 * max(screen - 8, 0) + rng.normal(0, 0.5), 0, 10)
        rows.append(dict(date=d, weekend=wk, sleep=sleep, caffeine=caffeine, exercise=exercise, screen=screen,
                         meetings=meetings, workload=workload, social=social, steps=steps,
                         stress=stress, mood=mood, productivity=prod, is_anomaly=anomaly))
        ps, pc = stress, caffeine
    return pd.DataFrame(rows)

def _sample_activity(h, r, rng):
    wake = int(round(r.sleep)) - 1
    if h < wake or (h == 23 and rng.random() < 0.5): return "sleep"
    wk = r.weekend
    if wk:
        p = {"leisure": .4, "social": .3, "exercise": r.exercise / 240, "meal": .1 if h in (8, 13, 19) else .02, "work": .05 + .02 * r.workload}
    elif h in (7, 8):
        p = {"meal": .35, "commute": .5, "leisure": .1, "exercise": r.exercise / 300}
    elif h in (9, 10, 11, 14, 15, 16, 17):
        pm = r.meetings / 8
        p = {"meeting": pm, "work": 1 - pm - .05, "meal": .05}
    elif h in (12, 13):
        p = {"meal": .6, "work": .2, "leisure": .2}
    elif h in (18, 19):
        p = {"commute": .3, "exercise": r.exercise / 120, "meal": .3, "social": .1, "leisure": .15}
    else:
        p = {"leisure": .55, "social": .15 * (1 + r.social / 3), "work": .04 * r.workload, "meal": .05}
    acts = list(p); w = np.array([max(p[a], 1e-6) for a in acts]); w /= w.sum()
    return rng.choice(acts, p=w)

def generate_hourly(daily, seed=7):
    rng = np.random.default_rng(seed)
    out = [dict(date=r.date, hour=h, activity=_sample_activity(h, r, rng)) for r in daily.itertuples() for h in range(24)]
    return pd.DataFrame(out)
