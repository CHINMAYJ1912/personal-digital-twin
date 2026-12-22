import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import generate_daily, generate_hourly
from behavior import NextActivityModel, AnomalyDetector
from twin import DigitalTwin, explain, OUT

daily = generate_daily(); hourly = generate_hourly(daily)
daily.to_csv("results/daily_data.csv", index=False)
twin = DigitalTwin(); m_twin = twin.fit(daily)
m_act = NextActivityModel().fit_eval(daily, hourly)
ad = AnomalyDetector().fit(daily); m_ano = ad.evaluate(daily)
rec = twin.recommend(daily); rec.to_csv("results/recommendations.csv", index=False)
json.dump({"twin": m_twin, "next_activity": m_act, "anomaly": m_ano}, open("results/metrics.json", "w"), indent=2)

print("\n== Twin state forecasting (hold-out = last 20% days) ==")
print(pd.DataFrame(m_twin).T.round(3).to_string())
print("\n== Next-activity prediction ==", {k: round(v, 3) for k, v in m_act.items()})
print("== Anomaly detection ==", {k: round(v, 3) for k, v in m_ano.items()})
print("\n== Decision support: ranked 7-day interventions ==")
print(rec.round(3).to_string(index=False)); print("\n" + explain(rec))

# plots
fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for a, t in zip(ax, OUT):
    d, _, y, p = twin.holdout[t]; a.plot(d, y, label="actual"); a.plot(d, p, "--", label="twin prediction"); a.set_ylabel(t)
ax[0].legend(); ax[0].set_title("Digital twin vs reality on unseen days"); plt.tight_layout(); plt.savefig("results/forecast.png", dpi=120); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, t in zip(ax, OUT):
    imp = twin.importance(t).head(7)[::-1]; a.barh(imp.index, imp.values); a.set_title(f"What drives {t}")
plt.tight_layout(); plt.savefig("results/explainability.png", dpi=120); plt.close()
r = rec.iloc[::-1]; fig, ax = plt.subplots(figsize=(9, 5)); ax.barh([s[:38] for s in r.scenario], r["Δutility"], color=["g" if v >= 0 else "r" for v in r["Δutility"]])
ax.set_title("What-if: utility change vs current habits (7-day horizon)"); plt.tight_layout(); plt.savefig("results/whatif.png", dpi=120); plt.close()
an = ad.detect(daily); fig, ax = plt.subplots(figsize=(10, 3)); ax.plot(daily.date, daily.sleep, lw=.8)
ax.scatter(an[an.anomaly].date, daily[an.anomaly].sleep, c="r", label="flagged anomaly"); ax.set_ylabel("sleep (h)"); ax.legend(); plt.tight_layout(); plt.savefig("results/anomalies.png", dpi=120); plt.close()
