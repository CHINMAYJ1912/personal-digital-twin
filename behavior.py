"""Behaviour models: next-activity prediction and daily anomaly detection."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from data import ACTS

class NextActivityModel:
    """Predict the activity in hour t from the previous 2 hours + daily context."""
    def __init__(self): self.idx = {a: i for i, a in enumerate(ACTS)}; self.clf = RandomForestClassifier(150, min_samples_leaf=3, random_state=0, n_jobs=-1)
    def _xy(self, daily, hourly):
        a = hourly.activity.map(self.idx).values; day = hourly.date.values
        ctx = daily.set_index("date").loc[hourly.date, ["weekend", "workload", "meetings", "sleep", "exercise"]].values
        X = np.column_stack([hourly.hour.values[2:], a[:-2], a[1:-1], ctx[2:]]); return X, a[2:], hourly.hour.values[2:], ctx[2:, 0]
    def fit_eval(self, daily, hourly, split=0.8):
        X, y, hr, wk = self._xy(daily, hourly); c = int(len(y) * split)
        self.clf.fit(X[:c], y[:c]); p = self.clf.predict(X[c:])
        tab = pd.DataFrame({"h": hr[:c], "w": wk[:c], "y": y[:c]}).groupby(["h", "w"]).y.agg(lambda s: s.mode()[0])
        base = np.array([tab.get((h, w), 0) for h, w in zip(hr[c:], wk[c:])])
        return {"accuracy": accuracy_score(y[c:], p), "macro_f1": f1_score(y[c:], p, average="macro"),
                "baseline_accuracy(hour+weekend mode)": accuracy_score(y[c:], base)}

class AnomalyDetector:
    cols = ["sleep", "caffeine", "exercise", "screen", "meetings", "workload", "social", "stress", "mood", "productivity"]
    def fit(self, daily, contamination=0.04):
        self.sc = StandardScaler().fit(daily[self.cols]); Z = self.sc.transform(daily[self.cols])
        self.iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=0).fit(Z); return self
    def detect(self, daily):
        Z = self.sc.transform(daily[self.cols]); flag = self.iso.predict(Z) == -1
        top = [self.cols[int(np.argmax(np.abs(z)))] + f" ({z[np.argmax(np.abs(z))]:+.1f}σ)" for z in Z]
        return pd.DataFrame({"date": daily.date, "anomaly": flag, "score": -self.iso.score_samples(Z), "main_driver": top})
    def evaluate(self, daily):
        f = self.detect(daily).anomaly.values; y = daily.is_anomaly.values
        return {"precision": precision_score(y, f), "recall": recall_score(y, f), "f1": f1_score(y, f)}
