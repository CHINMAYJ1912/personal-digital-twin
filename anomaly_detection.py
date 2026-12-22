import pandas as pd
from sklearn.ensemble import IsolationForest

# Load dataset
df = pd.read_csv("training_data.csv")

# Select behaviour features
features = [
    "sleep_hours",
    "stress_level",
    "screen_hours",
    "productivity"
]

X = df[features]

# Create anomaly detection model
model = IsolationForest(
    contamination=0.05,
    random_state=42
)

# Detect unusual patterns
df["anomaly"] = model.fit_predict(X)

# Convert results
df["anomaly"] = df["anomaly"].map({
    1: "Normal",
    -1: "Unusual"
})

# Display results
print(df[["date"] + features + ["anomaly"]])

# Save results
df.to_csv("anomaly_results.csv", index=False)

print("\nAnomaly detection completed!")