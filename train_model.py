import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import joblib

# Load training dataset
df = pd.read_csv("training_data.csv")

# Select input features
features = [
    "sleep_hours",
    "study_hours",
    "coding_hours",
    "exercise_minutes",
    "workload",
    "caffeine_cups",
    "screen_hours",
    "meetings_hours",
    "social_hours",
    "stress_level",
    "mood"
]

X = df[features]

# Target variable
y = df["productivity"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
# Create model with hyperparameter tuning
from sklearn.model_selection import GridSearchCV

parameter_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    parameter_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

model = grid_search.best_estimator_

print("Best Parameters:", grid_search.best_params_)

# Train model
model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

# Display evaluation report
print("\n===== AI MODEL EVALUATION =====")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")
print("===============================\n")

# Save model
joblib.dump(model, "productivity_model.pkl")
# Feature importance analysis
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.to_string(index=False))

print("Model trained and saved successfully!")