import pandas as pd
import numpy as np

np.random.seed(42)

days = 100

data = {
	"date": pd.date_range(
		start="2026-09-13",
		periods=days
	),
	"sleep_hours": np.random.uniform(5, 9, days).round(1),
	"study_hours": np.random.uniform(1, 6, days).round(1),
	"coding_hours": np.random.uniform(0, 5, days).round(1),
	"exercise_minutes": np.random.randint(0, 90, days),
	"workload": np.random.randint(1, 10, days),
	"caffeine_cups": np.random.randint(0, 5, days),
	"screen_hours": np.random.uniform(2, 12, days).round(1),
	"meetings_hours": np.random.uniform(0, 4, days).round(1),
	"social_hours": np.random.uniform(0, 4, days).round(1),
	"stress_level": np.random.randint(1, 11, days),
	"mood": np.random.randint(1, 11, days),
}

df = pd.DataFrame(data)

df["productivity"] = (
	df["sleep_hours"] * 5
	+ df["study_hours"] * 4
	+ df["coding_hours"] * 5
	+ df["mood"] * 2
	- df["stress_level"] * 2
).clip(0, 100).round(1)

df.to_csv("training_data.csv", index=False)

print("100-day dataset generated successfully!")
print(df.head())
print("Dataset shape:", df.shape)
