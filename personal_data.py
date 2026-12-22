import pandas as pd


def load_personal_data():
	# Read your CSV file
	df = pd.read_csv("my_data.csv")

	# Check required columns
	required = [
		"date", "sleep_hours", "study_hours", "coding_hours",
		"exercise_minutes", "workload", "caffeine_cups",
		"screen_hours", "meetings_hours", "social_hours",
		"stress_level", "mood", "productivity"
	]

	missing = [col for col in required if col not in df.columns]

	if missing:
		raise ValueError(f"Missing columns: {missing}")

	# Convert date
	df["date"] = pd.to_datetime(df["date"])

	# Convert personal CSV into the original model format
	df = df.rename(columns={
		"sleep_hours": "sleep",
		"exercise_minutes": "exercise",
		"caffeine_cups": "caffeine",
		"screen_hours": "screen",
		"meetings_hours": "meetings",
		"social_hours": "social",
		"stress_level": "stress"
	})

	# Calculate weekday/weekend
	df["weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)

	# Check numeric values
	numeric_columns = [
		"sleep", "exercise", "caffeine", "screen",
		"meetings", "social", "workload",
		"stress", "mood", "productivity"
	]

	for col in numeric_columns:
		df[col] = pd.to_numeric(df[col], errors="raise")

	# Sort records by date
	df = df.sort_values("date").reset_index(drop=True)

	print("\nPERSONAL DATA LOADED SUCCESSFULLY!")
	print("\nDataset shape:", df.shape)
	print("\nConverted dataset:")
	print(df)

	return df


if __name__ == "__main__":
	load_personal_data()
