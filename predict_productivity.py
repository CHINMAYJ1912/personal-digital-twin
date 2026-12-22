import joblib
import pandas as pd

# Load trained model
model = joblib.load("productivity_model.pkl")

print("Enter your daily habits:")

sleep = float(input("Sleep hours: "))
study = float(input("Study hours: "))
coding = float(input("Coding hours: "))
exercise = float(input("Exercise minutes: "))
workload = float(input("Workload (1-10): "))
caffeine = float(input("Caffeine cups: "))
screen = float(input("Screen hours: "))
meetings = float(input("Meeting hours: "))
social = float(input("Social hours: "))
stress = float(input("Stress level (1-10): "))
mood = float(input("Mood (1-10): "))

# Prepare input
input_data = pd.DataFrame([[
    sleep, study, coding, exercise, workload,
    caffeine, screen, meetings, social, stress, mood
]], columns=[
    "sleep_hours", "study_hours", "coding_hours",
    "exercise_minutes", "workload", "caffeine_cups",
    "screen_hours", "meetings_hours", "social_hours",
    "stress_level", "mood"
])

# Predict productivity
prediction = model.predict(input_data)[0]

print("\nPredicted Productivity:", round(prediction, 2), "/ 100")