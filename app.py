"""Personal Digital Twin Dashboard
Run using: streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib

from habit_tracker import save_habit_entry
from behavior import AnomalyDetector
from twin import DigitalTwin, explain


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Personal Digital Twin",
    layout="wide"
)

st.title("🧬 AI-Driven Personal Digital Twin")


# ==========================================
# 2. LOAD MODEL AND PERSONAL DATA
# ==========================================

model = joblib.load("productivity_model.pkl")


@st.cache_resource
def load():

    from personal_data import load_personal_data

    d = load_personal_data()

    t = DigitalTwin()
    m = t.fit(d)

    anomaly_detector = AnomalyDetector().fit(d)

    return d, t, m, anomaly_detector


daily, twin, metrics, ad = load()


# ==========================================
# 3. PERSONAL CSV DATA
# ==========================================

st.header("My Personal CSV Data")

st.dataframe(
    daily.reset_index(drop=True).set_axis(
        range(1, len(daily) + 1)
    ),
    use_container_width=True
)


# ==========================================
# 4. PRODUCTIVITY TREND
# ==========================================

st.header("My Productivity Trend")

st.line_chart(
    daily.set_index("date")["productivity"]
)


# ==========================================
# 5. PERFORMANCE SUMMARY
# ==========================================

st.header("My Performance Summary")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Productivity",
    f"{daily['productivity'].mean():.1f}"
)

col2.metric(
    "Average Sleep",
    f"{daily['sleep'].mean():.1f} hrs"
)

col3.metric(
    "Average Coding",
    f"{daily['coding_hours'].mean():.1f} hrs"
)


# ==========================================
# 6. HABIT VS PRODUCTIVITY ANALYSIS
# ==========================================

st.header("Habit vs Productivity Analysis")

correlations = daily[
    ["sleep", "coding_hours", "exercise", "productivity"]
].corr()

st.dataframe(correlations.round(2))


# ==========================================
# 7. AI BEHAVIOUR ANOMALY DETECTION
# ==========================================

st.header("AI Behaviour Anomaly Detection")

if os.path.exists("anomaly_results.csv"):

    anomaly_data = pd.read_csv("anomaly_results.csv")

    required_columns = [
        "date",
        "sleep_hours",
        "stress_level",
        "screen_hours",
        "productivity",
        "anomaly"
    ]

    if all(
        column in anomaly_data.columns
        for column in required_columns
    ):

        st.dataframe(
            anomaly_data[required_columns],
            use_container_width=True
        )

        unusual_count = (
            anomaly_data["anomaly"] == "Unusual"
        ).sum()

        st.metric(
            "Unusual Behaviour Days",
            int(unusual_count)
        )

    else:
        st.warning(
            "Anomaly results file is missing required columns."
        )

else:
    st.info("Anomaly results file not found.")


# ==========================================
# 8. DAILY HABIT TRACKER
# ==========================================

st.header("Daily Habit Tracker")

with st.form("habit_form"):

    date = st.date_input(
        "Date",
        key="habit_date"
    )

    sleep = st.number_input(
        "Sleep hours", 0.0, 24.0, 8.0,
        key="habit_sleep"
    )

    study = st.number_input(
        "Study hours", 0.0, 24.0, 4.0,
        key="habit_study"
    )

    coding = st.number_input(
        "Coding hours", 0.0, 24.0, 3.0,
        key="habit_coding"
    )

    exercise = st.number_input(
        "Exercise minutes", 0, 300, 30,
        key="habit_exercise"
    )

    workload = st.number_input(
        "Workload (1-10)", 1, 10, 5,
        key="habit_workload"
    )

    caffeine = st.number_input(
        "Caffeine cups", 0, 10, 1,
        key="habit_caffeine"
    )

    screen = st.number_input(
        "Screen hours", 0.0, 24.0, 6.0,
        key="habit_screen"
    )

    meetings = st.number_input(
        "Meeting hours", 0.0, 24.0, 1.0,
        key="habit_meetings"
    )

    social = st.number_input(
        "Social hours", 0.0, 24.0, 2.0,
        key="habit_social"
    )

    stress = st.number_input(
        "Stress level (1-10)", 1, 10, 3,
        key="habit_stress"
    )

    mood = st.number_input(
        "Mood (1-10)", 1, 10, 8,
        key="habit_mood"
    )

    productivity = st.number_input(
        "Productivity (0-100)", 0, 100, 70,
        key="habit_productivity"
    )

    save_button = st.form_submit_button(
        "Save Daily Habits"
    )


if save_button:

    habit = {
        "date": str(date),
        "sleep_hours": sleep,
        "study_hours": study,
        "coding_hours": coding,
        "exercise_minutes": exercise,
        "workload": workload,
        "caffeine_cups": caffeine,
        "screen_hours": screen,
        "meetings_hours": meetings,
        "social_hours": social,
        "stress_level": stress,
        "mood": mood,
        "productivity": productivity
    }

    result = save_habit_entry(habit)

    if result:
        st.success("Daily habits saved successfully!")

    else:
        st.warning(
            "An entry for this date already exists!"
        )


# ==========================================
# 9. AI PRODUCTIVITY PREDICTION
# ==========================================

st.header("AI Productivity Prediction")

st.write(
    "Enter your daily habits to predict your productivity."
)

with st.form("prediction_form"):

    p_sleep = st.number_input(
        "Sleep hours", 0.0, 24.0, 8.0,
        key="predict_sleep"
    )

    p_study = st.number_input(
        "Study hours", 0.0, 24.0, 4.0,
        key="predict_study"
    )

    p_coding = st.number_input(
        "Coding hours", 0.0, 24.0, 3.0,
        key="predict_coding"
    )

    p_exercise = st.number_input(
        "Exercise minutes", 0, 300, 30,
        key="predict_exercise"
    )

    p_workload = st.number_input(
        "Workload (1-10)", 1, 10, 5,
        key="predict_workload"
    )

    p_caffeine = st.number_input(
        "Caffeine cups", 0, 10, 1,
        key="predict_caffeine"
    )

    p_screen = st.number_input(
        "Screen hours", 0.0, 24.0, 6.0,
        key="predict_screen"
    )

    p_meetings = st.number_input(
        "Meeting hours", 0.0, 24.0, 1.0,
        key="predict_meetings"
    )

    p_social = st.number_input(
        "Social hours", 0.0, 24.0, 2.0,
        key="predict_social"
    )

    p_stress = st.number_input(
        "Stress level (1-10)", 1, 10, 3,
        key="predict_stress"
    )

    p_mood = st.number_input(
        "Mood (1-10)", 1, 10, 8,
        key="predict_mood"
    )

    predict_button = st.form_submit_button(
        "Predict Productivity"
    )


if predict_button:

    input_data = pd.DataFrame([[
        p_sleep,
        p_study,
        p_coding,
        p_exercise,
        p_workload,
        p_caffeine,
        p_screen,
        p_meetings,
        p_social,
        p_stress,
        p_mood
    ]], columns=[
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
    ])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Productivity: {prediction:.2f} / 100"
    )

    st.subheader("Habit Improvement Suggestions")

    improved_data = input_data.copy()

    improved_data["sleep_hours"] = min(
        p_sleep + 1, 9
    )

    improved_data["coding_hours"] = min(
        p_coding + 1, 8
    )

    improved_data["stress_level"] = max(
        p_stress - 1, 1
    )

    improved_prediction = model.predict(
        improved_data
    )[0]

    st.metric(
        "Improved Productivity Estimate",
        f"{improved_prediction:.2f} / 100",
        f"{improved_prediction - prediction:+.2f}"
    )

    st.subheader("Productivity Comparison")

    comparison = pd.DataFrame({
        "Type": ["Original", "Improved"],
        "Productivity": [
            prediction,
            improved_prediction
        ]
    })

    st.bar_chart(
        comparison.set_index("Type")
    )


# ==========================================
# 10. PERSONAL RECOMMENDATIONS
# ==========================================

st.header("My Personal Recommendations")

avg_sleep = daily["sleep"].mean()
avg_productivity = daily["productivity"].mean()

if avg_sleep < 7:

    st.warning(
        "Try improving your sleep duration."
    )

if avg_productivity < 60:

    st.info(
        "Try setting small daily productivity goals."
    )

if avg_sleep >= 7 and avg_productivity >= 60:

    st.success(
        "Your current habits look good. Maintain consistency!"
    )


# ==========================================
# 11. DIGITAL TWIN FORECAST AND WHAT-IF
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "Forecast & what-if",
    "Decision support",
    "Anomalies & model quality"
])


with tab1:

    st.sidebar.header(
        "Design a plan (change vs current habits)"
    )

    delta = {
        "sleep": st.sidebar.slider(
            "Sleep (h)", -2.0, 2.0, 0.0, 0.5
        ),

        "exercise": st.sidebar.slider(
            "Exercise (min)", -20, 60, 0, 5
        ),

        "caffeine": st.sidebar.slider(
            "Caffeine (cups)", -3, 3, 0
        ),

        "meetings": st.sidebar.slider(
            "Meetings (h)", -3.0, 3.0, 0.0, 0.5
        ),

        "screen": st.sidebar.slider(
            "Screen time (h)", -4.0, 4.0, 0.0, 0.5
        ),

        "workload": st.sidebar.slider(
            "Workload", -3.0, 3.0, 0.0, 0.5
        ),

        "social": st.sidebar.slider(
            "Social (h)", -2.0, 2.0, 0.0, 0.5
        )
    }

    a = twin.simulate(daily, {})
    b = twin.simulate(daily, delta)

    sa = twin.summarize(a)
    sb = twin.summarize(b)

    columns = st.columns(4)

    for col, key in zip(
        columns,
        ["stress", "mood", "productivity", "burnout_risk"]
    ):

        col.metric(
            key,

            f"{sb[key]:.2f}"
            if key != "burnout_risk"
            else f"{sb[key]:.0%}",

            f"{sb[key] - sa[key]:+.2f}",

            delta_color=(
                "inverse"
                if key in ("stress", "burnout_risk")
                else "normal"
            )
        )

    for key in [
        "stress",
        "mood",
        "productivity"
    ]:

        df = pd.DataFrame(
            {
                "Current habits": a[key].mean(0),
                "Your plan": b[key].mean(0)
            },
            index=a["dates"]
        )

        st.subheader(
            f"7-day {key} forecast"
        )

        st.line_chart(df)


with tab2:

    rec = twin.recommend(daily)

    st.success(explain(rec))

    st.dataframe(
        rec.round(3),
        use_container_width=True
    )


with tab3:

    an = ad.detect(daily)

    st.write("Flagged days")

    st.dataframe(
        an[an.anomaly].round(2),
        use_container_width=True
    )

    st.json(metrics)


# ==========================================
# 12. SAVED HABIT HISTORY
# ==========================================

st.header("My Saved Habit History")

if os.path.exists("habit_log.csv"):

    habit_history = pd.read_csv(
        "habit_log.csv"
    )

    st.dataframe(
        habit_history,
        use_container_width=True
    )

else:

    habit_history = pd.DataFrame()

    st.info(
        "No habit records found yet."
    )


# ==========================================
# 13. REAL HABIT TRENDS
# ==========================================

if not habit_history.empty:

    habit_history["date"] = pd.to_datetime(
        habit_history["date"]
    )

    habit_history = habit_history.sort_values(
        "date"
    )

    st.header("My Real Habit Trends")

    st.write("Sleep Trend")

    st.line_chart(
        habit_history.set_index("date")["sleep_hours"]
    )

    st.write("Coding Trend")

    st.line_chart(
        habit_history.set_index("date")["coding_hours"]
    )

    st.write("Productivity Trend")

    st.line_chart(
        habit_history.set_index("date")["productivity"]
    )


    # ======================================
    # 14. HABIT PERFORMANCE ANALYSIS
    # ======================================

    st.header("My Habit Performance Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Sleep",
        f"{habit_history['sleep_hours'].mean():.1f} hours"
    )

    col2.metric(
        "Average Coding",
        f"{habit_history['coding_hours'].mean():.1f} hours"
    )

    col3.metric(
        "Average Productivity",
        f"{habit_history['productivity'].mean():.1f}/100"
    )


    # ======================================
    # 15. WEEKLY PRODUCTIVITY SUMMARY
    # ======================================

    st.header("Weekly Productivity Summary")

    weekly_summary = habit_history.resample(
        "W",
        on="date"
    )["productivity"].mean()

    st.bar_chart(weekly_summary)


    # ======================================
    # 16. DAILY PERFORMANCE RATING
    # ======================================

    st.header("Daily Performance Rating")

    def rate_performance(score):

        if score >= 80:
            return "Excellent"

        elif score >= 60:
            return "Good"

        elif score >= 40:
            return "Average"

        else:
            return "Needs Improvement"


    habit_history["performance_rating"] = (
        habit_history["productivity"].apply(
            rate_performance
        )
    )

    st.dataframe(
        habit_history[
            ["date", "productivity", "performance_rating"]
        ],
        use_container_width=True
    )


    # ======================================
    # 17. PERSONAL IMPROVEMENT RECOMMENDATIONS
    # ======================================

    st.header("My Personal Improvement Recommendations")

    avg_sleep = habit_history["sleep_hours"].mean()

    avg_coding = habit_history["coding_hours"].mean()

    avg_stress = habit_history["stress_level"].mean()

    avg_productivity = habit_history["productivity"].mean()


    if avg_sleep < 7:

        st.warning(
            "Try getting at least 7 hours of sleep."
        )

    if avg_coding < 2:

        st.info(
            "Try adding more focused coding practice."
        )

    if avg_stress > 7:

        st.warning(
            "Consider reducing stress and taking breaks."
        )

    if avg_productivity < 60:

        st.info(
            "Set small, achievable daily productivity goals."
        )

    if (
        avg_sleep >= 7
        and avg_coding >= 2
        and avg_stress <= 7
        and avg_productivity >= 60
    ):

        st.success(
            "Your recorded habits look good. Keep maintaining consistency!"
        )


    # ======================================
    # 18. HABIT COMPARISON
    # ======================================

    st.header("My Habit Comparison")

    habit_comparison = pd.DataFrame({
        "Habit": [
            "Sleep (hours)",
            "Coding (hours)",
            "Exercise (minutes)"
        ],

        "Average": [
            habit_history["sleep_hours"].mean(),
            habit_history["coding_hours"].mean(),
            habit_history["exercise_minutes"].mean()
        ]
    })

    st.bar_chart(
        habit_comparison.set_index("Habit")
    )


    # ======================================
    # 19. DOWNLOAD HABIT DATA
    # ======================================

    st.header("Download My Habit Data")

    csv_data = habit_history.to_csv(
        index=False
    )

    st.download_button(
        label="Download Habit History",
        data=csv_data,
        file_name="my_habit_history.csv",
        mime="text/csv"
    )


    # ======================================
    # 20. DAILY GOAL TRACKER
    # ======================================

    st.header("Daily Goal Tracker")

    latest = habit_history.iloc[-1]

    st.write(
        "Based on your latest saved entry:"
    )

    st.metric(
        "Sleep Goal (7 hours)",
        f"{latest['sleep_hours']} / 7 hours"
    )

    st.metric(
        "Coding Goal (2 hours)",
        f"{latest['coding_hours']} / 2 hours"
    )

    st.metric(
        "Exercise Goal (30 minutes)",
        f"{latest['exercise_minutes']} / 30 minutes"
    )


    # ======================================
    # 21. CURRENT PRODUCTIVITY LEVEL
    # ======================================

    st.header("My Current Productivity Level")

    latest_score = latest["productivity"]

    if latest_score >= 80:

        st.success(
            "Excellent Productivity 🚀"
        )

    elif latest_score >= 60:

        st.info(
            "Good Productivity 👍"
        )

    elif latest_score >= 40:

        st.warning(
            "Moderate Productivity"
        )

    else:

        st.error(
            "Low Productivity - Focus on improvement"
        )


    # ======================================
    # 22. PRODUCTIVITY HISTORY
    # ======================================

    st.header("My Productivity History")

    productivity_history = habit_history[
        [
            "date",
            "productivity",
            "sleep_hours",
            "coding_hours",
            "exercise_minutes"
        ]
    ].copy()

    productivity_history.insert(
        0,
        "S.No",
        range(1, len(productivity_history) + 1)
    )

    productivity_history["date"] = (
        productivity_history["date"].dt.strftime("%Y-%m-%d")
    )

    st.dataframe(
        productivity_history,
        use_container_width=True
    )
    # AI Feature Importance
st.header("AI Model Explainability")

importance = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=True
)

st.bar_chart(
    importance.set_index("Feature")
)