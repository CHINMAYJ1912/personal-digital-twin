 # Personal Digital Twin

## AI-Based Personal Productivity Monitoring and Prediction System

### 1. Abstract

The Personal Digital Twin is an AI/ML-based application designed to monitor personal habits, analyse productivity patterns, predict productivity scores, and provide personalised recommendations.

The system uses machine learning to understand relationships between daily activities and productivity. It provides an interactive dashboard built using Streamlit.

### 2. Problem Statement

People often struggle to understand how their daily habits affect productivity. This project aims to develop an intelligent system that analyses personal behavioural data and provides useful productivity predictions and insights.

### 3. Objectives

- Monitor daily habits and activities.
- Predict productivity using machine learning.
- Identify unusual behavioural patterns.
- Analyse important productivity factors.
- Provide personalised recommendations.
- Simulate possible changes using a Digital Twin approach.

### 4. Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / Streamlit charts
- Joblib
- CSV datasets

### 5. Machine Learning Algorithms

- **Random Forest Regressor:** Used to predict productivity scores based on personal activity data.
- **Isolation Forest:** Used for detecting unusual behavioural patterns.
- **GridSearchCV:** Used for hyperparameter tuning to improve model performance.

### 6. Input Features

The model considers:

- Sleep hours
- Study hours
- Coding hours
- Exercise minutes
- Workload
- Caffeine consumption
- Screen time
- Meeting hours
- Social hours
- Stress level
- Mood

### 7. Model Evaluation

Initial model evaluation:

| Metric | Result |
| --- | ---: |
| MAE | 8.11 |
| MSE | 91.35 |
| RMSE | 9.56 |
| R² | 0.6806 |

After hyperparameter tuning, the R² score improved to 0.6934.

### 8. Feature Importance

The initial Random Forest model identified these important features:

1. Mood
2. Coding hours
3. Study hours
4. Stress level
5. Sleep hours

These values represent model-specific feature importance, not proven causal effects.

### 9. Main Application Features

- Interactive productivity dashboard
- Daily habit tracker
- AI productivity prediction
- Productivity comparison
- Personal recommendations
- Forecast and what-if simulations
- Decision support
- Anomaly detection
- AI model explainability
- Habit history and visualisations

### 10. Conclusion

The Personal Digital Twin demonstrates how artificial intelligence and machine learning can be applied to personal productivity monitoring.

The application combines behavioural data, predictive modelling, anomaly detection, and interactive visualisation to provide insights into daily productivity.

### 11. Future Scope

- Integration with wearable devices.
- Real-time activity monitoring.
- More advanced predictive algorithms.
- Improved personalised recommendations.
- Mobile application integration.
- Continuous learning from real user data.

### 12. Project Status

The application has been developed and its major dashboard features have been tested. Further validation using larger real-world datasets is required to establish reliable predictive performance.
