import pandas as pd

# Load your personal dataset
data = pd.read_csv("my_data.csv")

# Display the dataset
print("\nMY PERSONAL DATASET")
print(data)

# Display dataset information
print("\nDATASET INFORMATION")
print(data.info())

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

print("\nCSV SUCCESSFULLY CONNECTED!")
