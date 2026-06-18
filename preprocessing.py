import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Sample dataset
data = {
    "Age": [20, None, 22, 21],
    "Gender": ["Male", "Female", "Male", "Female"],
    "Salary": [25000, 30000, 50000, 40000]
}

df = pd.DataFrame(data)

print("Original Dataset")
print(df)

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Encode categorical variable
encoder = LabelEncoder()
df["Gender"] = encoder.fit_transform(df["Gender"])

# Scale numerical features
scaler = StandardScaler()
df[["Age", "Salary"]] = scaler.fit_transform(df[["Age", "Salary"]])

print("\nProcessed Dataset")
print(df)