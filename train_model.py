"""
train_model.py
Generates a synthetic student placement dataset and trains a
RandomForestClassifier to predict placement outcome.
Run this once to (re)create student_placement_data.csv and placement_model.pkl
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

np.random.seed(42)

N = 600

cgpa = np.round(np.random.uniform(5.0, 10.0, N), 2)
communication = np.random.randint(1, 11, N)
resume_score = np.random.randint(1, 11, N)
coding_score = np.random.randint(1, 11, N)
attendance = np.random.randint(40, 101, N)
internships = np.random.randint(0, 4, N)

# Weighted score to decide placement (with some noise so it isn't trivially linear)
score = (
    cgpa * 1.6
    + communication * 0.9
    + resume_score * 0.8
    + coding_score * 1.3
    + attendance * 0.07
    + internships * 1.5
    + np.random.normal(0, 3.5, N)
)

threshold = np.percentile(score, 45)  # roughly 55% placement rate
placed = (score > threshold).astype(int)

df = pd.DataFrame({
    "CGPA": cgpa,
    "Communication_Skills": communication,
    "Resume_Score": resume_score,
    "Coding_Score": coding_score,
    "Attendance": attendance,
    "Internships": internships,
    "Placed": placed,
})

df.to_csv("student_placement_data.csv", index=False)
print(f"Saved dataset with {len(df)} rows -> student_placement_data.csv")
print(df["Placed"].value_counts())

X = df.drop("Placed", axis=1)
y = df["Placed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200, max_depth=8, random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

with open("placement_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nModel saved -> placement_model.pkl")
