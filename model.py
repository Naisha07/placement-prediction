import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("model.py started")

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv("placementdata.csv")
print("Dataset loaded successfully")

# ---------------------------
# Encode categorical columns
# ---------------------------
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

print("Categorical columns encoded")

# ---------------------------
# Features and target
# ---------------------------
if "PlacementStatus" not in df.columns:
    raise ValueError("Column 'PlacementStatus' not found in dataset")

X = df.drop("PlacementStatus", axis=1)
y = df["PlacementStatus"]

# ---------------------------
# Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train-test split completed")

# ---------------------------
# Models to compare
# ---------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

accuracies = {}
best_model = None
best_accuracy = 0

# ---------------------------
# Train & evaluate models
# ---------------------------
print("\nModel Comparison:")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    accuracies[name] = acc
    print(f"{name}: {acc:.4f}")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model

print("\nBest Model:", max(accuracies, key=accuracies.get))

# ---------------------------
# Save model & accuracies
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "placement_model.pkl"), "wb") as f:
    pickle.dump(best_model, f)

with open(os.path.join(BASE_DIR, "model_accuracies.pkl"), "wb") as f:
    pickle.dump(accuracies, f)

print("Model and accuracies saved successfully")
print("model.py finished")
