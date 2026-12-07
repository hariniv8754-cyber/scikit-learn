
import os
import pandas as pd
import joblib
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Dataset URL
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"

# Load dataset
columns = [
    "variance",
    "skewness",
    "curtosis",
    "entropy",
    "class"
]

if os.path.exists("data/banknote.csv"):
    df = pd.read_csv("data/banknote.csv")
else:
    df = pd.read_csv(url, header=None, names=columns)
    df.to_csv("data/banknote.csv", index=False)

print("Dataset Loaded Successfully")
print(df.head())

# Separate features and target
X = df[columns[:-1]]
y = df["class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(
        kernel="rbf",
        probability=True,
        random_state=42
    ))
])

# Train model
pipeline.fit(X_train, y_train)

# Predictions
y_pred = pipeline.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model and metadata
model_bundle = {
    "pipeline": pipeline,
    "features": columns[:-1],
    "model_version": "1.0.0",
    "sklearn_version": sklearn.__version__
}

joblib.dump(model_bundle, "models/model.joblib")

print("\nModel saved successfully!")
print("Location: models/model.joblib")
print("Model Version: 1.0.0")
