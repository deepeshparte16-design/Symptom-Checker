"""
Train a small educational symptom classifier.
IMPORTANT: This toy dataset is not clinically validated and must not be used
to diagnose, treat, or rule out any medical condition.
"""
import csv
import os
import pickle
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(__file__)
DATA_FILE = os.path.join(ROOT, "symptom_dataset.csv")
MODEL_FILE = os.path.join(ROOT, "disease_model.pkl")

symptom_lists = []
labels = []

with open(DATA_FILE, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    for row in reader:
        symptoms = [item.strip() for item in row["symptoms"].split("|") if item.strip()]
        symptom_lists.append(symptoms)
        labels.append(row["disease"])

encoder = MultiLabelBinarizer()
X = encoder.fit_transform(symptom_lists)

model = RandomForestClassifier(
    n_estimators=120,
    random_state=42,
    class_weight="balanced"
)
model.fit(X, labels)

with open(MODEL_FILE, "wb") as file:
    pickle.dump({"model": model, "symptom_encoder": encoder}, file)

print("Model trained successfully.")
print("Supported symptoms:", ", ".join(encoder.classes_))
