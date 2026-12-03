from flask import Flask, render_template, request
import pickle
import os
import re

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "disease_model.pkl")
with open(MODEL_PATH, "rb") as file:
    model_data = pickle.load(file)

model = model_data["model"]
symptom_encoder = model_data["symptom_encoder"]
known_symptoms = set(symptom_encoder.classes_)

def clean_symptoms(raw_text):
    # Accept symptoms separated by commas.
    parts = re.split(r",|;", raw_text.lower())
    return [p.strip().replace(" ", "_") for p in parts if p.strip()]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    message = None
    entered = ""

    if request.method == "POST":
        entered = request.form.get("symptoms", "")
        symptoms = clean_symptoms(entered)
        valid_symptoms = [s for s in symptoms if s in known_symptoms]
        unknown_symptoms = [s.replace("_", " ") for s in symptoms if s not in known_symptoms]

        if not symptoms:
            message = "Please type at least one symptom."
        elif not valid_symptoms:
            message = "I could not match those words. Try symptoms from the examples below."
        else:
            vector = symptom_encoder.transform([valid_symptoms])
            prediction = model.predict(vector)[0]
            probabilities = model.predict_proba(vector)[0]
            confidence = round(float(max(probabilities)) * 100, 1)
            if unknown_symptoms:
                message = "Not recognised: " + ", ".join(unknown_symptoms)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        message=message,
        entered=entered
    )

if __name__ == "__main__":
    app.run(debug=True)
