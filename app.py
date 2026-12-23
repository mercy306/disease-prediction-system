from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load the saved machine learning model
saved_data = joblib.load("disease_model.pkl")

model = saved_data["model"]
symptoms = saved_data["symptoms"]

# Preload deduplicated training symptom matrix for co-occurring symptom suggestions
_train_df = pd.read_csv("dataset/Training.csv").dropna(axis=1, how="all").drop_duplicates()
_symptom_matrix = _train_df[symptoms]

MIN_RECOMMENDED_SYMPTOMS = 3
CONFIDENCE_THRESHOLD = 50.0


def get_related_symptoms(selected, limit=10):
    """Return the most common co-occurring symptoms from Training.csv."""
    valid = [s for s in selected if s in symptoms]
    if not valid:
        counts = _symptom_matrix.sum().sort_values(ascending=False)
        return counts.head(limit).index.tolist()

    mask = (_symptom_matrix[valid] == 1).all(axis=1)
    subset = _symptom_matrix[mask]
    if subset.empty:
        mask = (_symptom_matrix[valid] == 1).any(axis=1)
        subset = _symptom_matrix[mask]

    if subset.empty:
        return []

    counts = subset.drop(columns=valid).sum()
    counts = counts[counts > 0].sort_values(ascending=False)
    return counts.head(limit).index.tolist()


@app.route("/")
def home():
    return render_template("index.html", symptoms=symptoms)


@app.route("/suggest_symptoms", methods=["POST"])
def suggest_symptoms():
    payload = request.get_json(silent=True) or {}
    selected_symptoms = payload.get("symptoms", [])
    suggestions = get_related_symptoms(selected_symptoms, limit=5)
    return jsonify({"suggestions": suggestions})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    selected_symptoms = payload.get("symptoms", [])

    input_data = [0] * len(symptoms)
    valid_count = 0

    for symptom in selected_symptoms:
        if symptom in symptoms:
            index = symptoms.index(symptom)
            if input_data[index] == 0:
                input_data[index] = 1
                valid_count += 1

    if valid_count < MIN_RECOMMENDED_SYMPTOMS:
        return jsonify({
            "error": (
                f"Please select at least {MIN_RECOMMENDED_SYMPTOMS} symptoms "
                f"({valid_count}/{MIN_RECOMMENDED_SYMPTOMS} selected) to get a reliable prediction."
            ),
            "suggestions": get_related_symptoms(selected_symptoms, limit=10)
        }), 400

    input_df = pd.DataFrame([input_data], columns=symptoms)

    prediction = model.predict(input_df)
    probabilities = model.predict_proba(input_df)

    top_indices = probabilities[0].argsort()[::-1][:5]

    results = []
    for index in top_indices:
        results.append({
            "disease": model.classes_[index],
            "probability": round(float(probabilities[0][index]) * 100, 2)
        })

    top_probability = results[0]["probability"]
    is_confident = valid_count >= MIN_RECOMMENDED_SYMPTOMS and top_probability >= CONFIDENCE_THRESHOLD

    warning = None
    if valid_count < MIN_RECOMMENDED_SYMPTOMS:
        warning = (
            f"Only {valid_count} symptom(s) selected. Please select at least "
            f"{MIN_RECOMMENDED_SYMPTOMS} symptoms for a more reliable prediction."
        )
    elif top_probability < CONFIDENCE_THRESHOLD:
        warning = (
            f"Low confidence ({top_probability}%). Select additional symptoms "
            "to narrow down the prediction."
        )

    return jsonify({
        "prediction": prediction[0],
        "top_probability": top_probability,
        "confident": is_confident,
        "warning": warning,
        "top_predictions": results
    })


if __name__ == "__main__":
    app.run(debug=True)