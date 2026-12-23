import pandas as pd
import joblib

# Load the saved model
saved_data = joblib.load("disease_model.pkl")

model = saved_data["model"]
symptoms = saved_data["symptoms"]

print("Model loaded successfully!")
print("Total symptoms:", len(symptoms))
print("Number of decision trees:", len(model.estimators_))

print("\nDisease classes:")
print(model.classes_)

selected_symptoms = []

while True:
    search = input("\nSearch for a symptom (or type done): ").strip().lower()

    if search == "done":
        break

    if not search:
        print("Please enter a symptom to search.")
        continue

    matches = [s for s in symptoms if search in s.lower()]

    if not matches:
        print("No matching symptom found. Try another search.")
        continue

    print("\nMatching symptoms:")

    for symptom in matches:
        print(symptom)

    chosen = input("\nEnter the exact symptom to add: ").strip().lower()

    if chosen in symptoms:
        if chosen not in selected_symptoms:
            selected_symptoms.append(chosen)
            print("Added:", chosen)
        else:
            print("This symptom is already selected.")
    else:
        print("Invalid symptom name.")

print("\nYour selected symptoms:", selected_symptoms)
if not selected_symptoms:
    print("Please select at least one symptom.")
    exit()

input_data = [0] * len(symptoms)

for symptom in selected_symptoms:
    index = symptoms.index(symptom)
    input_data[index] = 1

input_df = pd.DataFrame([input_data], columns=symptoms)

prediction = model.predict(input_df)
probabilities = model.predict_proba(input_df)

print("\nPredicted disease:", prediction[0])

print("\nTop 5 possible predictions:")

top_indices = probabilities[0].argsort()[::-1][:5]

for index in top_indices:
    disease = model.classes_[index]
    score = probabilities[0][index]
    print(f"{disease}: {score:.2%}")