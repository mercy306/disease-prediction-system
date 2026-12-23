


from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

import pandas as pd

# Load the training dataset
data = pd.read_csv("dataset/Training.csv")
data = data.dropna(axis=1, how="all")

data = data.drop_duplicates()

print("\nShape after removing duplicates:")
print(data.shape)

# Display the first 5 rows
print(data.head())
print("\nDataset shape:")
print(data.shape)

print("\nNumber of different diseases:")
print(data["prognosis"].nunique())

print("\nDisease distribution:")
print(data["prognosis"].value_counts())
print("Dataset size:", data.shape)

print("Total diseases:", data["prognosis"].nunique())
print("\nMissing values:")
print(data.isnull().sum()[data.isnull().sum() > 0])

X = data.drop("prognosis", axis=1)
y = data["prognosis"]

print("\nSymptoms (X):")
print(X.shape)

print("\nDisease labels (y):")

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

import joblib

joblib.dump({
    "model": model,
    "symptoms": list(X.columns)
}, "disease_model.pkl")

print("\nModel saved successfully!")

predictions = model.predict(X_test)

print("\nFirst 5 predictions:")
print(predictions[:5])

print("\nActual diseases:")
print(y_test.iloc[:5].values)

accuracy = accuracy_score(y_test, predictions)

print("\nModel accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nDuplicate rows:")
print(data.duplicated().sum())

test_data = pd.read_csv("dataset/Testing.csv")

X_original_test = test_data.drop("prognosis", axis=1)
y_original_test = test_data["prognosis"]

original_predictions = model.predict(X_original_test)

original_accuracy = accuracy_score(
    y_original_test,
    original_predictions
)

print("\nOriginal Testing.csv accuracy:")
print(original_accuracy * 100, "%")

comparison = pd.DataFrame({
    "Actual": y_original_test.values,
    "Predicted": original_predictions
})

print("\nIncorrect predictions:")
print(comparison[comparison["Actual"] != comparison["Predicted"]])

incorrect_rows = comparison[comparison["Actual"] != comparison["Predicted"]]

if len(incorrect_rows) > 0:
    wrong_index = incorrect_rows.index[0]

    print("\nSymptoms in the incorrect example:")
    print(X_original_test.iloc[wrong_index][
        X_original_test.iloc[wrong_index] == 1
    ].index.tolist())
else:
    print("\nNo incorrect predictions!")

print("\nUnique symptom combinations:")
print(data.drop("prognosis", axis=1).drop_duplicates().shape[0])

symptom_columns = data.drop("prognosis", axis=1)

conflicts = data.groupby(
    list(symptom_columns.columns)
)["prognosis"].nunique()

print("\nConflicting symptom combinations:")
print((conflicts > 1).sum())

print("\nNumber of examples for each disease:")
print(data["prognosis"].value_counts())

importance = pd.DataFrame({
    "Symptom": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 important symptoms:")
print(importance.head(10))

import matplotlib.pyplot as plt

top_10 = importance.head(10)

plt.figure(figsize=(10, 6))

plt.barh(top_10["Symptom"], top_10["Importance"])

plt.xlabel("Importance")
plt.ylabel("Symptoms")
plt.title("Top 10 Important Symptoms")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()