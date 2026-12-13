import csv
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from features import normalize_row
# 1. Load the CSV
labels, features = [], []
with open("data_isl.csv") as f:
    for row in csv.reader(f):
        if not row:
            continue
        labels.append(row[0])
        features.append(normalize_row([float(x) for x in row[1:]]))

X = np.array(features)
y = np.array(labels)
print("Samples:", len(X), "| Features per sample:", X.shape[1])

# 2. Split: 80% to learn from, 20% held back to test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Test on data the model has never seen
predictions = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, predictions), 3))

letters = sorted(set(y))
print("Letters:", letters)
print(confusion_matrix(y_test, predictions, labels=letters))

# 5. Save the trained model
joblib.dump(model, "isl_model.joblib")
print("Saved isl_model.joblib")