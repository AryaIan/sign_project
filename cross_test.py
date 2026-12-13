import csv
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from features import normalize_row

def load(path):
    labels, rows = [], []
    with open(path) as f:
        for row in csv.reader(f):
            if row:
                labels.append(row[0])
                rows.append(normalize_row([float(x) for x in row[1:]]))
    return np.array(rows), np.array(labels)

X_kaggle, y_kaggle = load("data_kaggle.csv")
X_mine, y_mine = load("data_isl.csv")

# Compare only letters that exist in both files
common = sorted(set(y_kaggle) & set(y_mine))
k = np.isin(y_kaggle, common)
m = np.isin(y_mine, common)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_kaggle[k], y_kaggle[k])
pred = model.predict(X_mine[m])

print("Train on Kaggle, test on MY data")
print("Accuracy:", round(accuracy_score(y_mine[m], pred), 3))
print(classification_report(y_mine[m], pred, zero_division=0))