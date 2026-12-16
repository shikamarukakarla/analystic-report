"""Week 4: Model Evaluation and Validation Techniques.
Run: python model_evaluation.py
"""
import numpy as np
from sklearn.datasets import load_wine, load_diabetes
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report,
                             mean_absolute_error, mean_squared_error, r2_score)

SEED = 42

# Classification example
wine = load_wine()
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
classifier = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000, random_state=SEED))
])
classifier.fit(X_train, y_train)
pred = classifier.predict(X_test)

print("CLASSIFICATION")
print("Accuracy:", accuracy_score(y_test, pred))
print("Macro precision:", precision_score(y_test, pred, average="macro"))
print("Macro recall:", recall_score(y_test, pred, average="macro"))
print("Macro F1:", f1_score(y_test, pred, average="macro"))
print("Confusion matrix:\\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=wine.target_names))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scores = cross_val_score(classifier, X, y, cv=cv, scoring="f1_macro")
print("5-fold macro F1:", scores, "Mean:", scores.mean())

# Regression example
diabetes = load_diabetes()
Xr, yr = diabetes.data, diabetes.target
Xtr, Xte, ytr, yte = train_test_split(
    Xr, yr, test_size=0.20, random_state=SEED
)
regressor = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
regressor.fit(Xtr, ytr)
predr = regressor.predict(Xte)
mse = mean_squared_error(yte, predr)

print("\\nREGRESSION")
print("MAE:", mean_absolute_error(yte, predr))
print("MSE:", mse)
print("RMSE:", np.sqrt(mse))
print("R2:", r2_score(yte, predr))
