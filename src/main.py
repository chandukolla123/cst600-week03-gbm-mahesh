"""
Main pipeline for Week 3 — Disease Diagnosis using Gradient Boosting
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from preprocessing import build_preprocessor
from model_gbm import (
    build_gbm_model,
    cross_validate_model,
    evaluate_model,
    save_model,
    plot_feature_importance,
)

# -----------------------------
# Setup directories
# -----------------------------
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
FIG_DIR = "figures"
MODEL_DIR = "models"

for d in [RAW_DIR, PROCESSED_DIR, FIG_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

# -----------------------------
# 1. Load dataset & save raw
# -----------------------------
print("\n--- Loading dataset ---")
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

df_raw = X.copy()
df_raw["target"] = y
raw_path = os.path.join(RAW_DIR, "breast_cancer_raw.csv")
df_raw.to_csv(raw_path, index=False)
print(f"Raw dataset saved to {raw_path}")

# -----------------------------
# 2. Simple EDA
# -----------------------------
print("\n--- Performing EDA ---")
print("Shape:", X.shape)
print("Target distribution:\n", y.value_counts(normalize=True))

# Example histograms
for col in X.columns[:2]:
    plt.figure()
    plt.hist(X[col], bins=30, color="skyblue", edgecolor="black")
    plt.title(f"Histogram: {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(FIG_DIR, f"hist_{col}.png"))
    plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))
plt.imshow(X.corr(), cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Feature Correlation Heatmap")
plt.colorbar()
plt.savefig(os.path.join(FIG_DIR, "correlation_heatmap.png"))
plt.show()

# -----------------------------
# 3. Train/test split
# -----------------------------
print("\n--- Splitting data (80/20 stratified) ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train.to_csv(os.path.join(PROCESSED_DIR, "X_train_raw.csv"), index=False)
X_test.to_csv(os.path.join(PROCESSED_DIR, "X_test_raw.csv"), index=False)
y_train.to_csv(os.path.join(PROCESSED_DIR, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(PROCESSED_DIR, "y_test.csv"), index=False)

# -----------------------------
# 4. Preprocessing
# -----------------------------
preprocessor = build_preprocessor(X)

# -----------------------------
# 5. Model setup
# -----------------------------
model = build_gbm_model(preprocessor)

# -----------------------------
# 6. Cross-validation
# -----------------------------
cross_validate_model(model, X_train, y_train)

# -----------------------------
# 7. Train and save model
# -----------------------------
print("\n--- Training model ---")
model.fit(X_train, y_train)
save_model(model, MODEL_DIR)

# -----------------------------
# 8. Evaluate model
# -----------------------------
print("\n--- Evaluating model ---")
metrics = evaluate_model(model, X_test, y_test, fig_dir=FIG_DIR)

# -----------------------------
# 9. Feature importances
# -----------------------------
plot_feature_importance(model, X.columns, fig_dir=FIG_DIR)

# -----------------------------
# 10. Save transformed data
# -----------------------------
print("\n--- Saving transformed data ---")
X_train_transformed = model.named_steps["preprocessor"].fit_transform(X_train)
X_test_transformed = model.named_steps["preprocessor"].transform(X_test)

np.save(os.path.join(PROCESSED_DIR, "X_train_transformed.npy"), X_train_transformed)
np.save(os.path.join(PROCESSED_DIR, "X_test_transformed.npy"), X_test_transformed)
print(f"Saved processed arrays to {PROCESSED_DIR}")
print("\n--- Pipeline complete ---")
