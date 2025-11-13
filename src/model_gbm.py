"""
Model training, evaluation, and feature importance visualization for GBM.
"""
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from pprint import pprint
from utils import plot_confusion_matrix, plot_roc_curve, save_and_show_plot


def build_gbm_model(preprocessor):
    gbm = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        random_state=42,
        n_iter_no_change=10,
        validation_fraction=0.1
    )
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("gbm", gbm)
    ])
    return pipeline


def evaluate_model(model, X_test, y_test, fig_dir="figures"):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }
    pprint(metrics)

    plot_confusion_matrix(y_test, y_pred, ["Malignant", "Benign"], fig_dir)
    plot_roc_curve(y_test, y_prob, metrics["ROC-AUC"], fig_dir)

    return metrics


def cross_validate_model(model, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"5-fold CV ROC-AUC: mean={cv_scores.mean():.3f}, std={cv_scores.std():.3f}")


def save_model(model, model_dir="models", filename="gbm_model.joblib"):
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, filename)
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def plot_feature_importance(model, feature_names, fig_dir="figures"):
    gbm_model = model.named_steps["gbm"]
    importances = gbm_model.feature_importances_

    feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]

    features, scores = zip(*feat_imp)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(features[::-1], scores[::-1], color="teal")
    ax.set_title("Top 10 Feature Importances")
    ax.set_xlabel("Importance")
    save_and_show_plot(fig, "feature_importances.png", fig_dir)
