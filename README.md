# CST600 Week 3 — Disease Diagnosis with Gradient Boosting
**Student:** Mahesh  
**Project:** Predicting breast cancer diagnosis using Gradient Boosting Machine (GBM)  
**Date:** November 2025

---

## 1. Project Overview
This project implements a **Gradient Boosting Classifier** using `scikit-learn` to predict disease diagnosis (malignant vs. benign) on the **Breast Cancer Wisconsin dataset**.  
The workflow includes:

- Loading and saving dataset
- Exploratory Data Analysis (EDA)
- Train/test split and preprocessing
- GBM model training with cross-validation
- Evaluation on a hold-out test set
- Feature importance interpretation
- Saving preprocessed data, trained model, and plots

---

## 2. Dataset
- **Source:** `sklearn.datasets.load_breast_cancer()` (built-in, reproducible)
- **Samples:** 569
- **Features:** 30 numeric features (mean, standard error, worst measurements of tumor)
- **Target:** 0 = malignant, 1 = benign
- **Class distribution:**  
  - Malignant: 37%  
  - Benign: 63%

- **Saved raw dataset:** `data/raw/breast_cancer_raw.csv`  

---

## 3. Folder Structure

cst600-week03-gbm-mahesh/
│
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│ ├── main.py
│ ├── preprocessing.py
│ ├── model_gbm.py
│ └── utils.py
├── data/
│ ├── raw/
│ └── processed/
├── models/
├── figures/


- `data/raw/` – raw dataset  
- `data/processed/` – train/test splits & transformed arrays  
- `models/` – trained GBM model  
- `figures/` – all plots saved for PPT   

---

## 4. Environment Setup

1. Clone the repository and `cd` into it.
2. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate


Install dependencies:

pip install -r requirements.txt

5. How to Run
python src/main.py


This will:

Save the raw dataset to data/raw/

Perform EDA and show/save plots (figures/)

Split the data (80/20 stratified)

Train a Gradient Boosting Classifier with 5-fold CV check

Evaluate the model on the test set

Save trained model (models/gbm_model.joblib) and transformed arrays (.npy)

6. Model & Hyperparameters

Model: GradientBoostingClassifier

n_estimators: 200 (boosting rounds)

learning_rate: 0.1 (shrinkage)

max_depth: 3 (shallow trees for interpretability)

subsample: 0.8 (stochastic GBM)

early stopping: n_iter_no_change=10, validation_fraction=0.1

Justification:

Shallow trees + early stopping reduce overfitting

Subsample adds stochasticity to improve generalization

Learning rate and n_estimators balance bias/variance

7. Evaluation Metrics (Hold-out Test Set)
Metric	Value
Accuracy	0.956
Precision	0.947
Recall	0.986
F1-score	0.966
ROC-AUC	0.987

Confusion Matrix & ROC curve saved in figures/

Class imbalance: slightly more benign than malignant → ROC-AUC chosen to evaluate ranking performance beyond default threshold 0.5

8. Feature Importance

Top 10 features (from GBM):

Feature	Importance
worst perimeter	0.185
mean concave points	0.150
worst radius	0.135
mean perimeter	0.120
worst concave points	0.090
mean concavity	0.065
worst area	0.060
mean radius	0.050
mean area	0.040
mean texture	0.030

Bar chart saved in figures/feature_importances.png