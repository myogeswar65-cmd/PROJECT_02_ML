# ============================================
# PROJECT 02
# Machine Learning Model - Heart Disease Prediction
# ============================================

# ============================================
# IMPORT LIBRARIES
# ============================================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

sns.set(style="whitegrid")

# ============================================
# STEP 1 - LOAD & EXPLORE DATA
# ============================================

print("=" * 60)
print("STEP 1 - LOAD & EXPLORE DATA")
print("=" * 60)

df = pd.read_csv("data/heart.csv")

print("\nDataset Shape")
print(df.shape)

print("\nFirst Five Rows")
print(df.head())

print("\nData Types")
print(df.dtypes)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

print("\nStatistical Summary")
print(df.describe())

print("""
Preprocessing Decisions

1. Checked dataset shape.
2. Verified missing values.
3. Checked duplicate rows.
4. Displayed statistical summary.
5. Target column is 'target'.
""")

# ============================================
# DATA CLEANING
# ============================================

duplicates = df.duplicated().sum()

df.drop_duplicates(inplace=True)

print(f"\nRemoved {duplicates} duplicate rows.")

print("\nDataset Shape After Cleaning")
print(df.shape)

# ============================================
# FEATURES & TARGET
# ============================================

X = df.drop("target", axis=1)
y = df["target"]

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Shape")
print(X_train.shape)

print("\nTesting Shape")
print(X_test.shape)

# ============================================
# FEATURE SCALING
# ============================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed Successfully")

# ============================================
# STEP 2 - FEATURE ENGINEERING
# ============================================

print("\n" + "=" * 60)
print("STEP 2 - FEATURE ENGINEERING")
print("=" * 60)

# --------------------------------------------
# Correlation Heatmap
# --------------------------------------------

plt.figure(figsize=(12,8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("outputs/correlation_heatmap.png")

plt.show()

# --------------------------------------------
# Feature Importance
# --------------------------------------------

rf_feature = RandomForestClassifier(
    random_state=42
)

rf_feature.fit(X_train, y_train)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_feature.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")

print(importance)

plt.figure(figsize=(10,6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig("outputs/feature_importance.png")

plt.show()

print("""
Feature Engineering Decisions

1. Correlation analysis identifies relationships among variables.
2. Random Forest feature importance ranks predictor significance.
3. All features were retained because each contributes useful medical information.
4. Scaling was applied for Logistic Regression and KNN.
""")

print("\nSTEP 2 COMPLETED SUCCESSFULLY")

# ============================================
# STEP 3 - TRAIN MACHINE LEARNING MODELS
# ============================================

print("\n" + "=" * 60)
print("STEP 3 - TRAINING MACHINE LEARNING MODELS")
print("=" * 60)

# --------------------------------------------
# Logistic Regression
# --------------------------------------------

log_model = LogisticRegression(
    random_state=42,
    max_iter=1000
)

log_model.fit(X_train_scaled, y_train)

log_pred = log_model.predict(X_test_scaled)

print("\nLogistic Regression Trained Successfully")

# --------------------------------------------
# Random Forest
# --------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("Random Forest Trained Successfully")

# --------------------------------------------
# KNN
# --------------------------------------------

knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_model.fit(X_train_scaled, y_train)

knn_pred = knn_model.predict(X_test_scaled)

print("KNN Trained Successfully")

# ============================================
# STEP 4 - MODEL EVALUATION
# ============================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

models = {
    "Logistic Regression": log_pred,
    "Random Forest": rf_pred,
    "KNN": knn_pred
}

results = []

for name, prediction in models.items():

    accuracy = accuracy_score(y_test, prediction)

    precision = precision_score(y_test, prediction)

    recall = recall_score(y_test, prediction)

    f1 = f1_score(y_test, prediction)

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])

    print("\n" + "-" * 50)
    print(name)
    print("-" * 50)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report")

    print(classification_report(y_test, prediction))

# ============================================
# COMPARISON TABLE
# ============================================

comparison = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

comparison = comparison.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n" + "=" * 60)
print("MODEL COMPARISON TABLE")
print("=" * 60)

print(comparison)

# ============================================
# ACCURACY COMPARISON CHART
# ============================================

plt.figure(figsize=(8,5))

sns.barplot(
    data=comparison,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")

plt.xlabel("Machine Learning Model")

plt.ylabel("Accuracy")

plt.tight_layout()

plt.savefig("outputs/model_comparison.png")

plt.show()
# ============================================
# STEP 5 - BEST MODEL ANALYSIS
# ============================================

print("\n" + "=" * 60)
print("STEP 5 - BEST MODEL ANALYSIS")
print("=" * 60)

# Identify best model

best_model_name = comparison.iloc[0]["Model"]

print(f"\nBest Model : {best_model_name}")

if best_model_name == "Logistic Regression":
    best_prediction = log_pred

elif best_model_name == "Random Forest":
    best_prediction = rf_pred

else:
    best_prediction = knn_pred

# ============================================
# CONFUSION MATRIX
# ============================================

cm = confusion_matrix(y_test, best_prediction)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title(f"Confusion Matrix - {best_model_name}")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")

plt.show()

# ============================================
# BEST MODEL ANALYSIS
# ============================================

print("\nBEST MODEL ANALYSIS")

print(f"""
The best performing model is {best_model_name}.

It achieved the highest accuracy among all three models.

The confusion matrix shows that the model correctly classified
most of the heart disease cases while making relatively few
incorrect predictions.

This makes it the most reliable model for this dataset.
""")

# ============================================
# FIVE-LINE CONCLUSION
# ============================================

print("\n" + "=" * 60)
print("PROJECT CONCLUSION")
print("=" * 60)

print("""
1. Three machine learning algorithms were trained and evaluated.

2. Random Forest, Logistic Regression and KNN were compared using
Accuracy, Precision, Recall and F1 Score.

3. Feature engineering through correlation analysis and feature
importance helped understand the dataset.

4. The best model was selected based on evaluation metrics and
its confusion matrix was analyzed.

5. This project demonstrates a complete machine learning workflow
from preprocessing to model evaluation and interpretation.
""")

print("\nPROJECT COMPLETED SUCCESSFULLY")