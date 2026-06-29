# ❤️ Heart Disease Prediction using Machine Learning

## 📌 Project Overview

This project is developed as part of the **Pluto Academy AI & ML Internship Program**.

The objective of this project is to build a machine learning classification system that predicts the presence of heart disease using patient medical attributes.

Three different machine learning algorithms are trained, evaluated, and compared to identify the best-performing model.

---

## 🎯 Problem Statement

As an ML Engineer, the task is to develop a predictive model that can analyze healthcare data and classify whether a patient is likely to have heart disease.

The project includes:

- Data preprocessing
- Feature engineering
- Model training
- Model evaluation
- Performance comparison
- Best model selection

---

# 📂 Dataset

Dataset Used:

**Heart Disease Dataset**

Source:
Kaggle - Heart Disease Dataset  
https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

The dataset contains medical attributes such as:

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Maximum Heart Rate
- Exercise Induced Angina
- Other medical features

Target variable:

- `target`
  - 0 → No Heart Disease
  - 1 → Heart Disease

---

# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab
- Jupyter Notebook

---

# 🔄 Project Workflow

## 1. Data Loading & Exploration

Performed:

- Dataset loading
- Shape checking
- Data type analysis
- Missing value detection
- Duplicate checking
- Statistical analysis

---

## 2. Data Preprocessing

Steps performed:

- Removed duplicate records
- Separated features and target variable
- Split data into training and testing sets (80/20)
- Applied feature scaling using StandardScaler

---

## 3. Feature Engineering

Performed:

- Correlation analysis using heatmap
- Feature importance analysis using Random Forest

Important features were identified to understand their contribution to prediction.

---

# 🤖 Machine Learning Models

Three classification algorithms were trained:

### 1. Logistic Regression

A linear classification algorithm used as a baseline model.

### 2. Random Forest Classifier

An ensemble learning algorithm capable of capturing complex patterns.

### 3. K-Nearest Neighbors (KNN)

A distance-based classification algorithm.

---

# 📊 Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score

A comparison table was created to identify the best-performing model.

---

# 📈 Results

The models were compared based on evaluation metrics.

The best model was selected based on:

- Highest accuracy
- Balanced precision and recall
- Better classification performance

A confusion matrix was generated to analyze prediction results.

---

# 📁 Project Structure

```
PROJECT_02_ML/

│
├── data/
│   └── heart.csv
│
├── notebooks/
│   └── Project_02_ML.ipynb
│
├── outputs/
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   └── charts
│
├── ml_heart_disease.py
│
├── requirements.txt
│
└── README.md
```

---

# 🧠 Conclusion

Three machine learning models were successfully trained and evaluated for heart disease prediction.

The best-performing model was selected based on evaluation metrics including accuracy, precision, recall, and F1-score.

Feature analysis helped identify the important medical attributes affecting prediction.

The final model provides a reliable approach for predicting heart disease risk from patient data.

---

# 👨‍💻 Author

**Maddikuntla Yogeswar**

AI & Machine Learning Internship  
Pluto Academy