# Stroke Prediction Using Decision Tree and Random Forest

## Overview

This project applies supervised machine learning techniques to predict the likelihood of stroke occurrence based on demographic and health-related features.

Two classification algorithms, Decision Tree and Random Forest, are implemented and compared using Scikit-learn to explore their predictive performance.

## Dataset

- **Dataset:** Healthcare Stroke Prediction Dataset
- **Target Variable:** `stroke`
- **Features:**
  - Gender
  - Age
  - Hypertension
  - Heart Disease
  - Ever Married
  - Work Type
  - Residence Type
  - Average Glucose Level
  - BMI
  - Smoking Status

## Project Workflow

1. **Data Loading:** Imported the dataset using Pandas.
2. **Data Inspection:** Examined dataset structure and checked for missing values.
3. **Data Cleaning:** Removed the irrelevant `id` column.
4. **Missing Value Handling:** Applied `SimpleImputer` with mean strategy to handle missing BMI values.
5. **Categorical Encoding:** Used `OneHotEncoder` to convert categorical variables into numerical representations.
6. **Column Transformation:** Applied `ColumnTransformer` to handle selected categorical features while preserving the remaining numerical features.
7. **Train-Test Split:** Divided the dataset into training and testing sets using a 75/25 ratio.
8. **Model Development:** Built and trained two classification models:
   - Decision Tree Classifier using the Entropy criterion.
   - Random Forest Classifier with 100 estimators and Entropy criterion.
9. **Prediction:** Generated predictions for test samples and a new input record.
10. **Model Evaluation:** Evaluated both models using Accuracy Score and Confusion Matrix.

## Machine Learning Algorithms

- Decision Tree Classification
- Random Forest Classification

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
  - SimpleImputer
  - ColumnTransformer
  - OneHotEncoder
  - DecisionTreeClassifier
  - RandomForestClassifier
  - train_test_split
  - accuracy_score
  - confusion_matrix

## Evaluation Metrics

- Accuracy Score
- Confusion Matrix

## Key Skills Demonstrated

- Supervised Machine Learning
- Data Cleaning and Preprocessing
- Missing Value Imputation
- Categorical Data Encoding
- Feature Transformation
- Decision Tree and Ensemble Learning
- Model Training and Prediction
- Model Evaluation and Comparison

## Project Structure

```text
Stroke-Prediction/
│
├── healthcare-dataset-stroke-data.csv
├── Stroke_Prediction.ipynb
├── README.md
└── requirements.txt
```

## Author

**Sadeel Minwer**  
Data Science & Artificial Intelligence Student
