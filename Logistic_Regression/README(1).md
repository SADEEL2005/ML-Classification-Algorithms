# Iris Flower Species Classification Using Logistic Regression

## Project Overview
This project applies **Logistic Regression**, a supervised machine learning algorithm, to classify Iris flowers into three different species based on their physical measurements.

The model uses four input features to predict the flower species, demonstrating a Multiclass Classification task.

## Dataset
**File:** `iris_dataset.csv`

The dataset contains four numerical features:

- `sepal_length`: Sepal length
- `sepal_width`: Sepal width
- `petal_length`: Petal length
- `petal_width`: Petal width

**Target Variable:** `species`

The target contains three Iris species:
- Iris-setosa
- Iris-versicolor
- Iris-virginica

## Project Workflow

### 1. Data Loading and Inspection
- Loaded the dataset using Pandas.
- Separated input features and the target variable.
- Inspected the dataset for missing values using `isnull().sum()`.
- Confirmed that no missing values were present.

### 2. Data Preprocessing
- Applied `LabelEncoder` to convert categorical species labels into numerical values.
- Split the dataset into training and testing sets using `train_test_split`.
- Used a 75% training set and a 25% testing set.
- Set `random_state=0` to ensure reproducibility.

### 3. Model Training
Implemented **Logistic Regression** using Scikit-learn to classify flowers into three species.

- Trained the model using the four numerical input features.
- Generated predictions for the test dataset.
- Tested the model with a new flower measurement sample.

### 4. Model Evaluation
Evaluated model performance using:

- **Accuracy Score:** 97.37%
- **Confusion Matrix:** To examine correct and incorrect predictions across the three classes.

The model correctly classified 37 out of 38 test samples.

### 5. Decision Boundary Visualization
Visualized the classification regions using Matplotlib.

The visualization included:
- `ListedColormap` for assigning colors to different classes.
- `NumPy meshgrid` for generating coordinate points.
- `contourf()` for displaying decision regions.
- `scatter()` for plotting training samples.

The decision boundary visualization was generated using the first two features to display the classification regions in a two-dimensional plot.

## Technologies and Libraries

- **Python:** Main programming language.
- **Pandas:** Dataset loading and data handling.
- **NumPy:** Numerical operations and meshgrid generation.
- **Matplotlib:** Data visualization and decision boundary plotting.
- **Scikit-learn:**
  - `LogisticRegression`
  - `LabelEncoder`
  - `train_test_split`
  - `confusion_matrix`
  - `accuracy_score`

## Key Skills Demonstrated

- Data Loading and Inspection
- Data Preprocessing
- Categorical Label Encoding
- Supervised Machine Learning
- Logistic Regression
- Multiclass Classification
- Model Training and Prediction
- Model Evaluation
- Confusion Matrix Analysis
- Decision Boundary Visualization

## Project Structure

```text
Iris-Classification/
│
├── iris_dataset.csv
├── Iris_Classification.ipynb
└── README.md
```

## Author
**Sadeel Minwer**  
GitHub: [SADEEL2005](https://github.com/SADEEL2005)
