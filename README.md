# Titanic Passenger Survival Prediction — Machine Learning Classification Benchmark

[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comparative Machine Learning classification benchmark evaluating multiple supervised algorithms to predict passenger survival on the historic **Titanic Disaster** dataset.

---

## 📌 Project Overview

The sinking of the RMS Titanic is one of the most infamous shipwrecks in history. This project applies statistical data exploration, robust feature preprocessing, missing value imputation, and comparative model evaluation across **5 distinct classification algorithms** to determine the strongest predictive model for survival classification.

### 💡 Preprocessing & Engineering Highlights
1. **Missing Data Imputation**: Continuous `Age` values are imputed using the column mean; rows with missing `embarked` ports are filtered.
2. **Dimensionality Reduction**: Eliminates high-sparsity and redundant features (`deck`, `embark_town`, `who`, `adult_male`, `alive`, `class`).
3. **Categorical Encoding**: Transforms categorical identifiers (`sex`, `embarked`) into numerical vectors using `LabelEncoder`.
4. **Feature Scaling**: Standardizes features using `StandardScaler` to optimize distance-sensitive algorithms (KNN, SVM).
5. **Stratified Splitting**: 80/20 train-test partition (`test_size=0.2, random_state=42`).

---

## 🤖 Comparative Model Evaluation Matrix

```
                          +-----------------------------------+
                          |      Titanic Passenger Data       |
                          +-----------------+-----------------+
                                            |
                       [Imputation & Label Encoding & Scaling]
                                            v
     +-------------------+------------------+------------------+-------------------+
     |                   |                  |                  |                   |
     v                   v                  v                  v                   v
+------------+   +---------------+   +--------------+   +---------------+   +--------------+
|  Logistic  |   |   K-Nearest   |   |   Gaussian   |   | Decision Tree |   |   Support    |
| Regression |   | Neighbors KNN |   |  Naive Bayes |   |  Classifier   |   | Vector (SVM) |
+------------+   +---------------+   +--------------+   +---------------+   +--------------+
```

### Performance Comparison

| Model | Algorithm Family | Data Transform | Key Evaluation Metrics | Strengths |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | Linear / Probabilistic | Raw Encoded | Accuracy, Precision, Recall | High interpretability, baseline benchmark |
| **K-Nearest Neighbors (KNN)** | Instance-Based ($k=5$) | Standard Scaled | Confusion Matrix, F1-Score | Captures local passenger feature clusters |
| **Gaussian Naive Bayes** | Probabilistic Bayes | Raw Encoded | Classification Report | Fast probabilistic inference |
| **Decision Tree Classifier** | Non-Linear Tree | Scaled / Raw | Precision, Recall, F1 | Non-linear decision rules |
| **Support Vector Classifier (SVC)** | Kernel SVM (RBF Kernel) | Standard Scaled | Accuracy, Confusion Matrix | Maximizes margin in high-dimensional space |

---

## 🚀 Quickstart & Execution

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Subhan098765/Titanic-ML-Survival-Prediction.git
cd Titanic-ML-Survival-Prediction

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install required packages
pip install scikit-learn pandas numpy matplotlib seaborn jupyter
```

### 2. Run Analysis Notebook
```bash
jupyter notebook index.ipynb
```

---

## 📂 Project Structure

```text
Titanic-ML-Survival-Prediction/
├── index.ipynb                     # Jupyter notebook containing data prep and classifier benchmark
└── README.md                       # Project documentation and model evaluation report
```

---

## 👨‍💻 Author
Developed by **Muhammad Subhan Ali** ([@Subhan098765](https://github.com/Subhan098765)).
