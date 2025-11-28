# Flight Delay Prediction - Supervised Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-green.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📊 Overview

Comprehensive machine learning project that predicts flight arrival status (Early, On Time, or Delayed) using a dataset of 9 million flight records from US airlines spanning nearly two decades. This project evaluates 10 supervised learning algorithms to find the best performing models.

## 🎯 Project Objectives

- Predict flight arrival status using historical flight data
- Compare performance of 10 supervised learning algorithms
- Handle imbalanced datasets using SMOTE
- Optimize hyperparameters using GridSearchCV
- Generate predictions for competition test dataset

## 🛠️ Algorithms Evaluated

1. **Naïve Bayes** (Gaussian)
2. **Decision Trees** (ID3/CART)
3. **Multilayer Perceptron** (Neural Network)
4. **k-Nearest Neighbors** (kNN)
5. **Support Vector Machine** (SVM)
6. **Random Forest**
7. **Gradient Boosting**
8. **Logistic Regression** (Multinomial)
9. **Bayesian Network**
10. **Linear Regression** (Baseline)

## 📈 Dataset Features

- **FL_DATE**: Flight date
- **OP_CARRIER**: Airline identifier
- **ORIGIN/DEST**: Airport codes
- **CRS_DEP_TIME**: Scheduled departure time
- **DEP_TIME**: Actual departure time
- **DEP_DELAY**: Departure delay (minutes)
- **TAXI_OUT**: Time between gate and takeoff
- **CRS_ARR_TIME**: Scheduled arrival time
- **ARR_DELAY**: Arrival delay (minutes) - **Target variable**
- **CRS_ELAPSED_TIME**: Planned flight duration
- **DISTANCE**: Distance between airports

## 🔬 Methodology

### 1. Data Preprocessing
- Created flight status categories: Early (<-15 min), On Time (-15 to +15 min), Delayed (>15 min)
- Removed duplicate entries
- Standard scaling of numerical features
- Applied SMOTE for class balancing

### 2. Exploratory Data Analysis
- Correlation heatmaps
- Temporal trends analysis
- Airline performance comparison
- Feature relationship visualization

### 3. Model Training & Evaluation
- 80/20 train-test split with stratification
- Cross-validation with GridSearchCV
- Performance metrics: F1-Score (macro), Confusion Matrix, Classification Report
- Hyperparameter optimization for each algorithm

### 4. Best Model Selection
Top 3 models based on F1-Score (macro):
1. **Multilayer Perceptron**: F1-Score ~0.73
2. **Gradient Boosting**: F1-Score ~0.71
3. **Logistic Regression (Multinomial)**: F1-Score ~0.71

## 📊 Key Findings

- **Best performing algorithm**: Multilayer Perceptron (100 hidden neurons, ReLU activation)
- **Most important features**: DEP_DELAY and TAXI_OUT
- **Seasonal patterns**: Higher delays during summer (June-August) and holidays (December-January)
- **Peak delay times**: Early morning flights (5 AM) show highest delays
- **Airline insights**: Southwest Airlines had most delays; Delta had best on-time performance

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib seaborn statsmodels imblearn
```

### Running the Analysis

1. Clone the repository:
```bash
git clone https://github.com/diego-gutierrez10/flight-delay-prediction.git
cd flight-delay-prediction
```

2. Open the Jupyter notebook:
```bash
jupyter notebook "Proyecto_AAS 7.ipynb"
```

3. Run all cells to reproduce the analysis

## 📁 Project Structure

```
├── Proyecto_AAS 7.ipynb               # Main analysis notebook
├── challenge_predictions_DIEGO.csv    # Final predictions
└── README.md                          # This file
```

## 🧪 Model Performance Summary

| Algorithm | F1-Score (Macro) | Notes |
|-----------|------------------|-------|
| Multilayer Perceptron | ~0.73 | Best overall performance |
| Gradient Boosting | ~0.71 | Strong ensemble method |
| Logistic Regression | ~0.71 | Fast baseline model |
| Random Forest | ~0.70 | Good interpretability |
| kNN | ~0.68 | Optimized with k=4 |
| Decision Trees | ~0.67 | Prone to overfitting |
| Naïve Bayes | ~0.65 | Fast but limited |
| SVM | ~0.63 | Computationally expensive |

## 🎓 Technologies Used

- **Python 3.8+**
- **pandas** & **NumPy** - Data manipulation
- **scikit-learn** - Machine learning algorithms
- **matplotlib** & **seaborn** - Visualization
- **statsmodels** - Statistical modeling
- **imbalanced-learn** - SMOTE implementation
- **GridSearchCV** - Hyperparameter tuning

## 💡 Challenges & Solutions

### Challenge 1: Imbalanced Classes
**Solution**: Applied SMOTE (Synthetic Minority Over-sampling Technique)

### Challenge 2: Large Dataset (9M records)
**Solution**: Used 10% stratified sample for training while maintaining class distribution

### Challenge 3: High Dimensionality
**Solution**: Applied PCA for SVM; feature selection based on correlation analysis

### Challenge 4: Overlapping Classes
**Solution**: Neural networks performed best due to ability to learn non-linear decision boundaries

## 👨‍💻 Author

**Diego A. Gutiérrez**
- GitHub: [@diego-gutierrez10](https://github.com/diego-gutierrez10)
- LinkedIn: [diego-a-gutierrez](https://linkedin.com/in/diego-a-gutierrez)
- Email: diego.gutierrez10@uabc.edu.mx

## 📝 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Universidad Autónoma de Baja California - Facultad de Ciencias
- Supervised Machine Learning course instructors
- US Airlines for the dataset

---

*Project developed as the final project for Supervised Machine Learning course, 5th semester Data Science program.*

**© 2024 Diego A. Gutiérrez. All rights reserved.**
