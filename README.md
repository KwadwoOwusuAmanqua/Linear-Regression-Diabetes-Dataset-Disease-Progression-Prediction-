# Linear Regression — Diabetes Dataset

A complete **Simple Linear Regression** pipeline using scikit-learn's Diabetes dataset to predict disease progression one year after baseline.

## 📋 Overview

This project demonstrates how to build, evaluate, and interpret a Linear Regression model using **BMI** as the single independent variable. It also includes bonus analyses — a **Multiple Linear Regression** model (all 10 features), residual diagnostics, R² scoring, and a per-feature RMSE comparison — to put the simple model's performance in context.

## 📂 Project Structure

```
LINEAR REGRESSION/
├── linear_regression.py            # Main pipeline (enhanced version)
├── linear_regression_diabetes.py   # Alternative pipeline with prediction intervals
├── scatter_regression.png          # Scatter plot with regression line
├── residual_plot.png               # Residual analysis plot
├── prediction_interval.png         # Regression line with 95% confidence band
└── README.md                       # This file
```

## 🔧 Requirements

- **Python** 3.8+
- **Libraries:**

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical operations |
| `pandas` | Data manipulation & display |
| `matplotlib` | Plotting |
| `seaborn` | Plot styling |
| `scikit-learn` | ML models, metrics & dataset |

Install all dependencies at once:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## 🚀 How to Run

```bash
# 1. (Optional) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn

# 3. Run the main script
python linear_regression.py
```

## 📊 Pipeline Steps

| Step | Description |
|------|-------------|
| **1** | Load the Diabetes dataset and select BMI as the predictor |
| **2** | Split data into 80% training / 20% testing sets |
| **3** | Train a Simple Linear Regression model |
| **4** | Predict on the test set and plot results |
| **5** | Compute MSE, RMSE and provide a detailed interpretation |

### Bonus Analyses

| Bonus | Description |
|-------|-------------|
| **1** | Multiple Linear Regression using all 10 features |
| **2** | Residual plot for diagnostic analysis |
| **3** | R² (Coefficient of Determination) comparison |
| **4** | Feature comparison — RMSE for each individual feature |

## 📈 Sample Output Plots

### Scatter Plot with Regression Line
![Scatter Plot](scatter_regression.png)

### Residual Plot
![Residual Plot](residual_plot.png)

### Prediction Interval (95%)
![Prediction Interval](prediction_interval.png)

## 📖 Key Concepts

- **MSE (Mean Squared Error)** — Average of squared differences between actual and predicted values. Penalises larger errors more heavily.
- **RMSE (Root Mean Squared Error)** — Square root of MSE; expressed in the same units as the target variable, making it more interpretable.
- **R² Score** — Proportion of variance in the target explained by the model (0 = no explanation, 1 = perfect fit).

## ✍️ Author

**Kwadwo Owusu Amanqua**

## 📅 Date

February 2026
