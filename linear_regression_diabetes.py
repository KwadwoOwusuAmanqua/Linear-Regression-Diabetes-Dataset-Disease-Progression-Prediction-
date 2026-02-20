"""
========================================================================
Linear Regression — Diabetes Dataset (Disease Progression Prediction)
========================================================================
A Simple Linear Regression model using BMI as the sole predictor of
disease progression one year after baseline, built with scikit-learn.
========================================================================
"""

# ── Imports ──────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Set visual style for all plots
sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150})


# =====================================================================
# STEP 1 — Load the Dataset and Select Features
# =====================================================================

print("=" * 65)
print("STEP 1 — Load the Dataset and Select Features")
print("=" * 65)

# Load the full Diabetes dataset (return_X_y=False to get metadata)
diabetes = load_diabetes(return_X_y=False)

# Print dataset shape, feature names, and description
print(f"\nDataset shape        : {diabetes.data.shape}")
print(f"Feature names        : {diabetes.feature_names}")
print(f"\nDataset description  :\n{diabetes.DESCR[:600]}...")  # first 600 chars

# Select BMI (column index 2) as the independent variable X
# Reshape to 2D (442, 1) as required by sklearn's LinearRegression
X = diabetes.data[:, np.newaxis, 2]

# Set the dependent variable y (disease progression score)
y = diabetes.target

# Confirm correct extraction
print(f"\nX (BMI) shape        : {X.shape}")
print(f"y (target) shape     : {y.shape}")


# =====================================================================
# STEP 2 — Split the Dataset into Training and Testing Sets
# =====================================================================

print("\n" + "=" * 65)
print("STEP 2 — Split the Dataset into Training and Testing Sets")
print("=" * 65)

# 80 / 20 split with reproducible random_state
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nX_train shape : {X_train.shape}")
print(f"X_test  shape : {X_test.shape}")
print(f"y_train shape : {y_train.shape}")
print(f"y_test  shape : {y_test.shape}")


# =====================================================================
# STEP 3 — Train the Linear Regression Model
# =====================================================================

print("\n" + "=" * 65)
print("STEP 3 — Train the Linear Regression Model")
print("=" * 65)

# Instantiate and train the model on training data ONLY
model = LinearRegression()
model.fit(X_train, y_train)

# Print learned parameters
print(f"\nCoefficient (slope) : {model.coef_[0]:.4f}")
print(f"Intercept           : {model.intercept_:.4f}")

print(
    "\nInterpretation: For every one-unit increase in the standardised BMI "
    f"value, the predicted disease progression score changes by "
    f"{model.coef_[0]:.2f} units.  The intercept ({model.intercept_:.2f}) "
    "is the predicted disease progression when the standardised BMI value "
    "equals zero."
)


# =====================================================================
# STEP 4 — Predict on the Test Set
# =====================================================================

print("\n" + "=" * 65)
print("STEP 4 — Predict on the Test Set")
print("=" * 65)

# Generate predictions on the test set
y_pred = model.predict(X_test)

# Display the first 10 predicted vs actual values side-by-side
comparison_df = pd.DataFrame({
    "Actual (y_test)": y_test[:10],
    "Predicted (y_pred)": np.round(y_pred[:10], 2),
})
print("\nFirst 10 Predicted vs Actual values:")
print(comparison_df.to_string(index=True))

# ── Scatter plot with regression line ────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(X_test, y_test, color="steelblue", alpha=0.7, edgecolors="w",
           linewidths=0.5, label="Actual values", s=50)
ax.plot(X_test, y_pred, color="crimson", linewidth=2.5, label="Regression line")
ax.set_xlabel("BMI", fontsize=13)
ax.set_ylabel("Disease Progression", fontsize=13)
ax.set_title("Linear Regression — BMI vs Disease Progression", fontsize=15,
             fontweight="bold")
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("scatter_regression.png")
print("\n[✓] Scatter plot saved → scatter_regression.png")
plt.close()


# =====================================================================
# STEP 5 — Compute MSE, RMSE and Interpret the Results
# =====================================================================

print("\n" + "=" * 65)
print("STEP 5 — Compute MSE, RMSE and Interpret the Results")
print("=" * 65)

# Compute metrics
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print(f"\nMean Squared Error  (MSE)  : {mse:.4f}")
print(f"Root Mean Squared Error (RMSE) : {rmse:.4f}")

# ── Interpretation (≥ 150 words) ──────────────────────────────────────
interpretation = """
INTERPRETATION OF MODEL PERFORMANCE
────────────────────────────────────

Mean Squared Error (MSE) is defined as the average of the squared
differences between the actual and predicted values. By squaring
each error before averaging, MSE amplifies the impact of larger
mistakes: a prediction that is off by 20 units contributes 400 to
the sum, whereas a prediction off by 5 contributes only 25. A
lower MSE indicates that the model's predictions are closer to the
true values on average, while a higher MSE suggests the model is
making sizeable errors. Because the errors are squared, MSE is
expressed in squared units of the target variable, which can make
direct interpretation less intuitive.

Root Mean Squared Error (RMSE) addresses this limitation by taking
the square root of MSE, thereby returning the error metric to the
same unit of measurement as the target variable — in this case, the
disease progression score. RMSE is generally more interpretable
than MSE, especially when communicating results to non-technical
stakeholders, because it answers the question: "On average, by how
many disease-progression-score points are our predictions off?"

In the context of this model, the computed MSE of {mse:.4f} and
RMSE of {rmse:.4f} tell us that the model's predictions deviate
from the actual disease progression scores by approximately
{rmse:.2f} points on average. Given that the target values in the
dataset range roughly from 25 to 346, an error of this magnitude
is relatively large and suggests that the model explains only a
modest proportion of the variance in disease progression.

Using Simple Linear Regression with a single feature (BMI) is
inherently limited. While BMI is a meaningful clinical predictor,
disease progression is influenced by many other factors — blood
pressure, serum insulin, glucose levels, age, sex, and more — all
of which are available in the Diabetes dataset's ten features.
Relying on just one feature means the model is likely underfitting
the data; it cannot capture the full complexity of the relationship
between the predictors and the outcome. A Multiple Linear
Regression model using all ten features would almost certainly
achieve a lower MSE and RMSE, providing more accurate predictions.
Additionally, more advanced regression techniques (e.g., Ridge,
Lasso, or Elastic Net) could further improve performance through
regularisation, particularly if any multicollinearity exists among
the features.
""".format(mse=mse, rmse=rmse)

print(interpretation)


# =====================================================================
# BONUS ENHANCEMENTS
# =====================================================================


# ── Bonus 1: Multiple Linear Regression (all 10 features) ───────────
print("=" * 65)
print("BONUS 1 — Multiple Linear Regression (all 10 features)")
print("=" * 65)

X_all = diabetes.data  # all 10 features
X_all_train, X_all_test, y_all_train, y_all_test = train_test_split(
    X_all, y, test_size=0.2, random_state=42
)

model_multi = LinearRegression()
model_multi.fit(X_all_train, y_all_train)
y_pred_multi = model_multi.predict(X_all_test)

mse_multi = mean_squared_error(y_all_test, y_pred_multi)
rmse_multi = mse_multi ** 0.5

print(f"\nMultiple LR — MSE  : {mse_multi:.4f}")
print(f"Multiple LR — RMSE : {rmse_multi:.4f}")
print(f"\nSimple LR (BMI only) — RMSE : {rmse:.4f}")
print(f"Multiple LR (all features)  — RMSE : {rmse_multi:.4f}")
print(f"RMSE reduction              : {rmse - rmse_multi:.4f} ({(1 - rmse_multi / rmse) * 100:.1f}%)")


# ── Bonus 2: Residual Plot ──────────────────────────────────────────
print("\n" + "=" * 65)
print("BONUS 2 — Residual Plot")
print("=" * 65)

residuals = y_test - y_pred

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(y_pred, residuals, color="darkorange", alpha=0.7,
           edgecolors="w", linewidths=0.5, s=50)
ax.axhline(y=0, color="black", linewidth=1, linestyle="--")
ax.set_xlabel("Predicted Values", fontsize=13)
ax.set_ylabel("Residuals (Actual − Predicted)", fontsize=13)
ax.set_title("Residual Plot — Simple Linear Regression (BMI)", fontsize=15,
             fontweight="bold")
plt.tight_layout()
plt.savefig("residual_plot.png")
print("\n[✓] Residual plot saved → residual_plot.png")
plt.close()


# ── Bonus 3: R² Score ───────────────────────────────────────────────
print("\n" + "=" * 65)
print("BONUS 3 — R² Score (Coefficient of Determination)")
print("=" * 65)

r2_simple = r2_score(y_test, y_pred)
r2_multi = r2_score(y_all_test, y_pred_multi)

print(f"\nR² (Simple LR — BMI only)   : {r2_simple:.4f}")
print(f"R² (Multiple LR — all feat) : {r2_multi:.4f}")
print(
    f"\nAn R² of {r2_simple:.4f} means that BMI alone explains roughly "
    f"{r2_simple * 100:.1f}% of the variance in disease progression. "
    f"Using all 10 features raises R² to {r2_multi:.4f} "
    f"({r2_multi * 100:.1f}%), confirming that multiple features capture "
    "more of the underlying relationship."
)


# ── Bonus 4: Feature Comparison (RMSE per feature) ──────────────────
print("\n" + "=" * 65)
print("BONUS 4 — Feature Comparison (RMSE per Feature)")
print("=" * 65)

feature_results = []
for i, name in enumerate(diabetes.feature_names):
    Xi = diabetes.data[:, np.newaxis, i]
    Xi_train, Xi_test, yi_train, yi_test = train_test_split(
        Xi, y, test_size=0.2, random_state=42
    )
    m = LinearRegression().fit(Xi_train, yi_train)
    yi_pred = m.predict(Xi_test)
    rmse_i = mean_squared_error(yi_test, yi_pred) ** 0.5
    r2_i = r2_score(yi_test, yi_pred)
    feature_results.append({"Feature": name, "RMSE": round(rmse_i, 4),
                            "R²": round(r2_i, 4)})

feature_df = pd.DataFrame(feature_results).sort_values("RMSE")
print("\n" + feature_df.to_string(index=False))

best = feature_df.iloc[0]
print(f"\nMost predictive single feature: {best['Feature']} "
      f"(RMSE = {best['RMSE']:.4f}, R² = {best['R²']:.4f})")


# ── Bonus 5: Prediction Interval (Confidence Band) ──────────────────
print("\n" + "=" * 65)
print("BONUS 5 — Prediction Interval (Confidence Band)")
print("=" * 65)

# Sort X_test for clean band plotting
sort_idx = X_test.flatten().argsort()
X_test_sorted = X_test[sort_idx]
y_pred_sorted = y_pred[sort_idx]

# Estimate prediction standard deviation from residuals
pred_std = np.std(residuals)

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(X_test, y_test, color="steelblue", alpha=0.7, edgecolors="w",
           linewidths=0.5, s=50, label="Actual values")
ax.plot(X_test_sorted, y_pred_sorted, color="crimson", linewidth=2.5,
        label="Regression line")
ax.fill_between(
    X_test_sorted.flatten(),
    y_pred_sorted - 1.96 * pred_std,
    y_pred_sorted + 1.96 * pred_std,
    alpha=0.18, color="crimson", label="95% Prediction interval"
)
ax.set_xlabel("BMI", fontsize=13)
ax.set_ylabel("Disease Progression", fontsize=13)
ax.set_title("Linear Regression with 95% Prediction Interval", fontsize=15,
             fontweight="bold")
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("prediction_interval.png")
print("\n[✓] Prediction interval plot saved → prediction_interval.png")
plt.close()


# ── Summary ──────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("ALL OUTPUTS GENERATED SUCCESSFULLY ✓")
print("=" * 65)
print("""
Saved files:
  1. scatter_regression.png   — Scatter plot with regression line
  2. residual_plot.png        — Residual analysis plot
  3. prediction_interval.png  — Regression with 95% confidence band
""")
