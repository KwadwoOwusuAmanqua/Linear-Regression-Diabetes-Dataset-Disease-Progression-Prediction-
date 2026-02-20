"""
Linear Regression — Diabetes Dataset (Disease Progression Prediction)
=====================================================================
A complete Simple Linear Regression pipeline using scikit-learn's Diabetes
dataset. BMI is used as the single independent variable to predict disease
progression one year after baseline.

```python
Author : Kwadwo Owusu Amanqua
```
Date   : 2026-02-19
"""

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # non-interactive backend (saves to file)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Set a clean visual style
sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150})


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load the Dataset and Select Features
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("STEP 1 — Load the Dataset and Select Features")
print("=" * 70)

diabetes = load_diabetes(return_X_y=False)

print(f"\nDataset shape        : {diabetes.data.shape}")
print(f"Feature names        : {diabetes.feature_names}")
print(f"\nDataset description  :\n{diabetes.DESCR[:600]}...")   # first 600 chars

# Select BMI (column index 2) as the single independent variable
X = diabetes.data[:, np.newaxis, 2]          # shape: (442, 1)
y = diabetes.target                          # shape: (442,)

print(f"\nX (BMI) shape        : {X.shape}")
print(f"y (target) shape     : {y.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Split the Dataset into Training and Testing Sets
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 2 — Split the Dataset into Training and Testing Sets")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
)

print(f"\nX_train shape : {X_train.shape}")
print(f"X_test  shape : {X_test.shape}")
print(f"y_train shape : {y_train.shape}")
print(f"y_test  shape : {y_test.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Train the Linear Regression Model
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 3 — Train the Linear Regression Model")
print("=" * 70)

model = LinearRegression()
model.fit(X_train, y_train)

print(f"\nCoefficient (slope) : {model.coef_[0]:.4f}")
print(f"Intercept           : {model.intercept_:.4f}")
print(
    "\nInterpretation: The coefficient tells us that for every one-unit "
    "increase in the standardised BMI value, the predicted disease "
    f"progression score increases by approximately {model.coef_[0]:.2f} units."
)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Predict on the Test Set
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 4 — Predict on the Test Set")
print("=" * 70)

y_pred = model.predict(X_test)

# Side-by-side comparison of first 10 predictions vs actuals
comparison = pd.DataFrame({
    "Actual": y_test[:10],
    "Predicted": np.round(y_pred[:10], 2),
    "Error": np.round(y_test[:10] - y_pred[:10], 2),
})
print("\nFirst 10 Predicted vs Actual values:")
print(comparison.to_string(index=True))

# ── Scatter Plot with Regression Line ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(X_test, y_test, color="#3b82f6", alpha=0.7, edgecolors="white",
           linewidth=0.5, s=60, label="Actual values", zorder=3)
ax.plot(X_test, y_pred, color="#ef4444", linewidth=2.5,
        label="Regression line", zorder=4)
ax.set_xlabel("BMI (standardised)", fontsize=13)
ax.set_ylabel("Disease Progression", fontsize=13)
ax.set_title("Linear Regression — BMI vs Disease Progression",
             fontsize=15, fontweight="bold")
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("linear_regression_plot.png")
print("\n✓ Scatter plot saved to  →  linear_regression_plot.png")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Compute MSE, RMSE and Interpret the Results
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 5 — Compute MSE, RMSE and Interpret the Results")
print("=" * 70)

mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print(f"\nMean Squared Error  (MSE)  : {mse:.4f}")
print(f"Root Mean Squared Error (RMSE) : {rmse:.4f}")

# ── Detailed Interpretation (≥ 150 words) ─────────────────────────────────
interpretation = """
INTERPRETATION
──────────────
Mean Squared Error (MSE) is the average of the squared differences between
the actual and predicted disease-progression scores. By squaring each error,
MSE disproportionately penalises larger mistakes; a single prediction that
is far off from the true value will inflate the MSE significantly more than
several small misses. A low MSE indicates that the model's predictions are
tightly clustered around the actual values, whereas a high MSE signals
systematic or large individual errors.

Root Mean Squared Error (RMSE) is simply the square root of MSE. Its key
advantage is that it returns the error metric back to the same unit of
measurement as the target variable — in this case, the disease-progression
score. This makes RMSE far more interpretable than MSE, especially when
communicating results to non-technical stakeholders: instead of saying "the
average squared error is X", we can say "on average the model's predictions
are off by roughly Y points on the disease-progression scale."

With an MSE of {mse:.4f} and an RMSE of {rmse:.4f}, the model's predictions
deviate from the actual disease-progression scores by about {rmse:.1f} points
on average. Given that the target variable ranges from roughly 25 to 346
(a span of ~321 points), an RMSE of ~{rmse:.0f} represents a non-trivial
error — roughly {rmse_pct:.1f}% of the target range.

MODEL ASSESSMENT: Simple Linear Regression with only BMI as a predictor
clearly underfits the data. While BMI does have a positive linear association
with disease progression, a single feature cannot capture the complex,
multi-factor nature of diabetes progression. The remaining nine features in
the dataset (age, sex, blood pressure, serum measurements, etc.) carry
additional predictive signal that this model ignores entirely.

LIMITATIONS: Using one feature out of ten inherently limits predictive power.
A Multiple Linear Regression model that incorporates all ten features would
almost certainly achieve a lower MSE and RMSE by leveraging the combined
explanatory power of all available predictors.
"""

rmse_pct = rmse / (y.max() - y.min()) * 100
print(interpretation.format(mse=mse, rmse=rmse, rmse_pct=rmse_pct))


# ══════════════════════════════════════════════════════════════════════════════
# BONUS 1 — Multiple Linear Regression (all 10 features)
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("BONUS 1 — Multiple Linear Regression (all 10 features)")
print("=" * 70)

X_all = diabetes.data                       # all 10 features
X_all_train, X_all_test, y_all_train, y_all_test = train_test_split(
    X_all, y, test_size=0.2, random_state=42,
)

model_multi = LinearRegression()
model_multi.fit(X_all_train, y_all_train)
y_pred_multi = model_multi.predict(X_all_test)

mse_multi = mean_squared_error(y_all_test, y_pred_multi)
rmse_multi = mse_multi ** 0.5

print(f"\nMultiple LR  MSE  : {mse_multi:.4f}")
print(f"Multiple LR  RMSE : {rmse_multi:.4f}")
print(f"Simple   LR  RMSE : {rmse:.4f}")
print(f"Improvement        : {((rmse - rmse_multi) / rmse) * 100:.1f}% lower RMSE")


# ══════════════════════════════════════════════════════════════════════════════
# BONUS 2 — Residual Plot
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("BONUS 2 — Residual Plot")
print("=" * 70)

residuals = y_test - y_pred

fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.scatter(y_pred, residuals, color="#8b5cf6", alpha=0.7, edgecolors="white",
            linewidth=0.5, s=60, zorder=3)
ax2.axhline(y=0, color="#ef4444", linewidth=2, linestyle="--", zorder=4)
ax2.set_xlabel("Predicted Values", fontsize=13)
ax2.set_ylabel("Residuals (Actual − Predicted)", fontsize=13)
ax2.set_title("Residual Plot — Simple Linear Regression (BMI)",
              fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("residual_plot.png")
print("✓ Residual plot saved to  →  residual_plot.png")


# ══════════════════════════════════════════════════════════════════════════════
# BONUS 3 — R² Score
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("BONUS 3 — R² Score (Coefficient of Determination)")
print("=" * 70)

r2 = r2_score(y_test, y_pred)
r2_multi = r2_score(y_all_test, y_pred_multi)

print(f"\nR² (Simple  — BMI only) : {r2:.4f}")
print(f"R² (Multiple — all 10)  : {r2_multi:.4f}")
print(
    f"\nThe Simple model explains {r2 * 100:.1f}% of the variance in disease "
    f"progression using BMI alone, while the Multiple model explains "
    f"{r2_multi * 100:.1f}% using all 10 features."
)


# ══════════════════════════════════════════════════════════════════════════════
# BONUS 4 — Feature Comparison (RMSE per feature)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("BONUS 4 — Feature Comparison (RMSE per feature)")
print("=" * 70)

feature_rmse = {}
for i, name in enumerate(diabetes.feature_names):
    Xi = diabetes.data[:, np.newaxis, i]
    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(
        Xi, y, test_size=0.2, random_state=42
    )
    m = LinearRegression().fit(Xi_tr, yi_tr)
    pred = m.predict(Xi_te)
    feature_rmse[name] = mean_squared_error(yi_te, pred) ** 0.5

rmse_df = (
    pd.DataFrame.from_dict(feature_rmse, orient="index", columns=["RMSE"])
    .sort_values("RMSE")
)
print(f"\n{rmse_df.to_string()}")
print(f"\nBest single feature : {rmse_df.index[0]} (RMSE = {rmse_df.iloc[0, 0]:.4f})")

# ── Bar chart of RMSE by feature ──────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(10, 6))
colors = ["#22c55e" if n == rmse_df.index[0] else "#3b82f6" for n in rmse_df.index]
ax3.barh(rmse_df.index, rmse_df["RMSE"], color=colors, edgecolor="white", height=0.6)
ax3.set_xlabel("RMSE", fontsize=13)
ax3.set_title("Simple Linear Regression RMSE — Feature Comparison",
              fontsize=15, fontweight="bold")
ax3.invert_yaxis()
plt.tight_layout()
plt.savefig("feature_comparison.png")
print("✓ Feature comparison chart saved to  →  feature_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("✅  All steps completed successfully.")
print("=" * 70)
