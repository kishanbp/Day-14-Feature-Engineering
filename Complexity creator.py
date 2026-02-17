import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
import pandas as pd

# Step 1: Synthetic data with a non-linear (quadratic) relationship
np.random.seed(42)
X = np.random.uniform(-3, 3, size=(100, 1))
y = 2 * X[:, 0]**2 + 3 * X[:, 0] + np.random.normal(0, 2, size=100)

# Step 2: Train linear regression on original feature
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_linear = lin_reg.predict(X)
r2_linear = r2_score(y, y_pred_linear)

# Step 3: Generate 2nd-degree polynomial features (squared + interaction terms)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

# Optional: Inspect generated features
feature_names = poly.get_feature_names_out(["x"])
df_features = pd.DataFrame(X_poly, columns=feature_names)
print("Sample of polynomial features:\n", df_features.head())

# Step 4: Train linear regression on polynomial features
lin_reg_poly = LinearRegression()
lin_reg_poly.fit(X_poly, y)
y_pred_poly = lin_reg_poly.predict(X_poly)
r2_poly = r2_score(y, y_pred_poly)

# Step 5: Compare R^2 scores
print(f"\nR^2 score with original feature: {r2_linear:.3f}")
print(f"R^2 score with 2nd-degree polynomial features: {r2_poly:.3f}")
