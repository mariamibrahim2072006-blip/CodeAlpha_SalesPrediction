# %% [markdown]
# # Sales Prediction using Python
#
# CodeAlpha Data Science internship, Task 4.
#
# **Goal:** predict product sales from advertising spend on TV, radio and newspapers, and work
# out which channel actually drives sales.
#
# **Data:** `data/Advertising.csv`, 200 markets. Each row records the advertising budget in
# thousands of dollars for TV, radio and newspaper in one market, and the resulting sales in
# thousands of units.
#
# **Plan:** explore the relationships, compare regression models (including an engineered
# interaction term), evaluate the winner on a held-out test set, then read the coefficients as
# a business answer.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_PATH = ROOT / "Advertising.csv"
OUT = ROOT  # figures and result files are written next to the script

IN_NOTEBOOK = "__file__" not in globals()


def save_figure(fig, name: str) -> None:
    """Write a figure into outputs/, and free it when this runs as a plain script."""
    fig.savefig(OUT / name, bbox_inches="tight")
    if not IN_NOTEBOOK:
        plt.close(fig)


sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120
pd.set_option("display.width", 120)

FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"

# %% [markdown]
# ## 1. Load and check the data

# %%
raw = pd.read_csv(DATA_PATH)
print(f"Raw columns: {list(raw.columns)}")
df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")])
print(f"Shape after dropping the row-number column: {df.shape}")
print(f"Missing cells: {int(df.isna().sum().sum())}")
print(f"Duplicated rows: {int(df.duplicated().sum())}\n")
df.head()

# %%
df.describe().round(2)

# %% [markdown]
# All 200 rows are complete and none is duplicated. TV spend is spread over a wide range
# (0.7 to 296) while newspaper spend clusters at the low end (median 25.75), so the channels are
# not directly comparable per dollar until the coefficients are read together.

# %% [markdown]
# ## 2. How each channel relates to sales

# %%
corr = df.corr().round(3)
fig, ax = plt.subplots(figsize=(5.2, 4.2))
sns.heatmap(corr, annot=True, cmap="vlag", vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("Correlation matrix")
fig.tight_layout()
save_figure(fig, "correlation_heatmap.png")
corr

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, FEATURES):
    sns.regplot(data=df, x=col, y=TARGET, ax=ax, scatter_kws={"s": 28, "alpha": 0.7},
                line_kws={"color": "#c0504d"})
    ax.set_title(f"{col} spend vs sales")
    ax.set_xlabel(f"{col} spend (thousands of dollars)")
    ax.set_ylabel("Sales (thousands of units)")
fig.tight_layout()
save_figure(fig, "spend_vs_sales.png")

# %% [markdown]
# TV and radio both show a clear positive relationship with sales. Newspaper looks almost flat.
# The TV panel is not a straight line either: sales rise faster at high TV spend, which is a hint
# that a plain linear fit will underfit and that a curved or interaction term may help.

# %% [markdown]
# ## 3. Feature engineering and the train / test split
#
# Two derived columns are added: the TV x Radio product, which lets the effect of TV spend depend
# on radio spend, and a squared TV term, which lets the TV effect curve.

# %%
def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["TV_x_Radio"] = out["TV"] * out["Radio"]
    out["TV_squared"] = out["TV"] ** 2
    return out


data = add_features(df[FEATURES + [TARGET]])
X = data.drop(columns=[TARGET])
y = data[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
print(f"Training rows: {len(X_train)}  |  Test rows: {len(X_test)}")
print(f"Columns: {list(X.columns)}")

baseline = np.full(len(y_test), y_train.mean())
print(f"Baseline (predict the training mean) test MAE: {mean_absolute_error(y_test, baseline):.2f}")

# %% [markdown]
# ## 4. Compare models
#
# Cross-validation runs on the training rows only, so the test set stays untouched until the
# final evaluation.

# %%
models = {
    "OLS: TV + Radio + Newspaper": (["TV", "Radio", "Newspaper"],
                                    Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])),
    "OLS: TV + Radio": (["TV", "Radio"],
                        Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])),
    "OLS with TV x Radio": (["TV", "Radio", "TV_x_Radio"],
                            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])),
    "OLS with TV x Radio + TV squared": (["TV", "Radio", "TV_x_Radio", "TV_squared"],
                                         Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])),
    "Ridge (alpha=1)": (list(X.columns),
                        Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])),
    "Lasso (alpha=0.1)": (list(X.columns),
                          Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.1, max_iter=10000))])),
    "Random forest": (list(X.columns),
                      RandomForestRegressor(n_estimators=500, random_state=RANDOM_STATE)),
}

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, (cols, model) in models.items():
    r2 = cross_val_score(model, X_train[cols], y_train, cv=cv, scoring="r2")
    mae = -cross_val_score(model, X_train[cols], y_train, cv=cv, scoring="neg_mean_absolute_error")
    rows.append({"model": name, "n_features": len(cols), "cv_r2_mean": r2.mean(),
                 "cv_r2_std": r2.std(), "cv_mae_mean": mae.mean()})

comparison = pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
comparison.round(4)

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
order = comparison.sort_values("cv_r2_mean")
ax.barh(order["model"], order["cv_r2_mean"], xerr=order["cv_r2_std"], color="#3d7ea6")
ax.set_xlim(0.7, 1.0)
ax.set_xlabel("5-fold CV R-squared (training data)")
ax.set_title("Model comparison")
fig.tight_layout()
save_figure(fig, "model_comparison.png")

# %% [markdown]
# ## 5. The final model, evaluated once on the test set

# %%
best_name = comparison.loc[0, "model"]
best_cols, best_model = models[best_name]
final = best_model.fit(X_train[best_cols], y_train)
y_pred = final.predict(X_test[best_cols])

test_metrics = {
    "mae": round(float(mean_absolute_error(y_test, y_pred)), 3),
    "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 3),
    "r2": round(float(r2_score(y_test, y_pred)), 4),
}
print(f"Selected model: {best_name}")
print(f"Test MAE:  {test_metrics['mae']:.2f} thousand units")
print(f"Test RMSE: {test_metrics['rmse']:.2f} thousand units")
print(f"Test R2:   {test_metrics['r2']:.4f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

axes[0].scatter(y_test, y_pred, s=40, alpha=0.75, color="#2f6f8f")
lims = [min(y_test.min(), y_pred.min()) - 1, max(y_test.max(), y_pred.max()) + 1]
axes[0].plot(lims, lims, "--", color="#c0504d", lw=1.2, label="Perfect prediction")
axes[0].set_xlabel("Actual sales (thousands of units)")
axes[0].set_ylabel("Predicted sales (thousands of units)")
axes[0].set_title(f"Actual vs predicted - {best_name}")
axes[0].legend()

residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, s=40, alpha=0.75, color="#4c9f70")
axes[1].axhline(0, color="#c0504d", lw=1.2, linestyle="--")
axes[1].set_xlabel("Predicted sales")
axes[1].set_ylabel("Residual (actual - predicted)")
axes[1].set_title("Residuals")
fig.tight_layout()
save_figure(fig, "model_fit.png")

# %% [markdown]
# ## 6. Reading the coefficients
#
# An ordinary least squares fit with the interaction term, run on the training rows, gives
# standard errors and confidence intervals for the business answer.

# %%
ols_cols = ["TV", "Radio", "TV_x_Radio"]
ols = sm.OLS(y_train, sm.add_constant(X_train[ols_cols])).fit()
coef_table = pd.DataFrame(
    {
        "coefficient": ols.params,
        "std_error": ols.bse,
        "p_value": ols.pvalues,
        "ci_low": ols.conf_int()[0],
        "ci_high": ols.conf_int()[1],
    }
).round(6)
print(f"Training R-squared: {ols.rsquared:.4f}   Adjusted R-squared: {ols.rsquared_adj:.4f}")
coef_table

def predict_sales(frame: pd.DataFrame) -> np.ndarray:
    """Predict sales from a frame of raw spend columns using the fitted OLS model."""
    exog = sm.add_constant(add_features(frame)[ols_cols], has_constant="add")
    return ols.predict(exog).to_numpy()

# %%
simple = sm.OLS(y_train, sm.add_constant(X_train[["TV", "Radio", "Newspaper"]])).fit()
simple_table = pd.DataFrame({"coefficient": simple.params, "p_value": simple.pvalues}).round(4)
print(f"Three-channel model training R-squared: {simple.rsquared:.4f}")
simple_table

# %%
# The interaction term is easier to read as a picture than as a coefficient: the same extra
# TV budget buys more when radio spend is already high.
tv_grid = np.linspace(df["TV"].min(), df["TV"].max(), 100)
fig, ax = plt.subplots(figsize=(8, 4.6))
for q, color in [(0.25, "#9ecae1"), (0.50, "#4292c6"), (0.75, "#08519c")]:
    radio_level = float(df["Radio"].quantile(q))
    frame = pd.DataFrame({"TV": tv_grid, "Radio": radio_level})
    ax.plot(tv_grid, predict_sales(frame), color=color, lw=2.2,
            label=f"Radio spend {radio_level:.0f}")
ax.scatter(df["TV"], df[TARGET], s=14, color="grey", alpha=0.35, label="Observed markets")
ax.set_xlabel("TV spend (thousands of dollars)")
ax.set_ylabel("Predicted sales (thousands of units)")
ax.set_title("The TV effect is stronger when radio spend is higher")
ax.legend()
fig.tight_layout()
save_figure(fig, "tv_radio_interaction.png")

# %% [markdown]
# ## 7. Does newspaper spend add anything?
#
# Same data, three channels against two.

# %%
reduced = sm.OLS(y_train, sm.add_constant(X_train[["TV", "Radio"]])).fit()
print(f"R-squared with TV + Radio:             {reduced.rsquared:.4f}")
print(f"R-squared with TV + Radio + Newspaper: {simple.rsquared:.4f}")
print(f"Gain from adding newspaper:            {simple.rsquared - reduced.rsquared:.6f}")
print(f"Newspaper p-value:                     {simple.pvalues['Newspaper']:.3f}")

# %% [markdown]
# ## 8. What one extra unit of spend buys
#
# With the interaction term, the effect of TV spend is no longer a single number: it grows with
# radio spend. The marginal effects below are evaluated at the median spend of the other channel.

# %%
med_radio = float(X_train["Radio"].median())
med_tv = float(X_train["TV"].median())
marginal_tv = ols.params["TV"] + ols.params["TV_x_Radio"] * med_radio
marginal_radio = ols.params["Radio"] + ols.params["TV_x_Radio"] * med_tv
print(f"Median radio spend: {med_radio:.1f} thousand dollars")
print(f"Median TV spend:    {med_tv:.1f} thousand dollars")
print(f"Extra sales per extra $1,000 of TV, at median radio:    {marginal_tv:.4f} thousand units")
print(f"Extra sales per extra $1,000 of radio, at median TV:    {marginal_radio:.4f} thousand units")

# %%
base_row = df[FEATURES].median().to_frame().T
scenario = base_row.copy()
scenario["TV"] = scenario["TV"] + 10
pred_before = float(predict_sales(base_row)[0])
pred_after = float(predict_sales(scenario)[0])
print(f"Predicted sales at median spend: {pred_before:.2f} thousand units")
print(f"Predicted sales after +$10k on TV: {pred_after:.2f} thousand units (+{pred_after - pred_before:.2f})")

# %% [markdown]
# ## 9. Results summary

# %%
summary = {
    "rows": int(len(df)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "baseline_test_mae": round(float(mean_absolute_error(y_test, baseline)), 3),
    "best_model": best_name,
    "best_features": best_cols,
    "test_mae": test_metrics["mae"],
    "test_rmse": test_metrics["rmse"],
    "test_r2": test_metrics["r2"],
    "cv_table": comparison.round(4).to_dict(orient="records"),
    "ols_r2_train": round(float(ols.rsquared), 4),
    "ols_adj_r2_train": round(float(ols.rsquared_adj), 4),
    "coef_TV": round(float(ols.params["TV"]), 5),
    "coef_Radio": round(float(ols.params["Radio"]), 5),
    "coef_TV_x_Radio": round(float(ols.params["TV_x_Radio"]), 6),
    "p_TV_x_Radio": float(ols.pvalues["TV_x_Radio"]),
    "coef_Newspaper_simple": round(float(simple.params["Newspaper"]), 5),
    "p_Newspaper": round(float(simple.pvalues["Newspaper"]), 4),
    "r2_gain_newspaper": round(float(simple.rsquared - reduced.rsquared), 6),
    "marginal_tv_at_median_radio": round(float(marginal_tv), 4),
    "marginal_radio_at_median_tv": round(float(marginal_radio), 4),
    "predicted_sales_median_spend": round(pred_before, 2),
    "predicted_sales_plus_10k_tv": round(pred_after, 2),
}
print(json.dumps(summary, indent=2))
with open(OUT / "metrics.json", "w") as fh:
    json.dump(summary, fh, indent=2)
print(f"\nSaved to {OUT / 'metrics.json'}")
