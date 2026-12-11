# Sales Prediction using Python

CodeAlpha Data Science Internship — Task 4

Mariam Ibrahim · Student ID CA/DF1/438128

## What this project does

Predicts product sales from advertising spend on TV, radio and newspapers, compares seven
regression models, and reads the result as a business answer: which channel actually drives
sales, and by how much.

## Dataset

`Advertising.csv` — 200 markets. Each row records the advertising budget in thousands of
dollars for TV, radio and newspaper in one market, and the resulting sales in thousands of
units. All 200 rows are complete and none is duplicated.

Source: the Kaggle dataset linked in the task,
https://www.kaggle.com/datasets/bumba5341/advertisingcsv.

## Approach

1. **Exploratory analysis** — correlation matrix and spend-against-sales plots. TV and radio
   both show a clear positive relationship; newspaper looks flat, and the TV relationship
   visibly curves upward.
2. **Feature engineering** — two derived columns: `TV_x_Radio` (lets the TV effect depend on
   radio spend) and `TV_squared` (lets the TV effect curve).
3. **Model comparison** — seven candidates, 5-fold cross-validation on the 160 training rows
   only, with the 40-row test set untouched until the end.
4. **Final evaluation** — the best cross-validated model is scored once on the test set.
5. **Interpretation** — an OLS fit with confidence intervals, a test of whether newspaper
   spend adds anything, and the marginal effect of each channel.

## Results

Cross-validation on the training rows:

| Model | Features | CV R² | CV MAE |
|---|---:|---:|---:|
| Random forest (500 trees) | 5 | 0.9843 ± 0.0101 | 0.42 |
| OLS with TV x Radio + TV squared | 4 | 0.9817 ± 0.0166 | 0.43 |
| Ridge (alpha=1) | 5 | 0.9797 ± 0.0205 | 0.42 |
| OLS with TV x Radio | 3 | 0.9590 ± 0.0279 | 0.68 |
| Lasso (alpha=0.1) | 5 | 0.9581 ± 0.0309 | 0.67 |
| OLS: TV + Radio | 2 | 0.8736 ± 0.0726 | 1.22 |
| OLS: TV + Radio + Newspaper | 3 | 0.8703 ± 0.0718 | 1.24 |

Held-out test set (40 markets):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline (predict the training mean) | 4.96 | 5.63 | -0.00 |
| Random forest, engineered features | **0.42** | **0.53** | **0.9911** |

On average the model is off by 0.42 thousand units of sales, against 4.96 for the
predict-the-average baseline.

## What the numbers say

**Newspaper spend does not predict sales.** Adding it to the TV + Radio model moves R² by
0.0001 and its coefficient is not distinguishable from zero (p = 0.70). The apparent newspaper
effect in the raw data is mostly radio spend that happens to move with it.

**TV and radio reinforce each other.** The interaction term is highly significant
(p < 0.001) and lifts training R² from 0.896 to 0.966 on its own. The effect of extra TV spend
grows with radio spend: at median radio spend, an extra $1,000 of TV is associated with about
0.042 thousand extra units; an extra $1,000 of radio, at median TV spend, with about 0.193
thousand units.

**Concretely:** at median spend in all three channels the fitted model predicts 14.02 thousand
units of sales; adding $10,000 to TV moves that to 14.46 thousand, a 3% lift.

**What this does not say.** These are associations from 200 markets observed once, not a
controlled experiment. The coefficients say where sales and spend move together; they are not
proof that moving a budget causes the same change. The correct next step before reallocating a
real budget is a controlled test, and predictions should stay inside the observed spend ranges
(TV 0.7 to 296.4, radio 0 to 49.6, newspaper 0.3 to 114.0).

## Files

```
├── analysis.py                 # the whole analysis, runnable top to bottom
├── sales_prediction.ipynb      # same code as a notebook, with all outputs and plots
├── Advertising.csv             # dataset (200 markets)
├── correlation_heatmap.png
├── spend_vs_sales.png
├── model_comparison.png        # cross-validated scores of the seven models
├── model_fit.png               # actual vs predicted and residuals on the test set
├── tv_radio_interaction.png    # the TV effect at three radio budgets
├── metrics.json                # every number quoted above
├── requirements.txt
└── README.md
```

Running `analysis.py` rewrites the figures and `metrics.json` in this folder.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
```

The random seed is fixed at 42, so the figures and `outputs/metrics.json` reproduce exactly.
No internet access and no credentials are needed.

## Libraries

pandas, NumPy, scikit-learn, statsmodels, Matplotlib, seaborn.
