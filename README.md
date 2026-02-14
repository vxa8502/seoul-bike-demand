# Seoul Bike Sharing Demand Forecasting

Predicting hourly bike rentals using weather, temporal patterns, and recent demand data.

## Summary

A 1-hour-ahead demand forecasting model for Seoul's bike-sharing system.

| Metric | Test | CV (5-fold) |
|--------|------|-------------|
| R² | 0.955 | 0.849 ± 0.105 |
| RMSE | 126 bikes/hour | — |

**Caveats:**
- Test R² (0.955) assumes real-time demand data. Without lag features, R² = 0.750.
- Test outperforms CV because autumn has stable patterns. CV includes spring (R² = 0.657).

**Key insight:** Feature engineering delivers 6x the gain of algorithm upgrades. Reliable demand monitoring matters more than model sophistication.

## The Problem

Urban bike-sharing systems face a timing problem: bikes must be positioned *before* demand arrives. An hour late means empty stations during rush hour. Overpredicting wastes redistribution resources.

Seoul's Ddareungi system operates ~45,000 bikes across 2,700+ stations. At this scale, prediction errors compound:

- **Temporal:** Demand peaks at 8 AM and 6 PM on workdays, flattens on weekends
- **Seasonal:** Summer demand is 4.6x winter; spring transitions are volatile
- **Weather-dependent:** Rain suppresses demand; temperature drives it

This is a regression problem. Classification into "low/medium/high" loses critical precision—operators need to know whether to deploy 800 or 2,000 bikes.

## Data

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) (CC BY 4.0)

| Attribute | Value |
|-----------|-------|
| Period | December 2017 - November 2018 |
| Raw observations | 8,760 hourly records |
| After removing closures | 8,465 |
| Training set | 6,744 (2017-12-01 to 2018-09-10) |
| Test set | 1,697 (2018-09-11 to 2018-11-30) |

**Quality decisions:**

- Removed 295 system closure records ("Functioning Day = No") representing unavailable service, not suppressed demand
- Dropped Dew Point Temperature (r = 0.91 with Temperature, causing multicollinearity)
- Chronological 80/20 split preserves temporal ordering required for time series evaluation

### Target Distribution

<img src="figures/target_distribution.png" width="600">

| Statistic | Value |
|-----------|-------|
| Mean | 705 bikes/hour |
| Median | 505 bikes/hour |
| Std Dev | 645 bikes/hour |
| Skewness | 1.15 (right-skewed) |

The right skew reflects high-demand outliers during rush hours. Tree-based methods handle this naturally without target transformation.

## Exploratory Analysis

### Temporal Patterns

<img src="figures/hourly_pattern.png" width="600">

Demand shows classic commuter behavior: bimodal peaks at 8 AM and 6 PM on weekdays.

<img src="figures/seasonal_pattern.png" width="600">

| Pattern | Finding |
|---------|---------|
| Weekday vs Weekend | +9.6% higher on weekdays |
| Summer vs Winter | 4.6x higher in summer |
| Peak hours | 8 AM, 6 PM |

### Weather Effects

<img src="figures/correlation_heatmap.png" width="600">

| Feature | Correlation with Demand |
|---------|------------------------|
| Temperature | +0.56 |
| Hour | +0.43 |
| Solar Radiation | +0.27 |
| Humidity | -0.20 |

These bivariate correlations understate the importance of lag features, which dominate in the full model.

<img src="figures/weather_distributions.png" width="700">

Three weather features are zero-inflated: Rainfall (94% zeros), Snowfall (95% zeros), and Solar Radiation (49% zeros from nighttime). Tree models learn threshold effects from these distributions naturally.

## Feature Engineering

### Cyclical Encoding

Raw hour values create artificial discontinuity: hour 23 and hour 0 appear maximally distant when they're adjacent. Sine/cosine encoding places them correctly on the unit circle:

```
hour_sin = sin(2pi x hour / 24)
hour_cos = cos(2pi x hour / 24)
```

Both components are necessary—sine alone creates ambiguity where hours 6 and 18 map to identical values. The same encoding applies to month and day-of-week. Note: empirical benefit over raw encoding is small for tree models (+0.015 CV R², not statistically significant), but the geometric reasoning is sound.

### Lag Features

Three lag features capture temporal autocorrelation:

| Feature | Definition |
|---------|------------|
| `lag_1h` | Previous hour's demand |
| `lag_24h` | Same hour yesterday |
| `lag_rolling_24h` | 24-hour rolling mean |

For 1-hour-ahead forecasting, previous-hour demand is available at prediction time. The first 24 training hours are dropped (no valid `lag_24h`), and test predictions use ground truth lags—simulating operational monitoring where recent demand is known.

### Feature Summary

| Component | Count | Treatment |
|-----------|-------|-----------|
| Numerical (weather) | 7 | MinMaxScaler |
| Lag features | 3 | MinMaxScaler |
| Categorical (seasons, holiday) | 6 | One-hot |
| Cyclical (hour, month, day) | 6 | sin/cos pairs |
| Binary (weekend) | 1 | Passthrough |
| **Total** | **23** | |

Scaling fitted on training data only.

## Modeling

### Validation Strategy

Random train/test splits would allow training on October to predict September—impossible in production. Chronological split ensures the model only sees past data when making predictions.

TimeSeriesSplit cross-validation (5 folds, 24-hour gap) extends this principle. Each fold trains on earlier data and validates on later data. Hyperparameter tuning uses 3-fold TimeSeriesSplit for computational efficiency.

RMSE serves as the primary metric because it penalizes large errors quadratically. For demand forecasting, a 500-bike error during rush hour costs more than five 100-bike errors during quiet periods.

### Baselines

| Baseline | Test R² |
|----------|---------|
| Hourly Mean | 0.395 |
| Same-Hour-Yesterday | 0.450 |
| Linear (baseline features) | 0.474 |
| XGBoost (baseline features) | 0.531 |

Same-hour-yesterday (persistence baseline) establishes what "repeat yesterday's pattern" achieves without learning.

### Cross-Validation Results

<img src="figures/model_comparison.png" width="600">

| Model | CV R² |
|-------|-------|
| Linear Regression | 0.784 ± 0.029 |
| Lasso | 0.785 ± 0.029 |
| Random Forest | 0.837 ± 0.107 |
| XGBoost | 0.849 ± 0.105 |

### Test Results

| Model | Test R² |
|-------|---------|
| Linear Regression | 0.805 |
| Lasso | 0.801 |
| Random Forest | 0.948 |
| XGBoost | 0.955 |

XGBoost marginally outperforms Random Forest (0.955 vs 0.948). The difference falls within CV standard deviation—both would serve comparably in production. XGBoost selected for consistency with industry practice on tabular data.

**Hyperparameters** (GridSearchCV with 3-fold TimeSeriesSplit):

| Parameter | Value |
|-----------|-------|
| learning_rate | 0.03 |
| max_depth | 6 |
| n_estimators | 500 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |

## Results

### Final Model Performance

XGBoost on held-out test set (September-November 2018):

| Metric | Value |
|--------|-------|
| R² | 0.955 (95% CI: 0.948-0.962) |
| RMSE | 126 bikes/hour (18% of mean) |
| MAE | 82 bikes/hour |
| MAPE | 22% |
| Within ±20% | 83.7% of predictions |

Bootstrap CI uses IID resampling; block bootstrap would better preserve temporal correlation—true CI may be wider.

### Decomposing the Improvement

The 2x2 design isolates contributions from features and algorithms:

|  | Baseline Features | Engineered | Feature Gain |
|--|-------------------|------------|--------------|
| **Linear** | 0.474 | 0.805 | +0.331 |
| **XGBoost** | 0.531 | 0.955 | +0.424 |
| **Algorithm Gain** | +0.057 | +0.150 | |

**Reading the table:**

- Starting from baseline Linear (0.474), feature engineering alone gains +0.331
- Starting from baseline Linear, algorithm upgrade alone gains +0.057
- The **6:1 ratio** shows feature engineering dominates

**The interaction effect (+0.094):** Features help XGBoost more (+0.424) than Linear (+0.331). Tree models exploit nonlinear relationships—cyclical hour encoding interacts with temperature, lag features interact with day-of-week. Linear models miss these multiplicative effects.

**Lag feature contribution:** Removing lag features drops test R² from 0.955 to 0.750. This 0.205-point contribution exceeds the 0.150-point gain from upgrading Linear to XGBoost on engineered features.

### Feature Importance

<img src="figures/feature_importance.png" width="700">

*Importance values are gain-based (MDI for Random Forest, total gain for XGBoost); each model sums to 1.0.*

| Rank | Feature | XGBoost Importance |
|------|---------|-------------------|
| 1 | `lag_1h` | 0.53 |
| 2 | `lag_24h` | 0.12 |
| 3 | `hour_sin` | 0.08 |
| 4 | `Seasons_Winter` | 0.05 |
| 5 | `hour_cos` | 0.03 |

Lag features dominate. The model learns that recent demand predicts current demand better than weather—demand exhibits strong temporal autocorrelation. This explains why monitoring infrastructure matters more than algorithmic sophistication for short-term forecasting.

## Error Analysis

### Calibration

<img src="figures/calibration_plot.png" width="550">

| Demand Range | Actual | Predicted | Bias |
|--------------|--------|-----------|------|
| 2-304 | 158 | 200 | +26% |
| 304-684 | 507 | 494 | -3% |
| 684-989 | 835 | 811 | -3% |
| 989-1377 | 1,149 | 1,107 | -4% |
| 1377-3277 | 1,816 | 1,721 | -5% |

The model overpredicts at low demand (+26%) and systematically underpredicts above 684 bikes/hour (-3% to -5%). This regression toward the mean matters most at peaks: 5% underprediction during rush hour means empty stations.

### Error by Hour

<img src="figures/error_heatmap.png" width="550">

| Hour | MAE | Avg Demand | Relative Error |
|------|-----|------------|----------------|
| 6 PM | 291 | 1,924 | 15.1% |
| 8 AM | 146 | 1,315 | 11.1% |
| 7 AM | 141 | 758 | 18.6% |

Evening rush (6 PM) has the highest absolute error. Morning commute timing is constrained by work schedules—people must arrive by 9 AM. Evening departures vary with flexible schedules, errands, and social activities, making demand harder to predict.

### Seasonal Transitions

Cross-validation reveals when predictions degrade:

| Fold | Period | R² |
|------|--------|-----|
| 1 | Jan-Mar (winter) | 0.875 |
| 2 | Mar-Apr (transition) | 0.657 |
| 3 | Apr-Jun | 0.831 |
| 4 | Jun-Jul (summer) | 0.929 |
| 5 | Jul-Sep | 0.955 |

Fold 2 validates on the winter-to-spring transition when demand patterns shift. The model trains on winter data and predicts spring—lag features from winter patterns become less informative as behavior changes. The test period (autumn) avoids such transitions, contributing to higher test than CV performance.

## Discussion

### What This Means

The 6:1 ratio (features vs algorithms) and the 0.205-point lag contribution point to the same conclusion: **for short-term forecasting, data infrastructure matters more than model complexity.** Investing in reliable, low-latency demand monitoring will likely improve predictions more than tuning hyperparameters or trying fancier algorithms.

The spring transition failure (R² = 0.657) reveals the limit of this approach—lag-based models assume recent patterns predict current behavior. When that assumption breaks (regime changes, external shocks), the model degrades.

### Limitations

- **Autumn-only test period.** September-November has stable patterns. The CV estimate (0.849 ± 0.105) better reflects year-round expectations.

- **Pipeline latency not tested.** Test evaluation assumes demand data is available immediately. Production performance depends on monitoring infrastructure reliability.

- **Pre-COVID data.** 2017-2018 mobility patterns differ from post-pandemic behavior.

- **City-level aggregates.** Production rebalancing needs station-level predictions. This dataset doesn't support spatial modeling.

### Recommendations

**1. Prioritize monitoring infrastructure.** Lag features contribute more than algorithm upgrades. Investment in reliable demand sensing improves predictions more than model complexity.

**2. Buffer evening rush inventory.** Hour 18 errors average 291 bikes with systematic 5% underprediction at high demand. Maintain surplus during evening rush.

**3. Increase margins during transitions.** Spring shows R² = 0.657 vs 0.929+ for stable periods. Widen prediction intervals during regime changes.

**4. Establish retraining triggers.** Implement monthly retraining and error monitoring to detect drift from 2017-2018 patterns.

---

## Reproducing Results

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install matplotlib seaborn scikit-learn xgboost statsmodels ucimlrepo pandas numpy scipy
python lab.py
```

**Outputs:**
- `figures/` - 9 visualizations
- `results.txt` - complete metrics for verification

All stochastic operations use `RANDOM_STATE = 42`.

## Tools

Python 3, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, statsmodels

## License

Dataset: CC BY 4.0 (UCI Machine Learning Repository)
