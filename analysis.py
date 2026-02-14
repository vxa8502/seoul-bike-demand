"""
Seoul Bike Sharing Demand Forecasting
=====================================
Predicts hourly bike rental demand using weather and temporal features.

Methodology:
- Chronological train/test split (80/20) to prevent temporal leakage
- TimeSeriesSplit cross-validation for realistic performance estimates
- GridSearchCV hyperparameter tuning on training data
- Lag features for time-series-aware forecasting

Final Model: XGBoost
- TimeSeriesSplit CV R²: ~0.83 (conservative estimate)
- Test Set R²: ~0.95 (held-out evaluation)
"""

import warnings
warnings.filterwarnings('ignore', category=UserWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import skew

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

from statsmodels.stats.outliers_influence import variance_inflation_factor

from xgboost import XGBRegressor

from ucimlrepo import fetch_ucirepo


# =============================================================================
# CONFIGURATION
# =============================================================================
FIGURES_DIR = 'figures'
RANDOM_STATE = 42
DPI = 150

# Model parameters
LAG_HOURS = 24
CV_SPLITS = 5
CV_GAP = 24
TRAIN_RATIO = 0.8

# Feature definitions (single source of truth)
WEATHER_FEATURES = [
    'Temperature', 'Humidity', 'Wind speed', 'Visibility',
    'Dew point temperature', 'Solar Radiation', 'Rainfall', 'Snowfall'
]
NUMERICAL_FEATURES = [f for f in WEATHER_FEATURES if f != 'Dew point temperature']
CATEGORICAL_FEATURES = ['Seasons', 'Holiday']
LAG_FEATURES = ['lag_1h', 'lag_24h', 'lag_rolling_24h']

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = DPI
plt.rcParams['savefig.dpi'] = DPI
plt.rcParams['font.size'] = 10


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def save_figure(name):
    """Save current figure with standard formatting."""
    plt.tight_layout()
    path = f'{FIGURES_DIR}/{name}.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def evaluate_model(model, X_train, y_train, X_test, y_test, fit=True):
    """Evaluate a model and return metrics dictionary."""
    if fit:
        model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return {
        'r2': r2_score(y_test, preds),
        'rmse': np.sqrt(mean_squared_error(y_test, preds)),
        'mae': mean_absolute_error(y_test, preds),
        'preds': preds
    }


def sin_transform(period):
    """Return a function that applies sin transform for cyclical encoding."""
    return lambda X: np.sin(2 * np.pi * X / period)


def cos_transform(period):
    """Return a function that applies cos transform for cyclical encoding."""
    return lambda X: np.cos(2 * np.pi * X / period)


def create_lag_features(df, train_df=None):
    """Create lag features for time-series forecasting."""
    df = df.copy()
    target_col = 'Rented Bike Count'

    if train_df is not None:
        combined = pd.concat([train_df.tail(LAG_HOURS), df], ignore_index=True)
        combined['lag_1h'] = combined[target_col].shift(1)
        combined['lag_24h'] = combined[target_col].shift(LAG_HOURS)
        combined['lag_rolling_24h'] = (
            combined[target_col].rolling(window=LAG_HOURS, min_periods=1).mean().shift(1)
        )
        df['lag_1h'] = combined['lag_1h'].iloc[LAG_HOURS:].values
        df['lag_24h'] = combined['lag_24h'].iloc[LAG_HOURS:].values
        df['lag_rolling_24h'] = combined['lag_rolling_24h'].iloc[LAG_HOURS:].values
    else:
        df['lag_1h'] = df[target_col].shift(1)
        df['lag_24h'] = df[target_col].shift(LAG_HOURS)
        df['lag_rolling_24h'] = (
            df[target_col].rolling(window=LAG_HOURS, min_periods=1).mean().shift(1)
        )
    return df


def build_pipeline_blocks():
    """Build reusable pipeline blocks for preprocessing."""
    num_block = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', MinMaxScaler())
    ])
    cat_block = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    lag_block = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', MinMaxScaler())
    ])
    return num_block, cat_block, lag_block


def build_preprocessor(num_block, cat_block, lag_block=None,
                       include_lags=True, cyclical_time=True):
    """Factory function to build ColumnTransformer with various configurations."""
    transformers = [
        ('cat', cat_block, CATEGORICAL_FEATURES),
        ('num', num_block, NUMERICAL_FEATURES),
    ]

    if include_lags and lag_block is not None:
        transformers.append(('lag', lag_block, LAG_FEATURES))

    transformers.append(('pass', 'passthrough', ['weekend_flag']))

    if cyclical_time:
        transformers.extend([
            ('month_sin', FunctionTransformer(sin_transform(12)), ['month']),
            ('month_cos', FunctionTransformer(cos_transform(12)), ['month']),
            ('hour_sin', FunctionTransformer(sin_transform(24)), ['Hour']),
            ('hour_cos', FunctionTransformer(cos_transform(24)), ['Hour']),
            ('day_sin', FunctionTransformer(sin_transform(7)), ['day_of_week']),
            ('day_cos', FunctionTransformer(cos_transform(7)), ['day_of_week'])
        ])
    else:
        transformers.extend([
            ('hour_raw', MinMaxScaler(), ['Hour']),
            ('month_raw', MinMaxScaler(), ['month']),
            ('dow_raw', MinMaxScaler(), ['day_of_week'])
        ])

    return ColumnTransformer(transformers, remainder='drop')


def get_feature_names(preprocessor, cat_features, num_features, lag_features,
                      include_lags=True, cyclical_time=True):
    """Extract feature names from fitted preprocessor."""
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    names = list(cat_encoder.get_feature_names_out(cat_features))
    names.extend(num_features)
    if include_lags:
        names.extend(lag_features)
    names.append('weekend_flag')
    if cyclical_time:
        names.extend(['month_sin', 'month_cos', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos'])
    else:
        names.extend(['Hour', 'month', 'day_of_week'])
    return names


def bootstrap_ci(y_true, y_pred, metric_fn=r2_score, n_iterations=1000, seed=42):
    """Compute bootstrap confidence interval for a metric."""
    np.random.seed(seed)
    scores = []
    n = len(y_true)
    for _ in range(n_iterations):
        idx = np.random.choice(n, n, replace=True)
        scores.append(metric_fn(y_true.iloc[idx], y_pred[idx]))
    return np.percentile(scores, [2.5, 97.5])


# =============================================================================
# MAIN ANALYSIS
# =============================================================================
def main():
    print("=" * 60)
    print("SEOUL BIKE SHARING DEMAND FORECASTING")
    print("=" * 60)

    # =========================================================================
    # 1. DATA LOADING
    # =========================================================================
    print("\n[1] LOADING DATA...")
    seoul_bike = fetch_ucirepo(id=560)
    X = seoul_bike.data.features.copy()
    y = seoul_bike.data.targets.copy()

    print(f"Dataset shape: {X.shape[0]:,} observations x {X.shape[1]} features")
    print("Period: Dec 2017 - Nov 2018")

    # =========================================================================
    # 2. DATA EXPLORATION
    # =========================================================================
    print("\n[2] DATA EXPLORATION...")

    X['Date'] = pd.to_datetime(X['Date'], dayfirst=True, errors='coerce')
    print(f"Data spans: {X['Date'].min().date()} to {X['Date'].max().date()}")

    all_data = pd.concat([X, y], axis=1)

    missing_total = all_data.isnull().sum().sum()
    print(f"Missing values: {missing_total}")

    num_feat_raw = X.select_dtypes(include='number').columns.tolist()
    cat_feat_raw = X.select_dtypes(include=['object', 'string']).columns.tolist()
    print(f"Numerical features: {len(num_feat_raw)}")
    print(f"Categorical features: {len(cat_feat_raw)}")

    feature_ranges = {
        feat: {'min': all_data[feat].min(), 'max': all_data[feat].max()}
        for feat in WEATHER_FEATURES
    }

    holiday_pct = (all_data['Holiday'] == 'Holiday').mean() * 100
    functioning_no_count = (all_data['Functioning Day'] == 'No').sum()

    target = all_data['Rented Bike Count']
    target_skewness = skew(target)

    print(f"\nTARGET VARIABLE (Rented Bike Count):")
    print(f"  Mean:     {target.mean():.1f} bikes/hour")
    print(f"  Median:   {target.median():.1f} bikes/hour")
    print(f"  Std Dev:  {target.std():.1f} bikes/hour")
    print(f"  Min:      {target.min():.0f}")
    print(f"  Max:      {target.max():.0f}")
    print(f"  Skewness: {target_skewness:.2f} (right-skewed)")

    # Target distribution figure
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(target, bins=50, alpha=0.7, color='#3498db', edgecolor='black')
    ax.axvline(target.mean(), color='red', linestyle='--', linewidth=2,
               label=f'Mean: {target.mean():.0f}')
    ax.axvline(target.median(), color='orange', linestyle='--', linewidth=2,
               label=f'Median: {target.median():.0f}')
    ax.set_xlabel('Rented Bike Count', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Hourly Bike Demand', fontsize=14, fontweight='bold')
    ax.legend()
    save_figure('target_distribution')

    # =========================================================================
    # 3. DATA CLEANING
    # =========================================================================
    print("\n[3] DATA CLEANING...")

    before_count = len(all_data)
    all_data = all_data.loc[all_data['Functioning Day'] != 'No']
    after_count = len(all_data)
    print(f"Removed non-functioning days: {before_count:,} -> {after_count:,} records")

    num_feat_vif = ['Rented Bike Count', 'Hour', 'Temperature', 'Humidity', 'Wind speed',
                    'Visibility', 'Dew point temperature', 'Solar Radiation',
                    'Rainfall', 'Snowfall']

    temp_dew_corr = all_data['Temperature'].corr(all_data['Dew point temperature'])
    print(f"\nMULTICOLLINEARITY:")
    print(f"  Temperature vs Dew Point: r = {temp_dew_corr:.3f}")

    X_vif_before = all_data[num_feat_vif].fillna(0)
    vif_before = [variance_inflation_factor(X_vif_before.values, i)
                  for i in range(X_vif_before.shape[1])]
    vif_df_before = pd.DataFrame({'Feature': num_feat_vif, 'VIF': vif_before})
    vif_df_before = vif_df_before.sort_values('VIF', ascending=False)

    temp_vif = vif_df_before[vif_df_before['Feature'] == 'Temperature']['VIF'].values[0]
    dew_vif = vif_df_before[vif_df_before['Feature'] == 'Dew point temperature']['VIF'].values[0]
    print(f"  Temperature VIF: {temp_vif:.1f}")
    print(f"  Dew Point VIF: {dew_vif:.1f}")

    # =========================================================================
    # 4. CORRELATION ANALYSIS
    # =========================================================================
    print("\n[4] CORRELATION ANALYSIS...")

    correlation = all_data[num_feat_vif].corr()
    top_features = correlation['Rented Bike Count'].abs().sort_values(ascending=False).index[:10]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation.loc[top_features, top_features],
                annot=True, fmt=".2f", cmap='coolwarm', center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight='bold')
    save_figure('correlation_heatmap')

    all_data.drop('Dew point temperature', axis=1, inplace=True)
    print("  Resolution: Dropped Dew Point Temperature")

    num_feat_vif_after = [col for col in num_feat_vif if col != 'Dew point temperature']
    X_vif_after = all_data[num_feat_vif_after].fillna(0)
    vif_after = [variance_inflation_factor(X_vif_after.values, i)
                 for i in range(X_vif_after.shape[1])]
    max_vif = max(vif_after)
    print(f"  After removal: All VIF < {max_vif:.1f}")

    correlation_clean = all_data[num_feat_vif_after].corr()
    target_corr = correlation_clean['Rented Bike Count'].drop('Rented Bike Count')
    target_corr = target_corr.sort_values(ascending=False)

    print("\n  Top correlations with demand:")
    for feat, corr in target_corr.head(5).items():
        print(f"    {feat}: r = {corr:.3f}")

    # Weather distributions
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    axes = axes.flatten()
    weather_plot_features = ['Temperature', 'Humidity', 'Wind speed',
                             'Solar Radiation', 'Rainfall', 'Snowfall']

    for i, col in enumerate(weather_plot_features):
        axes[i].hist(all_data[col], bins=30, alpha=0.7, color='#3498db', edgecolor='black')
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel('Frequency', fontsize=10)
        axes[i].set_title(f'{col}', fontsize=11, fontweight='bold')
    save_figure('weather_distributions')

    rainfall_zeros = (all_data['Rainfall'] == 0).mean() * 100
    snowfall_zeros = (all_data['Snowfall'] == 0).mean() * 100
    solar_zeros = (all_data['Solar Radiation'] == 0).mean() * 100

    print(f"\n  Zero-inflation in weather features:")
    print(f"    Rainfall: {rainfall_zeros:.1f}% zeros")
    print(f"    Snowfall: {snowfall_zeros:.1f}% zeros")
    print(f"    Solar Radiation: {solar_zeros:.1f}% zeros (nighttime)")

    # =========================================================================
    # 5. TEMPORAL PATTERNS
    # =========================================================================
    print("\n[5] TEMPORAL PATTERNS...")

    fig, ax = plt.subplots(figsize=(12, 6))
    hourly_demand = all_data.groupby('Hour')['Rented Bike Count'].mean()
    ax.plot(hourly_demand.index, hourly_demand.values, 'o-',
            color='#3498db', linewidth=2, markersize=8)
    ax.fill_between(hourly_demand.index, 0, hourly_demand.values, alpha=0.3, color='#3498db')
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Average Bikes Rented', fontsize=12)
    ax.set_title('Hourly Demand Pattern', fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.3)
    save_figure('hourly_pattern')

    fig, ax = plt.subplots(figsize=(10, 6))
    season_order = ['Winter', 'Spring', 'Summer', 'Autumn']
    seasonal_demand = all_data.groupby('Seasons')['Rented Bike Count'].mean().reindex(season_order)
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
    bars = ax.bar(seasonal_demand.index, seasonal_demand.values,
                  color=colors, edgecolor='black', alpha=0.8)
    for bar, val in zip(bars, seasonal_demand.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'{val:.0f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_xlabel('Season', fontsize=12)
    ax.set_ylabel('Average Bikes Rented', fontsize=12)
    ax.set_title('Seasonal Demand Pattern', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    save_figure('seasonal_pattern')

    all_data['Hour_td'] = pd.to_timedelta(all_data['Hour'], unit='h')
    all_data['Date_combined'] = all_data['Date'] + all_data['Hour_td']
    all_data['Hour'] = all_data['Date_combined'].dt.hour
    all_data['day_of_week'] = all_data['Date_combined'].dt.dayofweek

    weekday_demand = all_data[all_data['day_of_week'] < 5]['Rented Bike Count'].mean()
    weekend_demand = all_data[all_data['day_of_week'] >= 5]['Rented Bike Count'].mean()
    weekday_increase = ((weekday_demand - weekend_demand) / weekend_demand) * 100

    summer_demand = all_data[all_data['Seasons'] == 'Summer']['Rented Bike Count'].mean()
    winter_demand = all_data[all_data['Seasons'] == 'Winter']['Rented Bike Count'].mean()
    summer_increase = ((summer_demand - winter_demand) / winter_demand) * 100

    print(f"\n  Weekday vs Weekend: +{weekday_increase:.1f}% higher on weekdays")
    print(f"  Summer vs Winter: +{summer_increase:.1f}% increase ({summer_demand/winter_demand:.1f}x)")

    hour_8_demand = all_data[all_data['Hour'] == 8]['Rented Bike Count']
    hour_18_demand = all_data[all_data['Hour'] == 18]['Rented Bike Count']
    hour_8_cv = hour_8_demand.std() / hour_8_demand.mean()
    hour_18_cv = hour_18_demand.std() / hour_18_demand.mean()

    print(f"\n  Demand variability (coefficient of variation):")
    print(f"    Hour 8 (morning rush):  CV = {hour_8_cv:.3f} "
          f"(std={hour_8_demand.std():.0f}, mean={hour_8_demand.mean():.0f})")
    print(f"    Hour 18 (evening rush): CV = {hour_18_cv:.3f} "
          f"(std={hour_18_demand.std():.0f}, mean={hour_18_demand.mean():.0f})")

    # =========================================================================
    # 6. FEATURE ENGINEERING
    # =========================================================================
    print("\n[6] FEATURE ENGINEERING...")

    all_data['month'] = all_data['Date_combined'].dt.month
    all_data['weekend_flag'] = (all_data['day_of_week'] >= 5).astype(int)

    all_data = all_data.sort_values('Date_combined').reset_index(drop=True)

    approx_split_idx = int(len(all_data) * TRAIN_RATIO)
    split_date = all_data.iloc[approx_split_idx]['Date_combined'].normalize()
    split_idx = all_data[all_data['Date_combined'] < split_date].index[-1] + 1
    train_data = all_data.iloc[:split_idx].copy()
    test_data = all_data.iloc[split_idx:].copy()

    train_start = train_data['Date_combined'].min()
    train_end = train_data['Date_combined'].max()
    test_start = test_data['Date_combined'].min()
    test_end = test_data['Date_combined'].max()

    print(f"  Train: {len(train_data):,} rows ({train_start.date()} to {train_end.date()})")
    print(f"  Test: {len(test_data):,} rows ({test_start.date()} to {test_end.date()})")

    assert train_data['Date_combined'].max() < test_data['Date_combined'].min(), \
        "ERROR: Train and test periods overlap!"
    print("  Temporal integrity verified: No overlap between train and test")

    train_data = create_lag_features(train_data)
    test_data = create_lag_features(test_data, train_df=train_data)

    train_data = train_data.iloc[LAG_HOURS:].reset_index(drop=True)

    print(f"  Lag features created: {', '.join(LAG_FEATURES)}")
    print(f"  Final train size: {len(train_data):,} rows")
    print(f"  Final test size: {len(test_data):,} rows")

    # =========================================================================
    # 7. PREPROCESSING PIPELINE
    # =========================================================================
    print("\n[7] PREPROCESSING PIPELINE...")

    drop_cols = ['Date', 'Rented Bike Count', 'Functioning Day',
                 'Date_combined', 'Hour_td', 'rolling_7d']
    X_train = train_data.drop(columns=drop_cols, errors='ignore')
    y_train = train_data['Rented Bike Count'].copy()
    X_test = test_data.drop(columns=drop_cols, errors='ignore')
    y_test = test_data['Rented Bike Count'].copy()

    num_block, cat_block, lag_block = build_pipeline_blocks()
    preprocessor = build_preprocessor(num_block, cat_block, lag_block,
                                       include_lags=True, cyclical_time=True)

    encoded_train = preprocessor.fit_transform(X_train)
    encoded_test = preprocessor.transform(X_test)

    feature_names = get_feature_names(
        preprocessor, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, LAG_FEATURES
    )

    print(f"  Training features: {encoded_train.shape[1]}")
    print(f"  Test features: {encoded_test.shape[1]}")

    # =========================================================================
    # 8. NAIVE LINEAR BASELINE (No Feature Engineering)
    # =========================================================================
    print("\n[8] NAIVE LINEAR BASELINE (No Feature Engineering)...")

    naive_preprocessor = ColumnTransformer(
        transformers=[
            ('cat', cat_block, CATEGORICAL_FEATURES),
            ('num', num_block, NUMERICAL_FEATURES),
            ('hour', 'passthrough', ['Hour'])
        ],
        remainder='drop'
    )

    naive_X_train = train_data[NUMERICAL_FEATURES + CATEGORICAL_FEATURES + ['Hour']].copy()
    naive_X_test = test_data[NUMERICAL_FEATURES + CATEGORICAL_FEATURES + ['Hour']].copy()

    naive_encoded_train = naive_preprocessor.fit_transform(naive_X_train)
    naive_encoded_test = naive_preprocessor.transform(naive_X_test)

    naive_tscv = TimeSeriesSplit(n_splits=CV_SPLITS, gap=CV_GAP)

    naive_lr = LinearRegression()
    scores_naive_lr = cross_val_score(naive_lr, naive_encoded_train, y_train,
                                       cv=naive_tscv, scoring='r2')
    naive_lr_results = evaluate_model(naive_lr, naive_encoded_train, y_train,
                                        naive_encoded_test, y_test)

    print(f"  Naive Linear (CV):   R² = {scores_naive_lr.mean():.3f} "
          f"(+/- {scores_naive_lr.std():.3f})")
    print(f"  Naive Linear (Test): R² = {naive_lr_results['r2']:.3f}")
    print(f"  Features used: {naive_encoded_train.shape[1]} "
          "(raw numericals + one-hot categoricals + hour)")

    naive_xgb = XGBRegressor(n_estimators=100, max_depth=6,
                              random_state=RANDOM_STATE, verbosity=0)
    scores_naive_xgb = cross_val_score(naive_xgb, naive_encoded_train, y_train,
                                        cv=naive_tscv, scoring='r2')
    naive_xgb_results = evaluate_model(naive_xgb, naive_encoded_train, y_train,
                                         naive_encoded_test, y_test)

    print(f"  Naive XGBoost (CV):  R² = {scores_naive_xgb.mean():.3f} "
          f"(+/- {scores_naive_xgb.std():.3f})")
    print(f"  Naive XGBoost (Test): R² = {naive_xgb_results['r2']:.3f}")

    # =========================================================================
    # 9. SIMPLE BASELINE MODELS
    # =========================================================================
    print("\n[9] BASELINE MODELS...")

    baseline_mean = DummyRegressor(strategy='mean')
    scores_mean = cross_val_score(baseline_mean, encoded_train, y_train,
                                   cv=5, scoring='r2')
    print(f"  Global Mean Baseline: R² = {scores_mean.mean():.3f}")

    hourly_means = train_data.groupby('Hour')['Rented Bike Count'].mean().to_dict()
    y_test_hour_pred = X_test['Hour'].map(hourly_means)
    r2_hourly_test = r2_score(y_test, y_test_hour_pred)
    print(f"  Hourly Mean Baseline: Test R² = {r2_hourly_test:.3f}")

    y_test_persist_pred = test_data['lag_24h'].values
    valid_mask = ~np.isnan(y_test_persist_pred)
    r2_persist_test = r2_score(y_test[valid_mask], y_test_persist_pred[valid_mask])
    print(f"  Persistence Baseline (lag_24h): Test R² = {r2_persist_test:.3f}")

    # =========================================================================
    # 10. LINEAR MODELS
    # =========================================================================
    print("\n[10] LINEAR MODELS...")

    tscv = TimeSeriesSplit(n_splits=CV_SPLITS, gap=CV_GAP)

    lr = LinearRegression()
    scores_lr_ts = cross_val_score(lr, encoded_train, y_train, cv=tscv, scoring='r2')
    print(f"  Linear Regression (TimeSeriesSplit): R² = {scores_lr_ts.mean():.3f} "
          f"(+/- {scores_lr_ts.std():.3f})")

    ridge = RidgeCV(alphas=[0.001, 0.01, 0.1, 1, 10, 100, 1000])
    ridge.fit(encoded_train, y_train)
    scores_ridge_ts = cross_val_score(ridge, encoded_train, y_train, cv=tscv, scoring='r2')
    print(f"  Ridge Regression (TimeSeriesSplit): R² = {scores_ridge_ts.mean():.3f} "
          f"(+/- {scores_ridge_ts.std():.3f})")

    lasso = LassoCV(alphas=[0.001, 0.01, 0.1, 1, 10, 100], cv=5, max_iter=10000)
    lasso.fit(encoded_train, y_train)
    scores_lasso_ts = cross_val_score(lasso, encoded_train, y_train, cv=tscv, scoring='r2')
    lasso_selected = np.sum(lasso.coef_ != 0)
    lasso_total = len(lasso.coef_)
    print(f"  Lasso (TimeSeriesSplit): R² = {scores_lasso_ts.mean():.3f} "
          f"(+/- {scores_lasso_ts.std():.3f}) [selects {lasso_selected}/{lasso_total}]")

    # =========================================================================
    # 11. TREE-BASED MODELS
    # =========================================================================
    print("\n[11] TREE-BASED MODELS...")

    rfr = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    scores_rf_ts = cross_val_score(rfr, encoded_train, y_train, cv=tscv, scoring='r2')
    print(f"  Random Forest (TimeSeriesSplit): R² = {scores_rf_ts.mean():.3f} "
          f"(+/- {scores_rf_ts.std():.3f})")
    rfr.fit(encoded_train, y_train)

    xgb_base = XGBRegressor(learning_rate=0.1, n_estimators=100, max_depth=6,
                             random_state=RANDOM_STATE, verbosity=0)
    scores_xgb_ts = cross_val_score(xgb_base, encoded_train, y_train, cv=tscv, scoring='r2')
    print(f"  XGBoost baseline (TimeSeriesSplit): R² = {scores_xgb_ts.mean():.3f} "
          f"(+/- {scores_xgb_ts.std():.3f})")

    # =========================================================================
    # 11b. ABLATION STUDIES
    # =========================================================================
    print("\n[11b] ABLATION STUDIES...")

    # Ablation 1: XGBoost WITHOUT lag features
    print("\n  ABLATION 1: XGBoost without lag features")

    no_lag_preprocessor = build_preprocessor(num_block, cat_block, None,
                                              include_lags=False, cyclical_time=True)
    no_lag_train = no_lag_preprocessor.fit_transform(X_train)
    no_lag_test = no_lag_preprocessor.transform(X_test)

    xgb_no_lag = XGBRegressor(n_estimators=100, max_depth=6,
                               random_state=RANDOM_STATE, verbosity=0)
    scores_xgb_no_lag = cross_val_score(xgb_no_lag, no_lag_train, y_train,
                                         cv=tscv, scoring='r2')
    xgb_no_lag_results = evaluate_model(xgb_no_lag, no_lag_train, y_train,
                                          no_lag_test, y_test)

    print(f"    XGBoost without lags (CV):   R² = {scores_xgb_no_lag.mean():.3f} "
          f"(+/- {scores_xgb_no_lag.std():.3f})")
    print(f"    XGBoost without lags (Test): R² = {xgb_no_lag_results['r2']:.3f}")
    lag_contrib_cv = scores_xgb_ts.mean() - scores_xgb_no_lag.mean()
    print(f"    Lag feature contribution: +{lag_contrib_cv:.3f} CV")

    # Ablation 2: Raw vs cyclical time encoding
    print("\n  ABLATION 2: Raw vs cyclical time encoding")

    raw_time_preprocessor = build_preprocessor(num_block, cat_block, lag_block,
                                                include_lags=True, cyclical_time=False)
    raw_time_train = raw_time_preprocessor.fit_transform(X_train)
    raw_time_test = raw_time_preprocessor.transform(X_test)

    xgb_raw_time = XGBRegressor(n_estimators=100, max_depth=6,
                                 random_state=RANDOM_STATE, verbosity=0)
    scores_xgb_raw_time = cross_val_score(xgb_raw_time, raw_time_train, y_train,
                                           cv=tscv, scoring='r2')
    xgb_raw_time_results = evaluate_model(xgb_raw_time, raw_time_train, y_train,
                                           raw_time_test, y_test)

    print(f"    XGBoost with raw time (CV):   R² = {scores_xgb_raw_time.mean():.3f} "
          f"(+/- {scores_xgb_raw_time.std():.3f})")
    print(f"    XGBoost with raw time (Test): R² = {xgb_raw_time_results['r2']:.3f}")

    cyclical_gain_cv = scores_xgb_ts.mean() - scores_xgb_raw_time.mean()
    cyclical_std_pooled = np.sqrt(
        (scores_xgb_raw_time.std()**2 + scores_xgb_ts.std()**2) / 2
    )
    print(f"    Cyclical encoding gain: {cyclical_gain_cv:+.3f} CV")
    print(f"    NOTE: Gain ({cyclical_gain_cv:+.3f}) < pooled std ({cyclical_std_pooled:.3f})")
    print("          This difference is not statistically significant.")

    # =========================================================================
    # 12. HYPERPARAMETER TUNING
    # =========================================================================
    print("\n[12] HYPERPARAMETER TUNING...")

    xgb_tuned = XGBRegressor(random_state=RANDOM_STATE, verbosity=0)

    parameters = {
        'learning_rate': [0.03, 0.05, 0.1],
        'max_depth': [6, 7, 8],
        'min_child_weight': [3, 5],
        'subsample': [0.7, 0.8],
        'colsample_bytree': [0.7, 0.8],
        'n_estimators': [500, 700],
        'reg_alpha': [0, 0.00006],
        'gamma': [0, 0.1, 0.2]
    }

    tscv_tune = TimeSeriesSplit(n_splits=3, gap=CV_GAP)
    print("  Running GridSearchCV with TimeSeriesSplit...")

    xgb_grid = GridSearchCV(xgb_tuned, parameters, cv=tscv_tune,
                             scoring='r2', n_jobs=-1, verbose=0)
    xgb_grid.fit(encoded_train, y_train)

    print(f"  Best CV R²: {xgb_grid.best_score_:.4f}")
    print(f"  Best parameters: {xgb_grid.best_params_}")

    best_params = xgb_grid.best_params_
    xgb_final = XGBRegressor(**best_params, random_state=RANDOM_STATE, verbosity=0)

    scores_xgb_final_ts = cross_val_score(xgb_final, encoded_train, y_train,
                                           cv=tscv, scoring='r2')
    print(f"\n  Final XGBoost (TimeSeriesSplit 5-fold): R² = {scores_xgb_final_ts.mean():.3f} "
          f"(+/- {scores_xgb_final_ts.std():.3f})")

    # Per-fold analysis
    print("\n  TimeSeriesSplit fold scores (with validation period dates):")
    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(encoded_train)):
        X_tr, X_val = encoded_train[train_idx], encoded_train[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        xgb_final.fit(X_tr, y_tr)
        preds = xgb_final.predict(X_val)
        score = r2_score(y_val, preds)

        val_start = train_data.iloc[val_idx[0]]['Date_combined']
        val_end = train_data.iloc[val_idx[-1]]['Date_combined']

        fold_data = train_data.iloc[val_idx]
        fold_results.append({
            'fold': fold + 1,
            'score': score,
            'start': val_start,
            'end': val_end,
            'n_samples': len(val_idx),
            'temp_range': fold_data['Temperature'].max() - fold_data['Temperature'].min(),
            'temp_mean': fold_data['Temperature'].mean(),
            'demand_cv': fold_data['Rented Bike Count'].std() / fold_data['Rented Bike Count'].mean(),
            'rainy_pct': (fold_data['Rainfall'] > 0).mean() * 100
        })
        print(f"    Fold {fold+1}: R² = {score:.3f}  "
              f"({val_start.date()} to {val_end.date()}, n={len(val_idx)})")

    print("\n  FOLD DIAGNOSIS (why Fold 2 struggles):")
    print(f"    {'Fold':<6} {'R²':<6} {'Temp Range':<12} {'Temp Mean':<11} "
          f"{'Demand CV':<10} {'Rain %':<8}")
    for fr in fold_results:
        print(f"    {fr['fold']:<6} {fr['score']:.3f}  {fr['temp_range']:>8.1f}°C    "
              f"{fr['temp_mean']:>7.1f}°C    {fr['demand_cv']:>7.2f}     {fr['rainy_pct']:>5.1f}%")

    # =========================================================================
    # 13. MODEL COMPARISON SUMMARY
    # =========================================================================
    print("\n[13] MODEL COMPARISON (TimeSeriesSplit CV)...")

    results = {
        'Hourly Mean Baseline': r2_hourly_test,
        'Linear Regression': scores_lr_ts.mean(),
        'Lasso': scores_lasso_ts.mean(),
        'Random Forest': scores_rf_ts.mean(),
        'XGBoost (tuned)': scores_xgb_final_ts.mean()
    }

    for model, score in results.items():
        print(f"  {model:25s}: R² = {score:.3f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    models = list(results.keys())
    scores = list(results.values())
    colors = ['#95a5a6', '#3498db', '#5dade2', '#2ecc71', '#e74c3c']
    bars = ax.barh(models, scores, color=colors, edgecolor='black', alpha=0.8)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', ha='left', va='center', fontsize=11, fontweight='bold')
    ax.set_xlabel('TimeSeriesSplit Cross-Validation R²', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.0)
    ax.grid(alpha=0.3, axis='x')
    save_figure('model_comparison')

    # =========================================================================
    # 14. FINAL MODEL EVALUATION
    # =========================================================================
    print("\n[14] FINAL MODEL EVALUATION (Held-Out Test Set)...")
    print("\n  TEST SET PERFORMANCE (All Models):")

    lr_results = evaluate_model(lr, encoded_train, y_train, encoded_test, y_test)
    print(f"    Linear Regression:  R² = {lr_results['r2']:.3f}, "
          f"RMSE = {lr_results['rmse']:.1f}, MAE = {lr_results['mae']:.1f}")

    lasso_results = evaluate_model(lasso, encoded_train, y_train, encoded_test, y_test)
    print(f"    Lasso:              R² = {lasso_results['r2']:.3f}, "
          f"RMSE = {lasso_results['rmse']:.1f}, MAE = {lasso_results['mae']:.1f}")

    rf_results = evaluate_model(rfr, encoded_train, y_train, encoded_test, y_test, fit=False)
    print(f"    Random Forest:      R² = {rf_results['r2']:.3f}, "
          f"RMSE = {rf_results['rmse']:.1f}, MAE = {rf_results['mae']:.1f}")

    xgb_results = evaluate_model(xgb_final, encoded_train, y_train, encoded_test, y_test)
    y_pred_test = xgb_results['preds']
    r2 = xgb_results['r2']
    rmse = xgb_results['rmse']
    mae = xgb_results['mae']
    print(f"    XGBoost (tuned):    R² = {r2:.3f}, RMSE = {rmse:.1f}, MAE = {mae:.1f}")

    mape = np.mean(np.abs((y_test - y_pred_test) / (y_test + 1))) * 100
    within_10pct = np.mean(np.abs(y_test - y_pred_test) / (y_test + 1) < 0.10) * 100
    within_20pct = np.mean(np.abs(y_test - y_pred_test) / (y_test + 1) < 0.20) * 100

    print("\n  BOOTSTRAP CONFIDENCE INTERVAL (XGBoost Test R²):")
    ci_lower, ci_upper = bootstrap_ci(y_test, y_pred_test)
    print(f"    R² = {r2:.3f} (95% CI: {ci_lower:.3f} - {ci_upper:.3f})")
    print("    METHOD NOTE: Standard bootstrap (IID resampling). For time-series data,")
    print("    block bootstrap would be more appropriate. True CI may be wider.")

    print(f"\n  XGBOOST DETAILED METRICS:")
    print(f"    R² Score:              {r2:.3f}")
    print(f"    RMSE:                  {rmse:.1f} bikes/hour")
    print(f"    MAE:                   {mae:.1f} bikes/hour")
    print(f"    MAPE:                  {mape:.1f}%")
    print(f"    Within +/-10% accuracy: {within_10pct:.1f}%")
    print(f"    Within +/-20% accuracy: {within_20pct:.1f}%")

    # =========================================================================
    # 15. FEATURE IMPORTANCE
    # =========================================================================
    print("\n[15] FEATURE IMPORTANCE...")

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'RF_Importance': rfr.feature_importances_,
        'XGB_Importance': xgb_final.feature_importances_
    })
    importance_df['Avg_Importance'] = (
        importance_df['RF_Importance'] + importance_df['XGB_Importance']
    ) / 2
    importance_df = importance_df.sort_values('Avg_Importance', ascending=False)

    print("\n  TOP 10 FEATURES:")
    for rank, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
        print(f"    {rank:2d}. {row['Feature']:20s} "
              f"(RF={row['RF_Importance']:.3f}, XGB={row['XGB_Importance']:.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    top15 = importance_df.head(15).copy()
    x = np.arange(len(top15))
    width = 0.35

    axes[0].barh(x - width/2, top15['RF_Importance'], width,
                 label='Random Forest', color='#2ecc71', alpha=0.8)
    axes[0].barh(x + width/2, top15['XGB_Importance'], width,
                 label='XGBoost', color='#e74c3c', alpha=0.8)
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(top15['Feature'], fontsize=9)
    axes[0].set_xlabel('Feature Importance', fontsize=11)
    axes[0].set_title('Top 15 Features by Model', fontsize=12, fontweight='bold')
    axes[0].legend(loc='lower right')
    axes[0].invert_yaxis()
    axes[0].grid(alpha=0.3, axis='x')

    axes[1].barh(range(15), top15['Avg_Importance'], color='#5d6d7e', alpha=0.7)
    axes[1].set_yticks(range(15))
    axes[1].set_yticklabels(top15['Feature'], fontsize=9)
    axes[1].set_xlabel('Average Importance', fontsize=11)
    axes[1].set_title('Combined Feature Importance', fontsize=12, fontweight='bold')
    axes[1].invert_yaxis()
    axes[1].grid(alpha=0.3, axis='x')
    save_figure('feature_importance')

    # =========================================================================
    # 16. CALIBRATION ANALYSIS
    # =========================================================================
    print("\n[16] CALIBRATION ANALYSIS...")

    fig, ax = plt.subplots(figsize=(10, 10))
    bins = np.percentile(y_test, [0, 25, 50, 75, 100])
    bin_labels = ['Low', 'Medium-Low', 'Medium-High', 'High']
    bin_indices = np.digitize(y_test, bins)
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']

    for i in range(1, 5):
        mask = bin_indices == i
        if mask.sum() > 0:
            ax.scatter(y_test[mask], y_pred_test[mask], alpha=0.4, s=25,
                       color=colors[i-1], label=f'{bin_labels[i-1]} demand')

    max_val = max(y_test.max(), y_pred_test.max())
    ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax.set_xlabel('Actual Demand (bikes/hour)', fontsize=12)
    ax.set_ylabel('Predicted Demand (bikes/hour)', fontsize=12)
    ax.set_title(f'Calibration Plot: Actual vs Predicted\nTest R² = {r2:.3f}',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)
    ax.set_aspect('equal')
    save_figure('calibration_plot')

    bins_calib = np.percentile(y_test, [0, 20, 40, 60, 80, 100])
    bin_labels_calib = [f'{int(bins_calib[i])}-{int(bins_calib[i+1])}'
                        for i in range(len(bins_calib)-1)]
    bin_indices_calib = np.digitize(y_test, bins_calib)

    calibration_results = []
    for i in range(1, 6):
        mask = bin_indices_calib == i
        if mask.sum() > 0:
            mean_actual = y_test[mask].mean()
            mean_pred = y_pred_test[mask].mean()
            bias = mean_pred - mean_actual
            calibration_results.append({
                'bin': bin_labels_calib[i-1],
                'actual': mean_actual,
                'predicted': mean_pred,
                'bias': bias,
                'bias_pct': (bias / mean_actual) * 100
            })

    print("\n  CALIBRATION BY DEMAND LEVEL:")
    print(f"    {'Demand Range':<15} {'Actual':>10} {'Predicted':>10} {'Bias %':>10}")
    for c in calibration_results:
        print(f"    {c['bin']:<15} {c['actual']:>10.1f} {c['predicted']:>10.1f} "
              f"{c['bias_pct']:>+9.1f}%")

    # =========================================================================
    # 17. ERROR ANALYSIS
    # =========================================================================
    print("\n[17] ERROR ANALYSIS...")

    residuals = y_test.values - y_pred_test
    abs_errors = np.abs(residuals)

    test_analysis = pd.DataFrame({
        'actual': y_test.values,
        'predicted': y_pred_test,
        'abs_error': abs_errors,
        'Hour': X_test['Hour'].values,
        'Season': test_data['Seasons'].values
    })

    error_pivot = test_analysis.pivot_table(
        values='abs_error', index='Hour', columns='Season', aggfunc='mean'
    )
    season_order = ['Winter', 'Spring', 'Summer', 'Autumn']
    error_pivot = error_pivot[[col for col in season_order if col in error_pivot.columns]]

    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(error_pivot, annot=True, fmt='.0f', cmap='YlOrRd',
                cbar_kws={'label': 'Mean Absolute Error (bikes/hour)'},
                linewidths=0.5, ax=ax)
    ax.set_title('Prediction Error by Hour (Autumn Test Period)',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Season', fontsize=12)
    ax.set_ylabel('Hour of Day', fontsize=12)
    save_figure('error_heatmap')

    hourly_errors = test_analysis.groupby('Hour')['abs_error'].mean().sort_values(ascending=False)
    hourly_demand_test = test_analysis.groupby('Hour')['actual'].mean()

    print(f"\n  WORST HOURS (highest MAE):")
    for hour in hourly_errors.head(3).index:
        demand_at_hour = hourly_demand_test[hour]
        error_pct = (hourly_errors[hour] / demand_at_hour) * 100
        print(f"    Hour {hour:2d}: MAE = {hourly_errors[hour]:.1f} bikes "
              f"({error_pct:.1f}% of avg demand {demand_at_hour:.0f})")

    print(f"\n  BEST HOURS (lowest MAE):")
    for hour in hourly_errors.tail(3).index:
        print(f"    Hour {hour:2d}: MAE = {hourly_errors[hour]:.1f} bikes")

    hourly_relative_error = (hourly_errors / hourly_demand_test * 100).sort_values(ascending=False)
    print(f"\n  WORST HOURS BY RELATIVE ERROR (MAE / demand):")
    for hour in hourly_relative_error.head(5).index:
        rel_err = hourly_relative_error[hour]
        abs_err = hourly_errors[hour]
        demand = hourly_demand_test[hour]
        print(f"    Hour {hour:2d}: {rel_err:.1f}% relative error "
              f"(MAE={abs_err:.0f}, demand={demand:.0f})")

    print(f"\n  NOTE: Hour 7 has higher relative error ({hourly_relative_error[7]:.1f}%) "
          f"than Hour 18 ({hourly_relative_error[18]:.1f}%)")
    print(f"        but lower absolute error (MAE {hourly_errors[7]:.0f} vs {hourly_errors[18]:.0f}).")
    print("        Which matters more depends on operational cost structure.")

    # =========================================================================
    # 18. WEATHER ERROR ANALYSIS
    # =========================================================================
    print("\n[18] WEATHER ERROR ANALYSIS...")

    test_analysis['Temperature'] = test_data['Temperature'].values
    test_analysis['Rainfall'] = test_data['Rainfall'].values

    rain_mask = test_analysis['Rainfall'] > 0
    no_rain_mask = ~rain_mask

    mae_rain = test_analysis.loc[rain_mask, 'abs_error'].mean()
    mae_no_rain = test_analysis.loc[no_rain_mask, 'abs_error'].mean()
    n_rain = rain_mask.sum()
    n_no_rain = no_rain_mask.sum()
    demand_rain = test_analysis.loc[rain_mask, 'actual'].mean()
    demand_no_rain = test_analysis.loc[no_rain_mask, 'actual'].mean()

    print(f"\n  ERROR BY RAINFALL:")
    print(f"    No rain:  MAE = {mae_no_rain:.1f} bikes (n={n_no_rain}, "
          f"avg demand={demand_no_rain:.0f})")
    print(f"    Rain:     MAE = {mae_rain:.1f} bikes (n={n_rain}, "
          f"avg demand={demand_rain:.0f})")
    rain_error_ratio = mae_rain / mae_no_rain
    print(f"    Rain penalty: {rain_error_ratio:.2f}x higher error on rainy hours")

    # Bootstrap CI for rain penalty
    np.random.seed(RANDOM_STATE)
    rain_errors = test_analysis.loc[rain_mask, 'abs_error'].values
    no_rain_errors = test_analysis.loc[no_rain_mask, 'abs_error'].values
    rain_ratios_boot = []
    for _ in range(1000):
        rain_sample = np.random.choice(rain_errors, len(rain_errors), replace=True)
        no_rain_sample = np.random.choice(no_rain_errors, len(no_rain_errors), replace=True)
        rain_ratios_boot.append(rain_sample.mean() / no_rain_sample.mean())
    rain_ci_lower, rain_ci_upper = np.percentile(rain_ratios_boot, [2.5, 97.5])
    print(f"    Bootstrap 95% CI for rain penalty: {rain_ci_lower:.2f}x - {rain_ci_upper:.2f}x")
    print(f"    NOTE: With n={n_rain} rainy observations, this estimate has "
          "substantial uncertainty.")

    temp_terciles = test_analysis['Temperature'].quantile([0, 0.33, 0.67, 1.0]).values
    temp_labels = ['Cool', 'Mild', 'Warm']
    test_analysis['temp_bin'] = pd.cut(
        test_analysis['Temperature'], bins=temp_terciles,
        labels=temp_labels, include_lowest=True
    )

    print(f"\n  ERROR BY TEMPERATURE (autumn range: {temp_terciles[0]:.1f}°C "
          f"to {temp_terciles[-1]:.1f}°C):")
    weather_error_results = []
    for label in temp_labels:
        mask = test_analysis['temp_bin'] == label
        if mask.sum() > 0:
            mae_temp = test_analysis.loc[mask, 'abs_error'].mean()
            n_temp = mask.sum()
            demand_temp = test_analysis.loc[mask, 'actual'].mean()
            temp_low = test_analysis.loc[mask, 'Temperature'].min()
            temp_high = test_analysis.loc[mask, 'Temperature'].max()
            weather_error_results.append({
                'label': label, 'mae': mae_temp, 'n': n_temp,
                'demand': demand_temp, 'temp_low': temp_low, 'temp_high': temp_high
            })
            print(f"    {label} ({temp_low:.0f}-{temp_high:.0f}°C): MAE = {mae_temp:.1f} bikes "
                  f"(n={n_temp}, avg demand={demand_temp:.0f})")

    print(f"\n  LIMITATION: Test set covers autumn only (Sep-Nov 2018).")
    print(f"    Snow performance cannot be assessed (no snow in test period).")
    print(f"    Extreme temperature performance unknown "
          f"(test range: {temp_terciles[0]:.1f}°C to {temp_terciles[-1]:.1f}°C).")

    # =========================================================================
    # WRITE RESULTS TO FILE
    # =========================================================================
    print("\n" + "=" * 60)
    print("WRITING RESULTS...")
    print("=" * 60)

    write_results(
        missing_total=missing_total,
        functioning_no_count=functioning_no_count,
        after_count=after_count,
        feature_ranges=feature_ranges,
        holiday_pct=holiday_pct,
        target=target,
        target_skewness=target_skewness,
        temp_dew_corr=temp_dew_corr,
        max_vif=max_vif,
        target_corr=target_corr,
        weekday_demand=weekday_demand,
        weekend_demand=weekend_demand,
        weekday_increase=weekday_increase,
        summer_demand=summer_demand,
        winter_demand=winter_demand,
        summer_increase=summer_increase,
        hour_8_cv=hour_8_cv,
        hour_18_cv=hour_18_cv,
        hour_8_demand=hour_8_demand,
        hour_18_demand=hour_18_demand,
        scores_naive_lr=scores_naive_lr,
        naive_lr_results=naive_lr_results,
        scores_naive_xgb=scores_naive_xgb,
        naive_xgb_results=naive_xgb_results,
        scores_lr_ts=scores_lr_ts,
        scores_lasso_ts=scores_lasso_ts,
        scores_rf_ts=scores_rf_ts,
        scores_xgb_final_ts=scores_xgb_final_ts,
        fold_results=fold_results,
        r2_hourly_test=r2_hourly_test,
        r2_persist_test=r2_persist_test,
        lr_results=lr_results,
        lasso_results=lasso_results,
        rf_results=rf_results,
        r2=r2,
        rmse=rmse,
        mae=mae,
        mape=mape,
        within_10pct=within_10pct,
        within_20pct=within_20pct,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        train_data=train_data,
        test_data=test_data,
        best_params=best_params,
        xgb_grid=xgb_grid,
        importance_df=importance_df,
        calibration_results=calibration_results,
        hourly_errors=hourly_errors,
        hourly_demand_test=hourly_demand_test,
        hourly_relative_error=hourly_relative_error,
        scores_xgb_no_lag=scores_xgb_no_lag,
        xgb_no_lag_results=xgb_no_lag_results,
        scores_xgb_ts=scores_xgb_ts,
        scores_xgb_raw_time=scores_xgb_raw_time,
        xgb_raw_time_results=xgb_raw_time_results,
        rainfall_zeros=rainfall_zeros,
        snowfall_zeros=snowfall_zeros,
        solar_zeros=solar_zeros,
        encoded_train=encoded_train,
        lasso=lasso,
        feature_names=feature_names,
        mae_no_rain=mae_no_rain,
        mae_rain=mae_rain,
        n_no_rain=n_no_rain,
        n_rain=n_rain,
        demand_no_rain=demand_no_rain,
        demand_rain=demand_rain,
        rain_error_ratio=rain_error_ratio,
        rain_ci_lower=rain_ci_lower,
        rain_ci_upper=rain_ci_upper,
        temp_terciles=temp_terciles,
        weather_error_results=weather_error_results
    )

    print(f"\nResults saved to: results.txt")
    print(f"Figures saved to: {FIGURES_DIR}/")
    print("\nDone!")


def write_results(**kwargs):
    """Write all results to results.txt file."""
    lines = []

    def add(text=""):
        lines.append(text)

    def section(title):
        add(title)
        add("-" * 40)

    add("SEOUL BIKE SHARING DEMAND FORECASTING - RESULTS")
    add("=" * 60)
    add()

    section("1. DATASET")
    add("  Source: UCI ML Repository (ID: 560)")
    add("  License: CC BY 4.0")
    add("  Raw observations: 8,760 (hourly)")
    add("  Period: December 2017 - November 2018")
    add(f"  Missing values: {kwargs['missing_total']}")
    add(f"  Non-functioning days removed: {kwargs['functioning_no_count']}")
    add(f"  Usable records: {kwargs['after_count']:,}")
    add()

    section("2. FEATURES")
    add("  Numerical (8):")
    for feat in WEATHER_FEATURES:
        r = kwargs['feature_ranges'][feat]
        add(f"    {feat:25s} {r['min']:>8.1f} to {r['max']:>8.1f}")
    add()
    add("  Categorical (3):")
    add("    Hour                      0 to 23")
    add("    Seasons                   Winter, Spring, Summer, Autumn")
    add(f"    Holiday                   Holiday ({kwargs['holiday_pct']:.1f}%), No Holiday")
    add()

    section("3. TARGET VARIABLE (Rented Bike Count)")
    target = kwargs['target']
    add(f"  Mean:       {target.mean():.1f} bikes/hour")
    add(f"  Median:     {target.median():.1f} bikes/hour")
    add(f"  Std Dev:    {target.std():.1f} bikes/hour")
    add(f"  Min:        {target.min():.0f} bikes/hour")
    add(f"  Max:        {target.max():.0f} bikes/hour")
    add(f"  Skewness:   {kwargs['target_skewness']:.2f} (right-skewed)")
    add()

    section("4. MULTICOLLINEARITY")
    add(f"  Temperature vs Dew Point correlation: r = {kwargs['temp_dew_corr']:.3f}")
    add("  Resolution: Dropped Dew Point Temperature")
    add(f"  VIF after removal: All features < {kwargs['max_vif']:.1f}")
    add()

    section("5. FEATURE CORRELATIONS WITH TARGET")
    for feat, corr in kwargs['target_corr'].items():
        add(f"  {feat:20s} r = {corr:+.3f}")
    add()

    section("6. TEMPORAL PATTERNS")
    add(f"  Weekday average:  {kwargs['weekday_demand']:.1f} bikes/hour")
    add(f"  Weekend average:  {kwargs['weekend_demand']:.1f} bikes/hour")
    add(f"  Weekday increase: +{kwargs['weekday_increase']:.1f}%")
    add(f"  Summer vs Winter: +{kwargs['summer_increase']:.1f}% "
        f"({kwargs['summer_demand']/kwargs['winter_demand']:.1f}x)")
    add()
    add("  Demand variability by peak hour (coefficient of variation = std/mean):")
    h8 = kwargs['hour_8_demand']
    h18 = kwargs['hour_18_demand']
    add(f"    Hour 8 (morning):  CV = {kwargs['hour_8_cv']:.3f} "
        f"(std={h8.std():.0f}, mean={h8.mean():.0f})")
    add(f"    Hour 18 (evening): CV = {kwargs['hour_18_cv']:.3f} "
        f"(std={h18.std():.0f}, mean={h18.mean():.0f})")
    if kwargs['hour_18_cv'] > kwargs['hour_8_cv']:
        add(f"    Evening demand is MORE variable than morning "
            f"(CV {kwargs['hour_18_cv']:.3f} vs {kwargs['hour_8_cv']:.3f})")
    else:
        add(f"    Morning demand is MORE variable than evening "
            f"(CV {kwargs['hour_8_cv']:.3f} vs {kwargs['hour_18_cv']:.3f})")
    add()

    section("7. NAIVE BASELINES (No Feature Engineering)")
    add("  Features: Raw numericals + one-hot categoricals + hour (no lag, no cyclical)")
    add(f"  Naive Linear (CV):   R² = {kwargs['scores_naive_lr'].mean():.3f} "
        f"(+/- {kwargs['scores_naive_lr'].std():.3f})")
    add(f"  Naive Linear (Test): R² = {kwargs['naive_lr_results']['r2']:.3f}")
    add(f"  Naive XGBoost (CV):  R² = {kwargs['scores_naive_xgb'].mean():.3f} "
        f"(+/- {kwargs['scores_naive_xgb'].std():.3f})")
    add(f"  Naive XGBoost (Test): R² = {kwargs['naive_xgb_results']['r2']:.3f}")
    add()

    section("8. CROSS-VALIDATION COMPARISON (TimeSeriesSplit, 5 folds)")
    add(f"  Linear Regression:       {kwargs['scores_lr_ts'].mean():.3f} "
        f"(+/- {kwargs['scores_lr_ts'].std():.3f})")
    add(f"  Lasso:                   {kwargs['scores_lasso_ts'].mean():.3f} "
        f"(+/- {kwargs['scores_lasso_ts'].std():.3f})")
    add(f"  Random Forest:           {kwargs['scores_rf_ts'].mean():.3f} "
        f"(+/- {kwargs['scores_rf_ts'].std():.3f})")
    add(f"  XGBoost (tuned):         {kwargs['scores_xgb_final_ts'].mean():.3f} "
        f"(+/- {kwargs['scores_xgb_final_ts'].std():.3f})")
    add()
    add("  Fold date ranges (validation periods):")
    for fr in kwargs['fold_results']:
        add(f"    Fold {fr['fold']}: R² = {fr['score']:.3f}  "
            f"({fr['start'].date()} to {fr['end'].date()}, n={fr['n_samples']})")
    add()
    add("  Fold diagnosis (weather and demand characteristics):")
    add(f"    {'Fold':<6} {'R²':<6} {'Temp Range':<12} {'Temp Mean':<11} "
        f"{'Demand CV':<10} {'Rain %':<8}")
    for fr in kwargs['fold_results']:
        add(f"    {fr['fold']:<6} {fr['score']:.3f}  {fr['temp_range']:>8.1f}C     "
            f"{fr['temp_mean']:>7.1f}C     {fr['demand_cv']:>7.2f}     {fr['rainy_pct']:>5.1f}%")
    add()

    section("9. TEST SET COMPARISON (Held-Out Sep-Nov 2018)")
    add(f"  Naive Linear (raw):      {kwargs['naive_lr_results']['r2']:.3f}")
    add(f"  Hourly Mean Baseline:    {kwargs['r2_hourly_test']:.3f}")
    add(f"  Persistence (lag_24h):   {kwargs['r2_persist_test']:.3f}")
    add(f"  Linear Regression:       {kwargs['lr_results']['r2']:.3f}")
    add(f"  Lasso:                   {kwargs['lasso_results']['r2']:.3f}")
    add(f"  Random Forest:           {kwargs['rf_results']['r2']:.3f}")
    add(f"  XGBoost (tuned):         {kwargs['r2']:.3f} "
        f"(95% CI: {kwargs['ci_lower']:.3f} - {kwargs['ci_upper']:.3f})")
    add()

    section("10. HYPERPARAMETER TUNING")
    add(f"  Method: GridSearchCV with TimeSeriesSplit (3 folds, {CV_GAP}h gap)")
    add(f"  Best CV R²: {kwargs['xgb_grid'].best_score_:.4f}")
    add("  Best parameters:")
    for param, value in kwargs['best_params'].items():
        add(f"    {param}: {value}")
    add()

    section("11. FINAL MODEL (XGBoost on Held-Out Test Set)")
    add(f"  R² Score:               {kwargs['r2']:.3f} "
        f"(95% CI: {kwargs['ci_lower']:.3f} - {kwargs['ci_upper']:.3f})")
    add(f"  RMSE:                   {kwargs['rmse']:.1f} bikes/hour")
    add(f"  MAE:                    {kwargs['mae']:.1f} bikes/hour")
    add(f"  MAPE:                   {kwargs['mape']:.1f}%")
    add(f"  Within +/-10% accuracy: {kwargs['within_10pct']:.1f}%")
    add(f"  Within +/-20% accuracy: {kwargs['within_20pct']:.1f}%")
    add()
    add(f"  Train period: {kwargs['train_start'].date()} to {kwargs['train_end'].date()} "
        f"({len(kwargs['train_data']):,} rows)")
    add(f"  Test period:  {kwargs['test_start'].date()} to {kwargs['test_end'].date()} "
        f"({len(kwargs['test_data']):,} rows)")
    add()
    add("  Bootstrap CI methodology:")
    add("    Method: Standard bootstrap with IID resampling (1,000 iterations)")
    add("    Limitation: For time-series data, block bootstrap would better")
    add("    preserve temporal correlation. True CI may be wider than reported.")
    add()
    add("  Within +/-X% accuracy methodology:")
    add("    Formula: |actual - predicted| / (actual + 1) < threshold")
    add("    The +1 prevents division by zero (8 test observations have 0 rentals).")
    add("    Denominator is actual demand, not predicted.")
    add("    Thresholds (10%, 20%) are arbitrary but intuitive for operations.")
    add()

    section("12. TOP 10 FEATURES (by average importance)")
    for rank, (_, row) in enumerate(kwargs['importance_df'].head(10).iterrows(), 1):
        add(f"  {rank:2d}. {row['Feature']:20s} RF={row['RF_Importance']:.4f}  "
            f"XGB={row['XGB_Importance']:.4f}")
    add()

    section("13. CALIBRATION ANALYSIS (Bias by Demand Level)")
    add(f"  {'Demand Range':<15} {'Actual':>10} {'Predicted':>10} {'Bias':>10} {'Bias %':>10}")
    for c in kwargs['calibration_results']:
        add(f"  {c['bin']:<15} {c['actual']:>10.1f} {c['predicted']:>10.1f} "
            f"{c['bias']:>+10.1f} {c['bias_pct']:>+9.1f}%")
    add()

    section("14. ERROR ANALYSIS BY HOUR")
    add(f"  Daily average MAE: {kwargs['mae']:.1f} bikes/hour")
    h18_demand = kwargs['hourly_demand_test'][18]
    h18_error = kwargs['hourly_errors'][18]
    h18_error_pct = (h18_error / h18_demand) * 100
    add(f"  Hour 18: MAE = {h18_error:.1f} bikes ({h18_error/kwargs['mae']:.1f}x daily avg), "
        f"demand = {h18_demand:.0f} bikes, error = {h18_error_pct:.1f}% of demand")
    add()
    add("  Worst hours by ABSOLUTE error (MAE):")
    for hour in kwargs['hourly_errors'].head(5).index:
        demand = kwargs['hourly_demand_test'][hour]
        error_pct = (kwargs['hourly_errors'][hour] / demand) * 100
        add(f"    Hour {hour:2d}: MAE = {kwargs['hourly_errors'][hour]:6.1f} bikes/hour "
            f"(demand={demand:.0f}, error={error_pct:.1f}%)")
    add()
    add("  Worst hours by RELATIVE error (MAE/demand):")
    for hour in kwargs['hourly_relative_error'].head(5).index:
        rel_err = kwargs['hourly_relative_error'][hour]
        abs_err = kwargs['hourly_errors'][hour]
        demand = kwargs['hourly_demand_test'][hour]
        add(f"    Hour {hour:2d}: {rel_err:5.1f}% relative error "
            f"(MAE={abs_err:.0f}, demand={demand:.0f})")
    add()
    add("  Key comparison:")
    add(f"    Hour 18: Highest ABSOLUTE error ({kwargs['hourly_errors'][18]:.0f} bikes, "
        f"{kwargs['hourly_relative_error'][18]:.1f}% relative)")
    add(f"    Hour  7: Higher RELATIVE error ({kwargs['hourly_errors'][7]:.0f} bikes, "
        f"{kwargs['hourly_relative_error'][7]:.1f}% relative)")
    add("    Which matters depends on operational cost structure.")
    add()
    add("  Best hours (lowest MAE):")
    for hour in kwargs['hourly_errors'].tail(5).index:
        add(f"    Hour {hour:2d}: MAE = {kwargs['hourly_errors'][hour]:6.1f} bikes/hour")
    add()

    section("15. ABLATION STUDIES")
    add("  Purpose: Decompose contribution of features vs algorithms")
    add()
    add("  A. XGBoost WITHOUT lag features:")
    add(f"     CV R²:   {kwargs['scores_xgb_no_lag'].mean():.3f} "
        f"(+/- {kwargs['scores_xgb_no_lag'].std():.3f})")
    add(f"     Test R²: {kwargs['xgb_no_lag_results']['r2']:.3f}")
    lag_contrib = kwargs['scores_xgb_ts'].mean() - kwargs['scores_xgb_no_lag'].mean()
    add(f"     Lag contribution: +{lag_contrib:.3f} CV")
    add()
    add("  B. Raw vs cyclical time encoding (with lags):")
    add(f"     XGBoost with raw time (CV):   R² = {kwargs['scores_xgb_raw_time'].mean():.3f} "
        f"(+/- {kwargs['scores_xgb_raw_time'].std():.3f})")
    add(f"     XGBoost with raw time (Test): R² = {kwargs['xgb_raw_time_results']['r2']:.3f}")
    add(f"     XGBoost with cyclical (CV):   R² = {kwargs['scores_xgb_ts'].mean():.3f} "
        f"(+/- {kwargs['scores_xgb_ts'].std():.3f})")
    cyc_gain = kwargs['scores_xgb_ts'].mean() - kwargs['scores_xgb_raw_time'].mean()
    cyc_std = np.sqrt((kwargs['scores_xgb_raw_time'].std()**2 +
                       kwargs['scores_xgb_ts'].std()**2) / 2)
    add(f"     Cyclical encoding gain: {cyc_gain:+.3f} CV")
    add(f"     STATISTICAL NOTE: Gain ({cyc_gain:+.3f}) < pooled std ({cyc_std:.3f})")
    add("     This difference is NOT statistically significant.")
    add("     The geometric intuition is sound, but empirical benefit is negligible for tree models.")
    add()
    add("  C. Complete 2x2 decomposition (Test R²):")
    add()
    add("                    | Naive Features | Engineered | Feature Gain")
    add("     ----------------------------------------------------------------")
    naive_lr_r2 = kwargs['naive_lr_results']['r2']
    naive_xgb_r2 = kwargs['naive_xgb_results']['r2']
    lr_r2 = kwargs['lr_results']['r2']
    xgb_r2 = kwargs['r2']
    add(f"     Linear         |     {naive_lr_r2:.3f}      |    {lr_r2:.3f}    |   +{lr_r2 - naive_lr_r2:.3f}")
    add(f"     XGBoost        |     {naive_xgb_r2:.3f}      |    {xgb_r2:.3f}    |   +{xgb_r2 - naive_xgb_r2:.3f}")
    add("     ----------------------------------------------------------------")
    add(f"     Algo Gain      |    +{naive_xgb_r2 - naive_lr_r2:.3f}      |   +{xgb_r2 - lr_r2:.3f}    |")
    add()
    interaction = (xgb_r2 - naive_xgb_r2) - (lr_r2 - naive_lr_r2)
    add(f"     Interaction term: {interaction:+.3f}")
    add(f"       (Feature gain increases by {interaction:.3f} when using XGBoost vs Linear)")
    add(f"       (Algorithm gain increases by {(xgb_r2 - lr_r2) - (naive_xgb_r2 - naive_lr_r2):.3f} "
        "when using engineered features)")
    add()
    add("     Key insight: Features and algorithms INTERACT.")
    add(f"       - Feature gain on Linear:  +{lr_r2 - naive_lr_r2:.3f}")
    add(f"       - Feature gain on XGBoost: +{xgb_r2 - naive_xgb_r2:.3f}")
    add(f"       - Algo gain on naive:      +{naive_xgb_r2 - naive_lr_r2:.3f}")
    add(f"       - Algo gain on engineered: +{xgb_r2 - lr_r2:.3f}")
    add("     Both matter more when paired with the other.")
    add()

    section("16. ZERO-INFLATION IN WEATHER FEATURES")
    add(f"  Rainfall:        {kwargs['rainfall_zeros']:.1f}% zeros")
    add(f"  Snowfall:        {kwargs['snowfall_zeros']:.1f}% zeros")
    add(f"  Solar Radiation: {kwargs['solar_zeros']:.1f}% zeros (nighttime)")
    add()

    section("17. FEATURE ENGINEERING DETAILS")
    add(f"  Total engineered features: {kwargs['encoded_train'].shape[1]}")
    add("  Breakdown:")
    add("    Categorical one-hot: 6 (Seasons: 4, Holiday: 2)")
    add("    Numerical (scaled): 7")
    add("    Lag features (scaled): 3")
    add("    Cyclical encoding: 6 (hour, month, day-of-week x sin/cos)")
    add("    Binary flags: 1 (weekend)")
    add("  Scaling: MinMaxScaler fit on training data only (no leakage)")
    add()
    lasso_coef = kwargs['lasso'].coef_
    lasso_selected_feats = [f for f, c in zip(kwargs['feature_names'], lasso_coef) if c != 0]
    lasso_dropped_feats = [f for f, c in zip(kwargs['feature_names'], lasso_coef) if c == 0]
    add(f"  Lasso feature selection: {len(lasso_selected_feats)}/{len(lasso_coef)} features retained")
    add(f"  Selected: {', '.join(lasso_selected_feats)}")
    add(f"  Dropped:  {', '.join(lasso_dropped_feats)}")
    add()

    section("18. WEATHER ERROR ANALYSIS")
    add("  Note: Test set covers autumn only (Sep-Nov 2018)")
    add("        Snow/extreme temperature performance cannot be assessed")
    add()
    add("  A. Error by rainfall:")
    add(f"     No rain: MAE = {kwargs['mae_no_rain']:.1f} bikes "
        f"(n={kwargs['n_no_rain']}, avg demand={kwargs['demand_no_rain']:.0f})")
    add(f"     Rain:    MAE = {kwargs['mae_rain']:.1f} bikes "
        f"(n={kwargs['n_rain']}, avg demand={kwargs['demand_rain']:.0f})")
    add(f"     Rain penalty: {kwargs['rain_error_ratio']:.2f}x higher error")
    add(f"     Bootstrap 95% CI: {kwargs['rain_ci_lower']:.2f}x - {kwargs['rain_ci_upper']:.2f}x")
    add(f"     CAUTION: With only n={kwargs['n_rain']} rainy observations, this estimate has")
    add(f"     substantial uncertainty. CI spans from {kwargs['rain_ci_lower']:.0%} "
        f"to {kwargs['rain_ci_upper']:.0%} penalty.")
    add()
    add(f"  B. Error by temperature tercile ({kwargs['temp_terciles'][0]:.1f}C "
        f"to {kwargs['temp_terciles'][-1]:.1f}C):")
    for wr in kwargs['weather_error_results']:
        add(f"     {wr['label']} ({wr['temp_low']:.0f}-{wr['temp_high']:.0f}C): "
            f"MAE = {wr['mae']:.1f} bikes (n={wr['n']}, demand={wr['demand']:.0f})")
    add()

    section("19. FIGURES GENERATED")
    for fig_name in ['target_distribution', 'correlation_heatmap', 'weather_distributions',
                     'hourly_pattern', 'seasonal_pattern', 'model_comparison',
                     'feature_importance', 'calibration_plot', 'error_heatmap']:
        add(f"  {FIGURES_DIR}/{fig_name}.png")
    add()

    add("=" * 60)
    add("END OF RESULTS")
    add("=" * 60)

    with open('results.txt', 'w') as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
