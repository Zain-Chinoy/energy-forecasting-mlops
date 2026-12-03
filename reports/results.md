# Experiment results

Final model: **hist_gradient_boosting** on feature set **calendar_temp_trend** (10 features).

## Final test-period metrics (evaluated once)

| test_rmse | test_mae | test_r2 | test_mape_pct | baseline_test_rmse | rmse_improvement_vs_baseline_pct | cv_rmse_mean | cv_rmse_std |
|---|---|---|---|---|---|---|---|
| 66.83 | 52.54 | 0.87 | 4.20 | 197.64 | 66.18 | 49.63 | 6.02 |

## Distribution-shift check (Jan-Jun 2020, not used for any decision)

| shift2020_rmse | shift2020_mae | shift2020_r2 | shift2020_mape_pct |
|---|---|---|---|
| 158.44 | 119.72 | 0.19 | 10.49 |

## Exploration: cross-validated results (training period)

| model_type | feature_set | n_features | cv_rmse_mean | cv_rmse_std | cv_mae_mean | cv_r2_mean |
|---|---|---|---|---|---|---|
| hist_gradient_boosting | calendar_temp_trend | 10 | 50.12 | 6.43 | 37.07 | 0.93 |
| extra_trees | calendar_temp_trend | 10 | 51.20 | 7.20 | 37.80 | 0.92 |
| random_forest | calendar_temp_trend | 10 | 53.39 | 7.53 | 39.91 | 0.92 |
| linear_regression | calendar_temp_trend | 10 | 75.02 | 8.55 | 55.85 | 0.84 |
| ridge | calendar_temp_trend | 10 | 75.03 | 8.55 | 55.86 | 0.84 |
| hist_gradient_boosting | calendar_temp | 9 | 77.45 | 13.59 | 65.87 | 0.82 |
| extra_trees | calendar_tocumen | 10 | 77.57 | 15.46 | 66.46 | 0.82 |
| extra_trees | calendar_temp | 9 | 77.70 | 13.95 | 66.34 | 0.82 |
| random_forest | calendar_only | 6 | 78.11 | 15.66 | 65.77 | 0.82 |
| extra_trees | all_minus_wind | 15 | 78.15 | 14.98 | 67.12 | 0.82 |
| random_forest | calendar_tocumen | 10 | 78.21 | 15.24 | 66.82 | 0.82 |
| hist_gradient_boosting | calendar_only | 6 | 78.21 | 15.44 | 65.54 | 0.82 |
| random_forest | calendar_temp | 9 | 78.23 | 13.55 | 66.70 | 0.82 |
| extra_trees | all_features | 18 | 78.29 | 14.60 | 67.19 | 0.82 |
| hist_gradient_boosting | calendar_tocumen | 10 | 78.39 | 14.77 | 66.98 | 0.82 |
| extra_trees | calendar_only | 6 | 78.52 | 15.50 | 65.83 | 0.82 |
| extra_trees | all_minus_precip | 15 | 79.04 | 14.11 | 67.92 | 0.82 |
| extra_trees | calendar_temp_humidity | 12 | 79.11 | 14.53 | 68.11 | 0.81 |
| random_forest | all_features | 18 | 79.43 | 14.47 | 67.94 | 0.81 |
| random_forest | all_minus_wind | 15 | 79.51 | 14.86 | 68.14 | 0.81 |
| hist_gradient_boosting | all_minus_wind | 15 | 79.65 | 15.12 | 68.43 | 0.81 |
| random_forest | calendar_temp_humidity | 12 | 79.86 | 14.28 | 68.53 | 0.81 |
| hist_gradient_boosting | all_features | 18 | 80.00 | 14.46 | 68.68 | 0.81 |
| random_forest | all_minus_precip | 15 | 80.15 | 13.87 | 68.74 | 0.81 |
| hist_gradient_boosting | calendar_temp_humidity | 12 | 80.29 | 15.01 | 69.11 | 0.81 |
| hist_gradient_boosting | all_minus_precip | 15 | 81.17 | 14.32 | 69.74 | 0.80 |
| ridge | calendar_only | 6 | 96.58 | 15.11 | 77.65 | 0.72 |
| linear_regression | calendar_only | 6 | 96.58 | 15.12 | 77.65 | 0.72 |
| ridge | calendar_tocumen | 10 | 96.91 | 15.26 | 78.87 | 0.72 |
| linear_regression | calendar_tocumen | 10 | 96.92 | 15.28 | 78.87 | 0.72 |
| linear_regression | all_minus_wind | 15 | 96.95 | 15.52 | 78.74 | 0.72 |
| ridge | all_minus_wind | 15 | 96.96 | 15.50 | 78.75 | 0.72 |
| linear_regression | calendar_temp | 9 | 97.17 | 15.30 | 78.51 | 0.72 |
| ridge | calendar_temp | 9 | 97.18 | 15.27 | 78.52 | 0.72 |
| linear_regression | all_features | 18 | 97.37 | 15.60 | 79.19 | 0.72 |
| ridge | all_features | 18 | 97.37 | 15.57 | 79.19 | 0.72 |
| ridge | all_minus_precip | 15 | 98.13 | 15.52 | 79.83 | 0.72 |
| linear_regression | all_minus_precip | 15 | 98.14 | 15.55 | 79.84 | 0.72 |
| ridge | calendar_temp_humidity | 12 | 98.16 | 15.49 | 79.76 | 0.72 |
| linear_regression | calendar_temp_humidity | 12 | 98.17 | 15.52 | 79.77 | 0.72 |
| extra_trees | weather_only | 12 | 130.69 | 9.87 | 105.96 | 0.50 |
| random_forest | weather_only | 12 | 131.77 | 9.94 | 107.24 | 0.50 |
| hist_gradient_boosting | weather_only | 12 | 135.08 | 11.21 | 109.04 | 0.47 |
| ridge | weather_only | 12 | 142.24 | 9.30 | 116.34 | 0.41 |
| linear_regression | weather_only | 12 | 142.24 | 9.30 | 116.34 | 0.41 |
| baseline_mean | none | 0 | 196.43 | 10.04 | 163.74 | -0.12 |

## Hyperparameter search

| model_type | feature_set | params | cv_rmse_mean | cv_rmse_std | cv_mae_mean | cv_r2_mean |
|---|---|---|---|---|---|---|
| hist_gradient_boosting | calendar_temp_trend | {"learning_rate": 0.03, "max_iter": 400, "max_depth": 6, "min_samples_leaf": 10, "l2_regularization": 10.0} | 49.63 | 6.02 | 36.49 | 0.93 |
| hist_gradient_boosting | calendar_temp_trend | {"learning_rate": 0.05, "max_iter": 400, "max_depth": null, "min_samples_leaf": 100, "l2_regularization": 10.0} | 49.70 | 6.40 | 36.50 | 0.93 |
| hist_gradient_boosting | calendar_temp_trend | {"learning_rate": 0.05, "max_iter": 200, "max_depth": 6, "min_samples_leaf": 50, "l2_regularization": 0.1} | 49.85 | 6.48 | 36.80 | 0.93 |
| hist_gradient_boosting | calendar_temp_trend | {"learning_rate": 0.05, "max_iter": 400, "max_depth": 10, "min_samples_leaf": 50, "l2_regularization": 10.0} | 50.15 | 6.45 | 36.84 | 0.93 |
| hist_gradient_boosting | calendar_temp_trend | {"learning_rate": 0.05, "max_iter": 600, "max_depth": 10, "min_samples_leaf": 50, "l2_regularization": 10.0} | 50.40 | 6.45 | 37.04 | 0.93 |
| hist_gradient_boosting | calendar_temp_trend | {"learning_rate": 0.03, "max_iter": 600, "max_depth": 14, "min_samples_leaf": 20, "l2_regularization": 0.0} | 50.56 | 5.99 | 37.19 | 0.93 |
| extra_trees | calendar_temp_trend | {"n_estimators": 100, "max_depth": null, "min_samples_leaf": 2, "max_features": 1.0} | 50.77 | 7.15 | 37.57 | 0.92 |
| hist_gradient_boosting | calendar_temp_trend | {"learning_rate": 0.2, "max_iter": 400, "max_depth": 6, "min_samples_leaf": 50, "l2_regularization": 10.0} | 51.50 | 5.80 | 37.68 | 0.92 |
| hist_gradient_boosting | calendar_temp_trend | {"learning_rate": 0.1, "max_iter": 800, "max_depth": 6, "min_samples_leaf": 10, "l2_regularization": 1.0} | 51.88 | 6.45 | 37.96 | 0.92 |
| extra_trees | calendar_temp_trend | {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 5, "max_features": 0.5} | 52.77 | 7.04 | 39.13 | 0.92 |
| extra_trees | calendar_temp_trend | {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 20, "max_features": 0.8} | 53.73 | 7.69 | 40.01 | 0.92 |
| extra_trees | calendar_temp_trend | {"n_estimators": 200, "max_depth": null, "min_samples_leaf": 2, "max_features": 0.3} | 55.30 | 6.78 | 41.35 | 0.91 |
| extra_trees | calendar_temp_trend | {"n_estimators": 100, "max_depth": null, "min_samples_leaf": 20, "max_features": 0.5} | 56.79 | 7.56 | 42.78 | 0.91 |
| extra_trees | calendar_temp_trend | {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 10, "max_features": 0.3} | 59.98 | 7.52 | 45.57 | 0.89 |
| extra_trees | calendar_temp_trend | {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 10, "max_features": 0.5} | 61.15 | 7.13 | 46.47 | 0.89 |
| extra_trees | calendar_temp_trend | {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 2, "max_features": 0.5} | 61.25 | 6.73 | 46.54 | 0.89 |

Best parameters: `{"learning_rate": 0.03, "max_iter": 400, "max_depth": 6, "min_samples_leaf": 10, "l2_regularization": 10.0}`
