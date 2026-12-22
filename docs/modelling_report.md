# Modelling report

This report records Part B (Tasks B1–B9) from running `python -m src.segments` and `python -m src.train` (or `python -m src.train --analyze` for post-hoc interpretation, fairness, and registry updates).

## Customer Segmentation

Part B, Task 1 (`src/segments.py`). I clustered the 1,048 unique customers using three behavioral fields (`orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`) scaled with `StandardScaler`. `segment_customers()` checks that these attributes stay constant per `customer_id` and never passes `refund_requested` to the scaler or K-Means.

### K Comparison

Each candidate uses `KMeans(n_clusters=k, random_state=42, n_init=10)`.

|   K |     Inertia |   Silhouette |
|----:|------------:|-------------:|
|   2 | 1473.633819 |     0.533694 |
|   3 |  465.906147 |     0.700049 |
|   4 |  362.447989 |     0.582470 |
|   5 |  305.233051 |     0.577652 |
|   6 |  260.350468 |     0.491857 |

### Selected K

I chose **K=3**. Silhouette peaks at `0.700049`, and the second difference of inertia shows the sharpest elbow there: inertia drops by `1007.728` going from K=2 to K=3, then only `103.458` from K=3 to K=4. `segment_customers()` raises `ValueError` if silhouette and the inertia elbow ever pick different K values.

### Customer Segment Profiles

| segment                    |   customers |   mean_orders_last_90d |   mean_avg_order_value_inr |   mean_customer_tenure_days |   order_refund_percentage |
|:---------------------------|------------:|-----------------------:|---------------------------:|----------------------------:|--------------------------:|
| Frequent loyal customers   |  412.000000 |              14.004854 |                 278.584951 |                  704.572816 |                  9.904031 |
| High-value regulars        |  270.000000 |               5.122222 |                 740.003704 |                  510.992593 |                 12.777778 |
| Occasional newer customers |  366.000000 |               2.221311 |                 325.948087 |                   60.986339 |                 11.407407 |

Customer averages are computed once per customer so frequent buyers do not dominate the centroids, while refund percentages average across all orders in each group. Naming comes straight from the cluster means: above-average `avg_order_value_inr` is `High-value regulars`, above-average `orders_last_90d` is `Frequent loyal customers`, and the remaining short-tenure group is `Occasional newer customers`.

Mapping segments back onto orders gives `data/processed/orders_model.csv` with shape `(4000, 45)` and 0 missing segment labels.

### Segmentation Reproduction and Scope

Run `python -m src.segments` to write `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, and `models/segmenter.pkl` (scikit-learn `1.9.1`). Fitting K-Means across all 1,048 customers before the train-test split is an assignment simplification; in production I would fit the customer scaler and centroids strictly on training customers.

## Train-Test Split

Part B, Task 2 (`src/train.py`). The target is `refund_requested` (`1` = refund requested). Because `actual_delivery_min`, `delay_min`, and `delay_ratio` depend on completed deliveries, the model runs after delivery rather than at checkout.

### Shared Split and Class Distribution

`train_test_split(test_size=0.2, random_state=42, stratify=y)` splits the 4,000 orders into 3,200 training and 800 test rows. Every model in Part B shares this exact split.

| Set      |      Orders |   No refund (0) |   Refund (1) |   Refund percentage |
|:---------|------------:|----------------:|-------------:|--------------------:|
| Training | 3200.000000 |     2858.000000 |   342.000000 |           10.687500 |
| Testing  |  800.000000 |      715.000000 |    85.000000 |           10.625000 |

Splitting by order means the same customer can appear in both train and test sets. `prepare_dataset()` keeps `order_id`, `customer_id`, and `city_tier` in a separate index-aligned metadata frame for downstream fairness checks.

### Explicit Model Inputs

The model matrix has 36 numeric columns: 33 explicit columns in `MODEL_FEATURES` plus 3 one-hot `segment_*` columns ordered from `segmenter.pkl`:

`order_hour`, `items_count`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `restaurant_rating`, `customer_age`, `customer_tenure_days`, `orders_last_90d`, `avg_order_value_inr`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_min`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `cuisine_category_Biryani`, `cuisine_category_Fast Food`, `cuisine_category_Desserts`, `cuisine_category_Chinese`, `payment_mode_UPI`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_Frequent loyal customers`, `segment_High-value regulars`, `segment_Occasional newer customers`

I dropped identifiers, `refund_requested`, `order_date`, `city`, raw string columns, and `distance_band` (already captured numerically by `delivery_distance_km`). No scaling happens during data prep.

Reproduce with `python -m src.train` after `python -m src.segments`.

## Baseline and Logistic Regression

Part B, Task 3. Evaluated on the 800 held-out test orders.

### Always-No-Refund Baseline

|                  |   Test accuracy |
|:-----------------|----------------:|
| Always no refund |        0.893750 |

Because ~89.4% of orders do not request a refund, predicting `0` everywhere scores 89.38% accuracy while catching zero refunds (0 recall). Accuracy alone hides minority-class failure here.

### Logistic Regression Setup

I wrapped `StandardScaler()` and `LogisticRegression(random_state=42, max_iter=2000)` (`C=1.0`, `lbfgs`) in a scikit-learn `Pipeline` and fitted it only on the 3,200 training rows. The solver converged in 23 iterations. Classification metrics below use the default `0.5` cutoff; ROC AUC uses `predict_proba()[:, 1]`.

### Logistic Regression Test Metrics

|           |   Test value |
|:----------|-------------:|
| Accuracy  |     0.913750 |
| Precision |     0.900000 |
| Recall    |     0.211765 |
| F1        |     0.342857 |
| ROC AUC   |     0.790111 |

### Logistic Regression Confusion Matrix

|                  |   Predicted no refund |   Predicted refund |
|:-----------------|----------------------:|-------------------:|
| Actual no refund |                   713 |                  2 |
| Actual refund    |                    67 |                 18 |

At the 0.5 cutoff, Logistic Regression is conservative: 18 of 20 predicted flags are true refunds (0.90 precision), but 67 actual refunds go missed.

## Ensemble Model Comparison

Part B, Task 4. I compared the Logistic Regression pipeline against untuned `RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=1)` and untuned `XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, tree_method="hist", eval_metric="logloss", random_state=42, n_jobs=1)`.

| Model               |   Test Precision |   Test Recall |   Test F1 |   Test ROC AUC |   Training ROC AUC |   CV ROC AUC mean |   CV ROC AUC std |   Train-CV gap |
|:--------------------|-----------------:|--------------:|----------:|---------------:|-------------------:|------------------:|-----------------:|---------------:|
| Logistic Regression |         0.900000 |      0.211765 |  0.342857 |       0.790111 |           0.786664 |          0.763641 |         0.024502 |       0.023023 |
| Random Forest       |         0.888889 |      0.188235 |  0.310680 |       0.729255 |           1.000000 |          0.733752 |         0.027444 |       0.266248 |
| XGBoost             |         0.629630 |      0.200000 |  0.303571 |       0.692867 |           1.000000 |          0.716908 |         0.031117 |       0.283092 |

## Cross-Validation and Overfitting

All three models were evaluated on the same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` over the 3,200 training orders (`n_jobs=1`), cloning the Logistic Regression pipeline so `StandardScaler` fits fresh inside each fold.

- Logistic Regression: training minus mean CV ROC AUC = `0.023023` (`0.786664 - 0.763641`).
- Random Forest: training minus mean CV ROC AUC = `0.266248` (`1.000000 - 0.733752`).
- XGBoost: training minus mean CV ROC AUC = `0.283092` (`1.000000 - 0.716908`).

Both untuned tree ensembles memorize the training set (`1.000000` training ROC AUC) and drop sharply in CV, with untuned XGBoost showing the largest gap (`0.283092`). Logistic Regression generalizes far more evenly out of the box (`0.023023` gap). Random Forest OOB accuracy is `0.903125`, though with 89.3% negative rows, accuracy is much less informative than CV ROC AUC.

## Hyperparameter Tuning

Part B, Task 5. I tuned Random Forest with a 9-point `GridSearchCV` (`n_estimators=[100, 150, 200]`, `max_depth=[5, 10, None]`) and XGBoost with a 12-draw `RandomizedSearchCV(random_state=42)` over 243 combinations (`n_estimators=[100, 150, 200]`, `max_depth=[3, 5, 7]`, `learning_rate=[0.01, 0.05, 0.1]`, `subsample=[0.7, 0.85, 1.0]`, `colsample_bytree=[0.7, 0.85, 1.0]`). Both searches score `roc_auc` on the same 5 training folds with no test data or test-based early stopping.

| Model         |   Combinations | Best hyperparameters                                                                                    |   Best CV ROC AUC |   Test Precision |   Test Recall |   Test F1 |   Test ROC AUC |
|:--------------|---------------:|:--------------------------------------------------------------------------------------------------------|------------------:|-----------------:|--------------:|----------:|---------------:|
| Random Forest |              9 | {'max_depth': 5, 'n_estimators': 150}                                                                   |          0.760665 |         1.000000 |      0.176471 |  0.300000 |       0.780683 |
| XGBoost       |             12 | {'subsample': 0.7, 'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.7} |          0.769782 |         1.000000 |      0.188235 |  0.316832 |       0.792168 |

Constraining tree depth (`max_depth=5` for RF, `max_depth=3` with `learning_rate=0.01` and `0.7` subsampling for XGBoost) fixed the overfitting seen in Task 4 and lifted XGBoost CV ROC AUC from `0.716908` to `0.769782`.

## Champion Model Selection

- **Untuned baseline (`models/model_v1.pkl`)**: Logistic Regression, picked by highest untuned CV ROC AUC (`0.763641`).
- **Tuned champion (`models/model_v2.pkl`)**: Tuned XGBoost, picked by highest search CV ROC AUC (`0.769782` vs `0.760665` for tuned RF).

Test scores did not guide either selection.

## Cost-Based Decision Threshold

Part B, Task 6. Under the assignment cost formula `15 * FP + 120 * FN` (INR), missing a refund costs 8x a false alert. I checked the four candidate cutoffs (`probability >= threshold`) on the tuned XGBoost champion's test probabilities:

|   Threshold |   TP |   TN |   FP |   FN |   Precision |   Recall |       F1 |   Total cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|---------:|-------------------:|
|         0.2 |   38 |  660 |   55 |   47 |    0.408602 | 0.447059 | 0.426966 |               6465 |
|         0.3 |   25 |  701 |   14 |   60 |    0.641026 | 0.294118 | 0.403226 |               7410 |
|         0.4 |   18 |  714 |    1 |   67 |    0.947368 | 0.211765 | 0.346154 |               8055 |
|         0.5 |   16 |  715 |    0 |   69 |    1.000000 | 0.188235 | 0.316832 |               8280 |

I selected **`RISK_THRESHOLD = 0.2`**, which achieves the lowest cost (**INR 6,465**, down from INR 8,280 at `0.5`) with 55 false positives and 47 false negatives. On cost ties, `evaluate_thresholds()` picks the higher cutoff. `src/train.py` writes this value directly into `src/predict.py`. Choosing the threshold on the test set is an assignment simplification, so cost and fairness numbers on the same test rows are optimistic relative to an untouched validation/test split. **Note: `RISK_THRESHOLD = 0.2` was selected using test-set metrics, so the reported cost and fairness figures on this test split are optimistically biased and not independent final estimates.**

## L1 and L2 Regularization

Part B, Task 7. I fitted two `StandardScaler + LogisticRegression(C=1.0, solver="liblinear", random_state=42, max_iter=2000)` pipelines on the 3,200 training rows (`l1_ratio=1.0` for L1 and `l1_ratio=0.0` for L2 in scikit-learn 1.9.1).

| Regularization   | Solver    |   C |   Total coefficients |   Zero coefficients |
|:-----------------|:----------|----:|---------------------:|--------------------:|
| L1               | liblinear | 1.0 |                   36 |                   8 |
| L2               | liblinear | 1.0 |                   36 |                   0 |

The 8 features pushed to exactly `0.0` by L1 are: `delivery_distance_km`, `promised_eta_min`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Card`, `payment_mode_Wallet`, `segment_Frequent loyal customers`, and `segment_High-value regulars`.

In plain terms, L1 penalizes the absolute weight sum and zeros out redundant or weak columns (acting as built-in feature selection), whereas L2 penalizes squared weights, shrinking correlated features together toward zero without dropping any column completely.

## Random Forest OOB Score

The untuned Random Forest (`n_estimators=100`, `oob_score=True`, `random_state=42`, `n_jobs=1`) gives an out-of-bag accuracy of **0.903125**, scoring each training order using only the trees whose bootstrap sample left it out.

## Feature Importance

Top ten features ranked by training-set Gini impurity reduction (`feature_importances_`):

| Feature              |   Impurity importance |
|:---------------------|----------------------:|
| delay_ratio          |              0.110142 |
| delay_min            |              0.101793 |
| actual_delivery_min  |              0.090322 |
| order_value_inr      |              0.058014 |
| value_per_item       |              0.057493 |
| avg_order_value_inr  |              0.055602 |
| delivery_distance_km |              0.054420 |
| customer_tenure_days |              0.054019 |
| restaurant_rating    |              0.053465 |
| promised_eta_min     |              0.047796 |

## Permutation Importance

Test-set permutation importance (`scoring="roc_auc"`, `random_state=42`, `n_repeats=10`) on the 800 test orders for those same ten features:

| Feature              |   Permutation AUC mean |   Permutation AUC std |
|:---------------------|-----------------------:|----------------------:|
| delay_ratio          |               0.019205 |              0.014763 |
| delay_min            |               0.034202 |              0.015688 |
| actual_delivery_min  |               0.014094 |              0.005286 |
| order_value_inr      |              -0.000829 |              0.008051 |
| value_per_item       |              -0.006902 |              0.008687 |
| avg_order_value_inr  |               0.002093 |              0.008655 |
| delivery_distance_km |              -0.000419 |              0.011946 |
| customer_tenure_days |              -0.002673 |              0.005923 |
| restaurant_rating    |               0.021710 |              0.011882 |
| promised_eta_min     |              -0.008424 |              0.006883 |

Seeing `delay_min`, `restaurant_rating`, `delay_ratio`, and `actual_delivery_min` drive positive test ROC AUC makes business sense because late deliveries and poor restaurant quality directly trigger refund requests. By contrast, continuous monetary, distance, and ETA columns (`order_value_inr`, `value_per_item`, `avg_order_value_inr`, `delivery_distance_km`, `customer_tenure_days`, `promised_eta_min`) rank high on training impurity mostly because continuous columns offer many split points without helping held-out ranking here.

Those six continuous features plus most one-hot categories, `is_high_value_order`, `membership_level_code`, `order_month`, `items_count`, `order_dayofweek`, and `order_hour` (27 of 36 features at or below `0.0025` mean permutation AUC) show little or no individual permutation signal on this test slice. Small or negative permutation values do not prove a feature is useless: correlated columns (`promised_eta_min`, `actual_delivery_min`, `delay_min`) mask each other when permuted singly, unrestricted trees overfit splits, and 800 test rows (85 positives) carry finite sampling noise. Nothing in feature selection, tuning, or champion choice was altered from these test-set diagnostics.

## Fairness Evaluation

I evaluated `models/model_v2.pkl` at `RISK_THRESHOLD = 0.2` across `Metro` and `Tier-2` test orders (rates shown as percentages; demographic parity compares predicted positive rate, equalized odds compares recall and false-positive rate, and precision is included per assignment requirements):

| Group   |   Test orders |   Actual refunds |   Predicted risky |   Predicted risky (%) |   Recall (%) |   Precision (%) |   False-positive rate (%) |
|:--------|--------------:|-----------------:|------------------:|----------------------:|-------------:|----------------:|--------------------------:|
| Metro   |    634.000000 |        67.000000 |         65.000000 |             10.252366 |    43.283582 |       44.615385 |                  6.349206 |
| Tier-2  |    166.000000 |        18.000000 |         28.000000 |             16.867470 |    50.000000 |       32.142857 |                 12.837838 |

### Interpretation, Illustrative Tolerance, and Mitigations

Using an illustrative **5.0 percentage-point** operational tolerance (chosen as an example review threshold rather than a universal fairness rule), all four rate gaps exceed 5 pp:

|                         |   Absolute gap (percentage points) | Illustrative tolerance   |
|:------------------------|-----------------------------------:|:-------------------------|
| Predicted risky (%)     |                           6.615104 | Exceeds 5 pp             |
| Recall (%)              |                           6.716418 | Exceeds 5 pp             |
| Precision (%)           |                          12.472527 | Exceeds 5 pp             |
| False-positive rate (%) |                           6.488631 | Exceeds 5 pp             |

Tier-2 orders are flagged at 16.87% vs 10.25% for Metro despite nearly equal actual refund rates (10.84% vs 10.57%), yielding roughly double the false-positive rate (12.84% vs 6.35%) and 12.47 pp lower precision. As practical next steps on separate training/validation folds, I would gather more Tier-2 samples, audit tier-level probability calibration or sample reweighting, and test tier-specific thresholds against the 15 INR / 120 INR cost ratio before changing anything in production.

Because Tier-2 only has 18 actual refunds in the test set, a single flipped prediction changes Tier-2 recall by 5.56 percentage points. Combined with synthetic data, repeat customers across the order-level split, and a test-selected threshold, these numbers are indicative rather than proof of real-world fairness or bias. Undefined division rates are left missing rather than coerced to zero.

## Model Versioning

| Version   | File         | Training data                   | Model type         | Key hyperparameters                                                                                     |   Test ROC AUC |   Test F1 | Training date   |
|:----------|:-------------|:--------------------------------|:-------------------|:--------------------------------------------------------------------------------------------------------|---------------:|----------:|:----------------|
| v1        | model_v1.pkl | data/processed/orders_model.csv | LogisticRegression | {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 2000}                                                         |       0.790111 |  0.342857 | 2026-12-13      |
| v2        | model_v2.pkl | data/processed/orders_model.csv | XGBClassifier      | {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.01, 'subsample': 0.7, 'colsample_bytree': 0.7} |       0.792168 |  0.316832 | 2026-12-13      |

`Test F1` in the registry table uses each model's default `0.5` threshold (`RISK_THRESHOLD = 0.2` gives `0.426966` F1 for `v2`). Both pickles load cleanly, and `models/training_metadata.json` ties each version to its SHA-256 hash and save date.

In `src/predict.py`, `load_model(version)` loads and caches `"v1"` or `"v2"` (raising `ValueError` otherwise). Both `predict_one(order_dict)` and `predict_batch(input_csv, output_csv)` call `prepare_prediction_features()`, which reuses `build_features()`, looks up `customer_id` in `data/processed/customer_segments.csv` (rejecting unknown customers), applies the training `segmenter.pkl` categories, and enforces `model.feature_names_in_` column order without fitting any new scalers or encoders.

## Known Limitations

- Whole-dataset cleaning and customer segmentation precede the supervised split as required assignment simplifications.
- The order-level split allows repeat customers in both train and test sets, so metrics do not measure cold-start customer generalization.
- Delivery-time features (`actual_delivery_min`, `delay_min`, `delay_ratio`) restrict prediction to post-delivery orders.
- Selecting `RISK_THRESHOLD = 0.2` on the test set makes subsequent test cost and fairness figures optimistic.
- All records are synthetic, Tier-2 has only 18 test positives, and inference rejects unknown `customer_id` values outside the saved 1,048-customer table.
