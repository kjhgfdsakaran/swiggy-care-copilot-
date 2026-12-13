# Model registry

| Version   | File         | Training data                   | Model type         | Key hyperparameters                                                                                     |   Test ROC AUC |   Test F1 | Training date   |
|:----------|:-------------|:--------------------------------|:-------------------|:--------------------------------------------------------------------------------------------------------|---------------:|----------:|:----------------|
| v1        | model_v1.pkl | data/processed/orders_model.csv | LogisticRegression | {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 2000}                                                         |       0.790111 |  0.342857 | 2026-12-13      |
| v2        | model_v2.pkl | data/processed/orders_model.csv | XGBClassifier      | {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.01, 'subsample': 0.7, 'colsample_bytree': 0.7} |       0.792168 |  0.316832 | 2026-12-13      |

F1 uses each classifier's default **0.5 threshold**, matching Tasks B3-B5. The operational risk threshold remains 0.2; the separate Task B6 table reports F1 at that threshold. Both versions were selected using training cross-validation ROC AUC, never test metrics.

Training dates are recorded in `training_metadata.json`, tied to artifact SHA-256 hashes. The initial dates come from the executed B5/B6 training session on 2026-12-09; commit `d0e3014` also records the initial saved artifacts. Future `python -m src.train` executions record their actual save date in Asia/Kolkata. Exact original training times were not recorded.

`segmenter.pkl` separately contains the fitted customer scaler, KMeans, and category mapping; reproduce it with `python -m src.segments`. Load only these trusted local artifacts in the pinned environment. Regenerate this registry from saved models with `python -m src.train --analyze`.
