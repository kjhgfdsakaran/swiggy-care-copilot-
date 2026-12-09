# Model registry

| Artifact | Contents | Reproduce |
|---|---|---|
| `segmenter.pkl` | Fitted StandardScaler and KMeans, clustering feature names, and segment label/name mapping. | `python -m src.segments` |

The segmenter uses scikit-learn 1.9.1 and the whole unique-customer dataset, as required by Part B Task 1. Load only this trusted local pickle with the pinned project environment.

Part B Task 3 fits and evaluates logistic regression without selecting or persisting a final prediction model. Later model-comparison and model-selection tasks remain pending.
