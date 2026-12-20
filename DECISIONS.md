# Key Design Decisions

This note captures the concrete trade-offs I made while building the pipeline rather than repeating full tables from `docs/`.

## 1. Keeping IQR Outliers and Explicit Membership Codes (`src/data.py`, `src/features.py`)

- **Decision**: Flag `order_value_inr` outliers with `is_high_value_order` (`Q1 - 1.5*IQR` = `-31.0`, `Q3 + 1.5*IQR` = `705.0`, 410 rows) instead of dropping them, and map `membership_level` with `{"Basic": 0, "Silver": 1, "Gold": 2}`.
- **Why**: High order values (up to 8,874 INR) represent large group baskets rather than sensor errors, and dropping them would distort refund rates on expensive orders. Explicit ordinal mapping avoids `LabelEncoder`'s alphabetical order (`Basic`, `Gold`, `Silver`), which would invert `Silver` and `Gold`.

## 2. Refund Model `v1` vs `v2` and `RISK_THRESHOLD = 0.2` (`src/train.py`, `src/predict.py`)

- **Decision**: Keep `LogisticRegression` (`v1`, CV ROC AUC `0.763641`, test ROC AUC `0.790111`) as the untuned baseline and promote tuned `XGBClassifier` (`v2`, CV ROC AUC `0.769782`, test ROC AUC `0.792168`) as the champion, operating at `RISK_THRESHOLD = 0.2`.
- **Why**: On ROC AUC the two models are close, and Logistic Regression actually has the smaller train-CV gap (`0.0230` vs `0.2831` untuned XGBoost), so keeping `v1` loadable via `load_model("v1")` makes it trivial to fall back to a linear model if needed. At the default `0.5` cutoff, `v2` misses 69 of 85 test refunds (`INR 8,280` total cost under `15*FP + 120*FN`). Moving to `0.2` cuts test cost to `INR 6,465` (`55 FP`, `47 FN`) because missing a refund costs 8x a false flag.

## 3. Rejecting Unknown `customer_id` at Inference (`src/predict.py`)

- **Decision**: Look up `customer_id` in `data/processed/customer_segments.csv` and raise `ValueError` for unknown customers instead of predicting a segment online with `segmenter.pkl`.
- **Why**: A live request only carries a single order, and `customer_segments.csv` is tied to the 1,048 customers seen during Part B segmentation. Failing loudly prevents silent drift or out-of-distribution segment guesses until training-only customer stats are wired into an online feature store.

## 4. TF-IDF Logistic Regression vs `all-MiniLM-L6-v2` MLP (`src/text.py`, `models/ticket_router.json`)

- **Decision**: Route tickets with `TF-IDF + LogisticRegression` (`0.950050` macro-F1, `models/ticket_tfidf_v1.pkl`) over `all-MiniLM-L6-v2` + PyTorch MLP (`0.938889` macro-F1, `models/ticket_mlp_v1.pt`).
- **Why**: The 900 synthetic tickets use distinct domain keywords (`delayed`, `payment pending`, `raita`, `app crashes`), so a sparse linear model beats a frozen 384-dim dense encoder while training and running in milliseconds without PyTorch overhead. Both models struggle mainly on multi-complaint tickets (`T0596`, `T0547`, `T0514`, `T0177`, `T0744`) where a secondary issue ("also...") draws the prediction away from the single assigned label.

## 5. Section Chunking, `MIN_SCORE = 0.21`, and Deterministic `mock_llm` (`src/rag.py`, `src/llm.py`)

- **Decision**: Chunk `data/raw/policies.md` by `## Pxx` headings (`P01`–`P12`) rather than fixed 200-character windows, reject queries below cosine similarity `0.21`, and use `mock_llm()` for extractive answers.
- **Why**: Both strategies score the same Hit@1 (`83.33%`) and Hit@3 (`91.67%`) on the 12 test queries, but fixed 200-character slicing cuts sentences in half (`...wallet credit. When it arr...`) and detaches rules from their preconditions. `MIN_SCORE = 0.21` sits cleanly between the lowest in-scope score (`0.2272`, Q4) and the highest out-of-scope score (`0.1665`, laptop query). Using an extractive `mock_llm()` keeps tests offline, fast, and deterministic; swapping in a hosted LLM later only requires replacing `mock_llm()` in `src/llm.py`.

## 6. Single-Agent Rule Routing over Multi-Agent Orchestration (`src/agent.py`, `src/memory.py`)

- **Decision**: Route turns through one deterministic `run_agent()` loop with four tools (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy`) and a 150-word buffer + regex facts + vector memory.
- **Why**: With only 12 policies and 4 tools, splitting into separate planner/logistics/policy agents would add latency and extra failure modes without improving accuracy. Notice `agent_report.md` also records one trade-off of `mock_llm()`: turns that mix `[MEMORY]` context ahead of policy context return `Policy rule applies. [MEMORY]` rather than synthesizing across both.
