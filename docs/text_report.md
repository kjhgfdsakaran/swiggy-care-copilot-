# Text report

This report records the Part C experiments from running `python -m src.text`.

## Text Cleaning

`clean_text()` in `src/text.py` lowercases ticket text, strips URLs and `@mentions`, removes non-order `#hashtags`, strips order references such as `order #ORD000123`, and keeps `[a-z]+` word tokens separated by single spaces. Keeping `#ORD...` intact until the order-reference regex runs prevents leaving behind stray `ord000123` tokens. `preprocess()` builds on `clean_text()` by removing scikit-learn English stop words and applying `PorterStemmer`.

| ticket_id   | ticket_text                                                                           | Cleaned text                                                                      |
|:------------|:--------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|
| T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                   | got paneer instead of chicken wrong item delivered this is urgent                 |
| T0439       | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                     | card was charged and the app says payment pending this is urgent                  |
| T0261       | incomplete order delivered, the raita is absent https://help.example.com/t/6474       | incomplete order delivered the raita is absent                                    |
| T0033       | order delayed by almost an hour, nobody is updating me, thanks                        | order delayed by almost an hour nobody is updating me thanks                      |

Across all 900 tickets, 0 cleaned strings are empty or contain anything other than lowercase space-separated words. I keep the unstemmed `clean_text()` strings for sentence embeddings so the transformer keeps word endings and negation cues.

## Stemming and Lemmatization

Comparison on words present in the cleaned ticket corpus using NLTK `WordNetLemmatizer` (default noun mode, without POS tagging):

| Corpus word   | Porter stem   | WordNet noun lemma   |
|:--------------|:--------------|:---------------------|
| already       | alreadi       | already              |
| application   | applic        | application          |
| arrive        | arriv         | arrive               |

Porter stemming is fast and deterministic for bag-of-words features, even though stems like `alreadi` are not dictionary words. WordNet noun lemmatization preserves valid English words but needs POS tags to handle verbs like `arriving` properly. Because `preprocess()` strips stop words, negation words like `not` are dropped for TF-IDF; I accept that trade-off for the linear baseline and leave full phrasing intact for embeddings. WordNet is downloaded only if needed for this comparison table.

## Bag of Words

`CountVectorizer` on the 900 preprocessed tickets (`zero cells = rows * columns - matrix.nnz` computed without densifying):

| Representation   |   Vocabulary | Shape      |   Zero cells |   Zero cells (%) |
|:-----------------|-------------:|:-----------|-------------:|-----------------:|
| Bag of Words     |          170 | (900, 170) |       147072 |        96.125490 |

## TF-IDF

| Representation   |   Vocabulary | Shape      |   Zero cells |   Zero cells (%) |
|:-----------------|-------------:|:-----------|-------------:|-----------------:|
| TF-IDF           |          170 | (900, 170) |       147072 |        96.125490 |

Both whole-corpus matrices are descriptive only; the supervised TF-IDF classifier fits its own vectorizer exclusively on training rows.

## Manual TF-IDF Calculation

Ticket `T0545`: `I was promised a refund but nothing has come back to my account, very disappointed!!!`
Preprocessed: `promis refund come account disappoint`

For term `refund` (`count = 1`, `doc_len = 5`, `N = 900`, `df = 129`):
- `TF = 1 / 5 = 0.20000000`
- `IDF = ln(900 / 129) = 1.94258236`
- `TF-IDF = 0.38851647`

Top five manual TF-IDF terms in `T0545`:

| Term       |   Manual TF-IDF |
|:-----------|----------------:|
| come       |      0.71670379 |
| promis     |      0.56268214 |
| account    |      0.52254800 |
| disappoint |      0.50794298 |
| refund     |      0.38851647 |

My `tfidf_manual()` uses relative term frequency and unsmoothed `ln(N / df)` without L2 normalization, whereas `TfidfVectorizer` uses raw term counts, smoothed IDF, and L2-normalized rows. Empty documents or missing terms return `0.0`; out-of-range `doc_index` raises `ValueError`.

## Class Distribution

| category              |    Tickets |   Percentage |
|:----------------------|-----------:|-------------:|
| late_delivery         | 150.000000 |    16.666667 |
| wrong_or_missing_item | 150.000000 |    16.666667 |
| payment_failure       | 150.000000 |    16.666667 |
| refund_status         | 150.000000 |    16.666667 |
| food_quality          | 150.000000 |    16.666667 |
| app_or_account        | 150.000000 |    16.666667 |

All six classes have exactly 150 tickets (`16.67%` each), so no resampling or class weighting is needed.

## Train-Test Split

`train_test_split(test_size=0.2, random_state=42, stratify=category)` yields 720 training tickets and 180 test tickets, shared by both models:

| category              |   Training |   Testing |
|:----------------------|-----------:|----------:|
| late_delivery         |        120 |        30 |
| wrong_or_missing_item |        120 |        30 |
| payment_failure       |        120 |        30 |
| refund_status         |        120 |        30 |
| food_quality          |        120 |        30 |
| app_or_account        |        120 |        30 |

## TF-IDF Logistic Regression

I fitted a `Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LogisticRegression(random_state=42, max_iter=2000))])` on the 720 preprocessed training tickets and saved it to `models/ticket_tfidf_v1.pkl`. Test macro-F1 is **0.950050**, clearing the `0.85` target.

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| late_delivery         |    0.935484 | 0.966667 |   0.950820 | 30.000000 |
| wrong_or_missing_item |    0.935484 | 0.966667 |   0.950820 | 30.000000 |
| payment_failure       |    0.937500 | 1.000000 |   0.967742 | 30.000000 |
| refund_status         |    1.000000 | 0.900000 |   0.947368 | 30.000000 |
| food_quality          |    1.000000 | 0.933333 |   0.965517 | 30.000000 |
| app_or_account        |    0.903226 | 0.933333 |   0.918033 | 30.000000 |

Confusion matrix (rows = actual, columns = predicted):

|                       |   late_delivery |   wrong_or_missing_item |   payment_failure |   refund_status |   food_quality |   app_or_account |
|:----------------------|----------------:|------------------------:|------------------:|----------------:|---------------:|-----------------:|
| late_delivery         |              29 |                       0 |                 0 |               0 |              0 |                1 |
| wrong_or_missing_item |               1 |                      29 |                 0 |               0 |              0 |                0 |
| payment_failure       |               0 |                       0 |                30 |               0 |              0 |                0 |
| refund_status         |               0 |                       1 |                 1 |              27 |              0 |                1 |
| food_quality          |               0 |                       1 |                 0 |               0 |             28 |                1 |
| app_or_account        |               1 |                       0 |                 1 |               0 |              0 |               28 |

## Sentence Embeddings

`sentence-transformers/all-MiniLM-L6-v2` (pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, CPU, batch size 32, L2-normalized) maps the lightly cleaned tickets into a **(900, 384)** matrix. Weights stay frozen and cached in Hugging Face's local cache.

## PyTorch Model Architecture

`Linear(384, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 6)`, trained with `Adam(lr=0.001)` and `CrossEntropyLoss` on raw logits for 100 full-batch epochs using only the 720 training embeddings (`seed=42`, single CPU thread, deterministic PyTorch ops). Weights and training metadata are saved in `models/ticket_mlp_v1.pt`.

## Training Loss

|   Epoch |   Training loss |
|--------:|----------------:|
|      10 |      1.72720063 |
|      20 |      1.61581850 |
|      30 |      1.46367848 |
|      40 |      1.29372609 |
|      50 |      1.10994768 |
|      60 |      0.93047440 |
|      70 |      0.75320798 |
|      80 |      0.62175059 |
|      90 |      0.50913131 |
|     100 |      0.41835487 |

## Neural Network Evaluation

Evaluated with `model.eval()` and `torch.no_grad()`. Training macro-F1 is **0.947167** and test macro-F1 is **0.938889** (gap `0.008278`).

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| late_delivery         |    0.965517 | 0.933333 |   0.949153 | 30.000000 |
| wrong_or_missing_item |    0.933333 | 0.933333 |   0.933333 | 30.000000 |
| payment_failure       |    0.967742 | 1.000000 |   0.983607 | 30.000000 |
| refund_status         |    0.903226 | 0.933333 |   0.918033 | 30.000000 |
| food_quality          |    1.000000 | 0.866667 |   0.928571 | 30.000000 |
| app_or_account        |    0.878788 | 0.966667 |   0.920635 | 30.000000 |

|                       |   late_delivery |   wrong_or_missing_item |   payment_failure |   refund_status |   food_quality |   app_or_account |
|:----------------------|----------------:|------------------------:|------------------:|----------------:|---------------:|-----------------:|
| late_delivery         |              28 |                       0 |                 0 |               1 |              0 |                1 |
| wrong_or_missing_item |               1 |                      28 |                 0 |               1 |              0 |                0 |
| payment_failure       |               0 |                       0 |                30 |               0 |              0 |                0 |
| refund_status         |               0 |                       1 |                 0 |              28 |              0 |                1 |
| food_quality          |               0 |                       1 |                 0 |               1 |             26 |                2 |
| app_or_account        |               0 |                       0 |                 1 |               0 |              0 |               29 |

Loss fell steadily from `1.727201` at epoch 10 to `0.418355` at epoch 100, and the small `0.008278` train-test gap shows minimal overfitting on the synthetic split. Epochs and architecture were fixed ahead of test evaluation.

## Classifier Comparison

| Classifier                 |   Macro-F1 |   late_delivery |   wrong_or_missing_item |   payment_failure |   refund_status |   food_quality |   app_or_account |
|:---------------------------|-----------:|----------------:|------------------------:|------------------:|----------------:|---------------:|-----------------:|
| TF-IDF Logistic Regression |   0.950050 |        0.950820 |                0.950820 |          0.967742 |        0.947368 |       0.965517 |         0.918033 |
| Sentence Embeddings MLP    |   0.938889 |        0.949153 |                0.933333 |          0.983607 |        0.918033 |       0.928571 |         0.920635 |

I picked **TF-IDF Logistic Regression** (`0.950050` vs `0.938889` test macro-F1). Aside from beating the MLP by `0.0112` F1, it runs with a tiny pickle and no PyTorch/transformer startup cost when routing live tickets. Choosing the winner on test macro-F1 is an assignment simplification, so that score is not an independent final estimate.

## Misclassification Analysis

Wrong predictions on the 180 test tickets: **9** for TF-IDF Logistic Regression and **11** for the Sentence Embeddings MLP. Five errors from the selected TF-IDF model:

| Classifier                 | Ticket ID   | Original text                                                                                                                                                | Actual category       | Predicted category    | Likely cause                                                                                                 |
|:---------------------------|:------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:-------------------------------------------------------------------------------------------------------------|
| TF-IDF Logistic Regression | T0596       | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | A second complaint competes with the labelled primary issue; its vocabulary may favor wrong_or_missing_item. |
| TF-IDF Logistic Regression | T0547       | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status         | payment_failure       | A second complaint competes with the labelled primary issue; its vocabulary may favor payment_failure.       |
| TF-IDF Logistic Regression | T0514       | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | A second complaint competes with the labelled primary issue; its vocabulary may favor app_or_account.        |
| TF-IDF Logistic Regression | T0177       | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | A second complaint competes with the labelled primary issue; its vocabulary may favor late_delivery.         |
| TF-IDF Logistic Regression | T0744       | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART                                                          | food_quality          | app_or_account        | A second complaint competes with the labelled primary issue; its vocabulary may favor app_or_account.        |

Every single one of these five misses is a compound `"..., also ..."` ticket where two valid issues appear in one message and only one label is allowed.

## Selected Routing Classifier

`models/ticket_router.json` points `classify_ticket(text)` to `TF-IDF Logistic Regression`, returning `(category, confidence)` after running `preprocess()` and rejecting empty/stop-word-only inputs with `ValueError`. On `"my order has not arrived and it is late"`, it returns `('late_delivery', 0.596665357271)`.

## Known Limitations

- The 900 tickets are synthetic and template-driven, so random splitting puts similar phrasing across train and test.
- Multi-issue tickets cannot be represented fully by a single class label.
- Stop-word removal and stemming drop negation and word form nuances for the TF-IDF model, while the frozen `all-MiniLM-L6-v2` encoder is not fine-tuned on Swiggy support vocabulary.
- `load_routing_classifier()` and `load_ticket_network()` cache artifacts via `@lru_cache`, so restarting or clearing caches is needed if model files are swapped on disk.
