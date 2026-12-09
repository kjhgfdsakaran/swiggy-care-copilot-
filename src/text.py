"""Analyze and classify support tickets. Run python -m src.text."""

import re
from functools import lru_cache
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
import torch
from torch import nn
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import update_report


ROOT = Path(__file__).resolve().parents[1]
STEMMER = PorterStemmer()
CATEGORIES = ["late_delivery", "wrong_or_missing_item", "payment_failure",
              "refund_status", "food_quality", "app_or_account"]
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def clean_text(s):
    if not isinstance(s, str):
        raise ValueError("Ticket text must be a string.")
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    # Leave numeric/order hashtags until the order-reference removal step.
    s = re.sub(r"#(?!(?:ord)?\d+\b)\w+", " ", s)
    s = re.sub(r"\border\s*#?\s*(?:ord)?\d+\b|\b#?ord\d+\b", " ", s)
    return " ".join(re.findall(r"[a-z]+", re.sub(r"[^a-z\s]", " ", s)))


def preprocess(s):
    return " ".join(STEMMER.stem(word) for word in clean_text(s).split() if word not in ENGLISH_STOP_WORDS)


def tfidf_manual(corpus, doc_index, term):
    if not 0 <= doc_index < len(corpus):
        raise ValueError("doc_index must identify a document in the corpus.")
    documents = [document.split() for document in corpus]
    words = documents[doc_index]
    if not words or term not in words:
        return 0.0
    document_frequency = sum(term in document for document in documents)
    return float(words.count(term) / len(words) * np.log(len(documents) / document_frequency))


def describe_text_matrices(corpus):
    bow = CountVectorizer().fit_transform(corpus)
    tfidf = TfidfVectorizer().fit_transform(corpus)
    rows = []
    for name, matrix in [("Bag of Words", bow), ("TF-IDF", tfidf)]:
        cells = matrix.shape[0] * matrix.shape[1]
        rows.append({"Representation": name, "Vocabulary": matrix.shape[1], "Shape": str(matrix.shape),
                     "Zero cells": cells - matrix.nnz, "Zero cells (%)": 100 * (cells - matrix.nnz) / cells})
    return bow, tfidf, pd.DataFrame(rows).set_index("Representation")


def class_distribution(tickets):
    if tickets.empty or not tickets.category.isin(CATEGORIES).all():
        raise ValueError("Tickets must have nonmissing categories from the six supported classes.")
    counts = tickets.category.value_counts().reindex(CATEGORIES, fill_value=0)
    return pd.DataFrame({"Tickets": counts, "Percentage": 100 * counts / len(tickets)})


def split_tickets(tickets):
    return train_test_split(tickets.index, test_size=0.2, random_state=42, stratify=tickets.category)


def train_tfidf_classifier(train_text, train_labels):
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(random_state=42, max_iter=2000)),
    ])
    return model.fit(train_text, train_labels)


def evaluate_tickets(actual, predicted):
    report = classification_report(actual, predicted, labels=CATEGORIES, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report).T.loc[CATEGORIES, ["precision", "recall", "f1-score", "support"]]
    matrix = pd.DataFrame(confusion_matrix(actual, predicted, labels=CATEGORIES),
                          index=CATEGORIES, columns=CATEGORIES)
    return per_class, matrix, report["macro avg"]["f1-score"]


@lru_cache(maxsize=1)
def load_embedding_model():
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(1)
    return SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu")


def encode_texts(texts):
    if isinstance(texts, str):
        raise ValueError("Supply a sequence of texts, not a single string.")
    texts = list(texts)
    if not texts or any(not isinstance(value, str) or not value.strip() for value in texts):
        raise ValueError("Embedding texts must be nonempty strings.")
    embeddings = load_embedding_model().encode(texts, batch_size=32, show_progress_bar=False,
                                              convert_to_numpy=True, normalize_embeddings=True)
    assert embeddings.shape == (len(texts), 384), "Expected 384-dimensional sentence embeddings."
    return embeddings


def build_ticket_network(input_dim=384, hidden_dim=64, dropout=0.2, classes=6):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden_dim, classes))


def train_ticket_network(train_embeddings, train_labels, epochs=100):
    if epochs < 100:
        raise ValueError("The assignment requires at least 100 training epochs.")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    model = build_ticket_network()
    inputs = torch.as_tensor(train_embeddings, dtype=torch.float32)
    labels = torch.tensor([CATEGORIES.index(label) for label in train_labels], dtype=torch.long)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = model(inputs)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            history.append({"Epoch": epoch, "Training loss": float(loss.detach())})
    return model, pd.DataFrame(history)


def network_probabilities(model, embeddings):
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(embeddings, dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()


@lru_cache(maxsize=1)
def load_ticket_network():
    checkpoint = torch.load(ROOT / "models/ticket_mlp_v1.pt", map_location="cpu", weights_only=True)
    model = build_ticket_network(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def write_network_report(embeddings, history, train_f1, metrics, report_path):
    per_class, matrix, test_f1 = metrics
    gap = train_f1 - test_f1
    first_loss, last_loss = history["Training loss"].iloc[[0, -1]]
    report = f"""# Text report

## Sentence Embeddings

`{EMBEDDING_MODEL}` at revision `{EMBEDDING_REVISION}` encodes lightly cleaned, non-stemmed text into shape **{embeddings.shape}**. The frozen pretrained model runs on CPU with batch size 32 and L2-normalized output, loaded lazily and reused within a process. Its initial public download requires no API key; subsequent loads reuse the normal Hugging Face cache outside the repository. No ticket labels fit or fine-tune this encoder.

## PyTorch Model Architecture

`Linear(384, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 6)`. Integer labels follow this saved category order: {', '.join(CATEGORIES)}. The network uses Adam with learning rate 0.001 and CrossEntropyLoss on raw logits, without a preceding softmax.

Only embeddings at the shared training indices fit the network, using full-batch updates for {int(history.Epoch.max())} epochs fixed in advance. NumPy and PyTorch seeds are 42, PyTorch uses one CPU thread and deterministic algorithms. Every update clears gradients, computes logits, computes loss, backpropagates, and steps the optimizer. Dropout randomly masks hidden activations during training to reduce dependence on particular units; it is disabled during evaluation.

## Training Loss

Actual training-mode loss, recorded every ten epochs:

{history.to_markdown(index=False, floatfmt=['.0f', '.8f'])}

## Neural Network Evaluation

Evaluation uses `model.eval()` and `torch.no_grad()`, applying softmax only to obtain class scores. Training macro-F1 is **{train_f1:.6f}**; test macro-F1 is **{test_f1:.6f}**, with a train-minus-test gap of {gap:.6f}.

{per_class.to_markdown(floatfmt='.6f')}

{matrix.to_markdown()}

Recorded loss {'decreases' if last_loss < first_loss else 'does not decrease'} from {first_loss:.6f} at epoch {int(history.Epoch.iloc[0])} to {last_loss:.6f} at epoch {int(history.Epoch.iloc[-1])}, indicating {'successful fitting of the training objective' if last_loss < first_loss else 'a need to investigate training'}. The observed generalization gap is {gap:.6f}; a positive gap is consistent with some overfitting, but the small synthetic test set cannot establish deployment performance. Neither epochs nor hyperparameters were selected from test performance.

`models/ticket_mlp_v1.pt` stores weights, architecture, category mapping, embedding revision, random seed, learning rate, epoch count, and the recorded loss history for reproducible loading.
"""
    update_report(report_path, report)


def write_tfidf_report(tickets, train_indices, test_indices, metrics, report_path):
    per_class, matrix, macro_f1 = metrics
    counts = pd.DataFrame({"Training": tickets.loc[train_indices].category.value_counts(),
                           "Testing": tickets.loc[test_indices].category.value_counts()}).reindex(CATEGORIES)
    report = f"""# Text report

## Train-Test Split

One reusable `train_test_split(test_size=0.2, random_state=42, stratify=category)` gives {len(train_indices)} training and {len(test_indices)} testing tickets. Both classifiers use these exact row indices; original ticket IDs and text remain available for error analysis.

{counts.to_markdown()}

## TF-IDF Logistic Regression

A Pipeline fits a new TfidfVectorizer and LogisticRegression (`random_state=42`, `max_iter=2000`, default L2 regularization) only on preprocessed training tickets. The complete-corpus descriptive vectorizers are not reused. No test-based tuning is performed.

Test macro-F1: **{macro_f1:.6f}**. The assignment's 0.85 minimum is {'met' if macro_f1 >= 0.85 else 'not met'}.

{per_class.to_markdown(floatfmt='.6f')}

Confusion matrix: rows are actual categories; columns are predicted categories, in the same order throughout the report.

{matrix.to_markdown()}

Saved pipeline: `models/ticket_tfidf_v1.pkl`. Training uses only the training vocabulary and IDF values; prediction applies `preprocess()` before the saved pipeline.
"""
    update_report(report_path, report)


def write_distribution_report(tickets, report_path):
    distribution = class_distribution(tickets)
    balanced = distribution.Tickets.nunique() == 1
    report = f"""# Text report

## Class Distribution

{distribution.to_markdown(floatfmt='.6f')}

The dataset is {'balanced: every category has the same number of tickets' if balanced else 'imbalanced: category counts differ'}. These are the actual supplied counts; no resampling or class reweighting changes the distribution.
"""
    update_report(report_path, report)


def write_vectorization_report(tickets, corpus, summary, report_path):
    selected = next(index for index, document in enumerate(corpus) if "refund" in document.split())
    term = "refund"
    words = corpus.iloc[selected].split()
    count, total = words.count(term), len(words)
    document_frequency = sum(term in document.split() for document in corpus)
    tf, idf = count / total, np.log(len(corpus) / document_frequency)
    top_terms = pd.DataFrame([{"Term": word, "Manual TF-IDF": tfidf_manual(corpus, selected, word)}
                              for word in sorted(set(words))]).sort_values("Manual TF-IDF", ascending=False).head(5)
    report = f"""# Text report

## Bag of Words

CountVectorizer counts tokens in preprocessed tickets; zero cells are calculated as `rows * columns - matrix.nnz`, without densifying.

{summary.loc[['Bag of Words']].to_markdown(floatfmt='.6f')}

## TF-IDF

{summary.loc[['TF-IDF']].to_markdown(floatfmt='.6f')}

These whole-corpus matrices are descriptive exploration only. Classifier evaluation fits a separate vectorizer on training tickets.

## Manual TF-IDF Calculation

Ticket `{tickets.iloc[selected].ticket_id}`: {tickets.iloc[selected].ticket_text}

Preprocessed: `{corpus.iloc[selected]}`

Selected term: `{term}`. Count = {count}; total document terms = {total}; total documents = {len(corpus)}; documents containing the term = {document_frequency}.

- TF = {count} / {total} = {tf:.8f}.
- IDF = ln({len(corpus)} / {document_frequency}) = {idf:.8f}.
- TF-IDF = TF x IDF = **{tfidf_manual(corpus, selected, term):.8f}**.

The five highest manual scores in this ticket:

{top_terms.to_markdown(index=False, floatfmt='.8f')}

The manual formula uses relative term frequency and unsmoothed `ln(N / df)`, with no vector normalization. Default TfidfVectorizer uses raw counts, smoothed IDF with an added constant, and L2 normalization, so its values differ. An absent term or empty selected document returns 0; an invalid document index raises ValueError.
"""
    update_report(report_path, report)


def write_cleaning_report(tickets, cleaned, report_path):
    examples = tickets[["ticket_id", "ticket_text"]].head(5).copy()
    examples["Cleaned text"] = cleaned.head(5)
    lemmatizer = WordNetLemmatizer()
    try:
        lemmatizer.lemmatize("tickets")
    except LookupError:
        if not nltk.download("wordnet", quiet=True):
            raise RuntimeError("WordNet download failed; run python -m nltk.downloader wordnet.")
    words = sorted(set(" ".join(cleaned).split()))
    differences = [{"Corpus word": word, "Porter stem": STEMMER.stem(word),
                    "WordNet noun lemma": lemmatizer.lemmatize(word)}
                   for word in words if STEMMER.stem(word) != lemmatizer.lemmatize(word)][:3]
    invalid = int((~cleaned.str.fullmatch(r"[a-z]+(?: [a-z]+)*")).sum())
    report = f"""# Text report

## Text Cleaning

Lowercase, remove URLs, mentions and hashtags, remove order references, then remove punctuation and digits and tokenize into words. Numeric/order hashtags are left intact until the next step so `order #ORD000123` is removed as one reference. `clean_text()` returns space-separated words; `preprocess()` additionally removes scikit-learn English stop words and applies Porter stemming.

{examples.to_markdown(index=False)}

Checked all {len(cleaned)} tickets: {invalid} cleaned rows contain characters outside lowercase words separated by spaces or are empty. Lightly cleaned, non-stemmed text is retained for sentence embeddings.

## Stemming and Lemmatization

These words occur in the actual cleaned corpus. WordNet's default noun lemmatization is used only for this comparison; it does not infer each word's grammatical role in context.

{pd.DataFrame(differences).to_markdown(index=False)}

Porter stemming is a small, deterministic way to group related word forms for bag-of-words ticket classification without a tagging model. Its stems need not be dictionary words; lemmatization seeks dictionary forms and can benefit from part-of-speech context. Neither technique understands a complaint's meaning by itself. Stop-word removal can discard negation, so this is a documented simplification for the lexical classifier; sentence embeddings retain the lightly cleaned wording.

Run `python -m src.text`. WordNet is downloaded once to the normal NLTK cache only for the report comparison; classification preprocessing does not need it.
"""
    update_report(report_path, report)


def main():
    tickets = pd.read_csv(ROOT / "data/raw/tickets.csv")
    cleaned = tickets.ticket_text.map(clean_text)
    write_cleaning_report(tickets, cleaned, ROOT / "docs/text_report.md")
    corpus = tickets.ticket_text.map(preprocess)
    _, _, summary = describe_text_matrices(corpus)
    write_vectorization_report(tickets, corpus, summary, ROOT / "docs/text_report.md")
    write_distribution_report(tickets, ROOT / "docs/text_report.md")
    train_indices, test_indices = split_tickets(tickets)
    tfidf_model = train_tfidf_classifier(corpus.loc[train_indices], tickets.loc[train_indices, "category"])
    predictions = tfidf_model.predict(corpus.loc[test_indices])
    tfidf_metrics = evaluate_tickets(tickets.loc[test_indices, "category"], predictions)
    joblib.dump(tfidf_model, ROOT / "models/ticket_tfidf_v1.pkl")
    write_tfidf_report(tickets, train_indices, test_indices, tfidf_metrics, ROOT / "docs/text_report.md")
    print(f"TF-IDF test macro-F1: {tfidf_metrics[2]:.6f}.")
    embeddings = encode_texts(cleaned)
    network, history = train_ticket_network(embeddings[train_indices], tickets.loc[train_indices, "category"])
    train_predictions = np.array(CATEGORIES)[network_probabilities(network, embeddings[train_indices]).argmax(axis=1)]
    test_predictions = np.array(CATEGORIES)[network_probabilities(network, embeddings[test_indices]).argmax(axis=1)]
    train_f1 = f1_score(tickets.loc[train_indices, "category"], train_predictions, average="macro")
    network_metrics = evaluate_tickets(tickets.loc[test_indices, "category"], test_predictions)
    torch.save({"state_dict": network.state_dict(),
                "architecture": {"input_dim": 384, "hidden_dim": 64, "dropout": 0.2, "classes": 6},
                "categories": CATEGORIES, "embedding_model": EMBEDDING_MODEL, "embedding_revision": EMBEDDING_REVISION,
                "epochs": int(history.Epoch.max()), "seed": 42, "learning_rate": 0.001,
                "training_loss": history.to_dict("records")}, ROOT / "models/ticket_mlp_v1.pt")
    load_ticket_network.cache_clear()
    write_network_report(embeddings, history, train_f1, network_metrics, ROOT / "docs/text_report.md")
    print(f"MLP test macro-F1: {network_metrics[2]:.6f} after {int(history.Epoch.max())} epochs.")
    print(f"Updated {ROOT / 'docs/text_report.md'}: cleaned {len(tickets)} tickets.")


if __name__ == "__main__":
    main()
