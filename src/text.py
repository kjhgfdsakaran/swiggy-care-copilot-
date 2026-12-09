"""Analyze and classify support tickets. Run python -m src.text."""

import re
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer

from src.data import update_report


ROOT = Path(__file__).resolve().parents[1]
STEMMER = PorterStemmer()
CATEGORIES = ["late_delivery", "wrong_or_missing_item", "payment_failure",
              "refund_status", "food_quality", "app_or_account"]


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
    print(f"Updated {ROOT / 'docs/text_report.md'}: cleaned {len(tickets)} tickets.")


if __name__ == "__main__":
    main()
