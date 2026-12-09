"""Analyze and classify support tickets. Run python -m src.text."""

import re
from pathlib import Path

import nltk
import pandas as pd
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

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
    print(f"Updated {ROOT / 'docs/text_report.md'}: cleaned {len(tickets)} tickets.")


if __name__ == "__main__":
    main()
