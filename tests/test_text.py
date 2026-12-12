from pathlib import Path

import numpy as np
import joblib
import pandas as pd
import pytest

from src import text


ROOT = Path(__file__).resolve().parents[1]


def test_clean_text_removes_noise_and_order_references():
    assert text.clean_text('Hi @care! Order #ORD000123 is LATE!!! #help https://example.com/123') == 'hi is late'
    assert text.clean_text('order ORD000123 order #123456 www.example.com @agent #food') == ''
    with pytest.raises(ValueError, match="string"):
        text.clean_text(None)
    assert text.preprocess('The deliveries are delayed') == 'deliveri delay'


def test_all_900_tickets_are_cleaned_and_report_is_preserved(tmp_path):
    tickets = pd.read_csv(ROOT / "data/raw/tickets.csv")
    cleaned = tickets.ticket_text.map(text.clean_text)
    assert len(cleaned) == 900 and cleaned.str.fullmatch(r'[a-z]+(?: [a-z]+)*').all()
    assert not cleaned.str.contains(r'https?://|www\.|@|#|\bord\d+\b').any()
    path = tmp_path / "text_report.md"
    note = '# Text report\n\n## Notes\n\nKeep this note.\n'
    path.write_text(note, encoding='utf-8')
    text.write_cleaning_report(tickets, cleaned, path)
    first = path.read_text(encoding='utf-8')
    text.write_cleaning_report(tickets, cleaned, path)
    assert first == path.read_text(encoding='utf-8') and first.startswith(note)


def test_manual_tfidf_exact_formula_and_empty_documents():
    corpus = ['a a b', 'a c', '']
    assert text.tfidf_manual(corpus, 0, 'a') == pytest.approx(2 / 3 * np.log(3 / 2))
    assert text.tfidf_manual(corpus, 0, 'b') == pytest.approx(1 / 3 * np.log(3))
    assert text.tfidf_manual(corpus, 2, 'a') == 0
    assert text.tfidf_manual(corpus, 0, 'absent') == 0
    with pytest.raises(ValueError, match='doc_index'):
        text.tfidf_manual(corpus, 3, 'a')


def test_sparse_matrix_statistics_and_vectorization_report(tmp_path):
    tickets = pd.read_csv(ROOT / 'data/raw/tickets.csv')
    corpus = tickets.ticket_text.map(text.preprocess)
    bow, tfidf, summary = text.describe_text_matrices(corpus)
    for name, matrix in [('Bag of Words', bow), ('TF-IDF', tfidf)]:
        total = matrix.shape[0] * matrix.shape[1]
        assert matrix.shape[0] == 900
        assert summary.loc[name, 'Vocabulary'] == matrix.shape[1]
        assert summary.loc[name, 'Zero cells'] == total - matrix.nnz
        assert summary.loc[name, 'Zero cells (%)'] == pytest.approx(100 * (total - matrix.nnz) / total)
    path = tmp_path / 'report.md'
    text.write_vectorization_report(tickets, corpus, summary, path)
    first = path.read_text(encoding='utf-8')
    text.write_vectorization_report(tickets, corpus, summary, path)
    assert path.read_text(encoding='utf-8') == first


def test_actual_six_class_distribution():
    tickets = pd.read_csv(ROOT / 'data/raw/tickets.csv')
    counts = text.class_distribution(tickets)
    assert counts.index.tolist() == text.CATEGORIES
    assert counts.Tickets.tolist() == [150] * 6
    assert counts.Tickets.sum() == len(tickets) == 900
    assert counts.Percentage.sum() == pytest.approx(100)
    assert counts.Percentage.tolist() == pytest.approx([100 / 6] * 6)


@pytest.fixture(scope='module')
def ticket_split():
    tickets = pd.read_csv(ROOT / 'data/raw/tickets.csv')
    train_indices, test_indices = text.split_tickets(tickets)
    return tickets, train_indices, test_indices


def test_shared_ticket_split_and_training_only_tfidf(ticket_split, monkeypatch):
    tickets, train_indices, test_indices = ticket_split
    assert len(train_indices) == 720 and len(test_indices) == 180
    assert set(train_indices).isdisjoint(test_indices)
    assert set(train_indices) | set(test_indices) == set(tickets.index)
    assert tickets.loc[test_indices].category.value_counts().tolist() == [30] * 6
    for first, second in zip(text.split_tickets(tickets), [train_indices, test_indices]):
        np.testing.assert_array_equal(first, second)
    corpus = tickets.ticket_text.map(text.preprocess)
    real_fit = text.TfidfVectorizer.fit_transform

    def checked_fit(vectorizer, documents, y=None):
        pd.testing.assert_series_equal(documents, corpus.loc[train_indices])
        return real_fit(vectorizer, documents, y)

    monkeypatch.setattr(text.TfidfVectorizer, 'fit_transform', checked_fit)
    model = text.train_tfidf_classifier(corpus.loc[train_indices], tickets.loc[train_indices, 'category'])
    predictions = model.predict(corpus.loc[test_indices])
    per_class, matrix, score = text.evaluate_tickets(tickets.loc[test_indices, 'category'], predictions)
    assert score >= 0.85
    assert matrix.shape == (6, 6) and matrix.sum(axis=1).eq(30).all()
    assert per_class.index.tolist() == text.CATEGORIES
    assert model.named_steps['classifier'].n_iter_.max() < 2000
    saved = joblib.load(ROOT / 'models/ticket_tfidf_v1.pkl')
    np.testing.assert_array_equal(saved.predict(corpus.loc[test_indices]), predictions)


def test_routing_example_and_cached_saved_classifier():
    category, confidence = text.classify_ticket('my order has not arrived and it is late')
    assert category == 'late_delivery'
    assert isinstance(category, str) and isinstance(confidence, float) and 0 <= confidence <= 1
    assert text.load_routing_classifier() is text.load_routing_classifier()


@pytest.mark.parametrize('value', [None, 123, '', '   ', 'https://example.com #help @support 123', 'the and'])
def test_routing_rejects_invalid_or_empty_input(value):
    with pytest.raises(ValueError):
        text.classify_ticket(value)
