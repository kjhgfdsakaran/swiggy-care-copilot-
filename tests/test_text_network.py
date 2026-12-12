from pathlib import Path

import numpy as np
import joblib
import pandas as pd
import pytest
import torch

from src import text


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def network_data():
    tickets = pd.read_csv(ROOT / 'data/raw/tickets.csv')
    train_indices, test_indices = text.split_tickets(tickets)
    embeddings = text.encode_texts(tickets.ticket_text.map(text.clean_text))
    return tickets, train_indices, test_indices, embeddings


def test_embedding_shape_normalization_and_loader_cache(network_data):
    _, _, _, embeddings = network_data
    assert embeddings.shape == (900, 384)
    assert np.isfinite(embeddings).all()
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-6)
    assert text.load_embedding_model() is text.load_embedding_model()
    assert str(text.load_embedding_model().device) == 'cpu'


def test_network_training_split_architecture_and_checkpoint(network_data, monkeypatch):
    tickets, train_indices, test_indices, embeddings = network_data
    real_forward = torch.nn.Sequential.forward
    observed_rows = []

    def checked_forward(model, inputs):
        if model.training:
            np.testing.assert_array_equal(inputs.detach().numpy(), embeddings[train_indices])
            observed_rows.append(len(inputs))
        return real_forward(model, inputs)

    monkeypatch.setattr(torch.nn.Sequential, 'forward', checked_forward)
    model, history = text.train_ticket_network(embeddings[train_indices], tickets.loc[train_indices, 'category'])
    assert observed_rows == [720] * 100
    assert history.Epoch.tolist() == list(range(10, 101, 10))
    assert np.isfinite(history['Training loss']).all()
    assert isinstance(model[1], torch.nn.ReLU) and model[2].p == 0.2
    assert model[0].in_features == 384 and model[0].out_features == 64 and model[3].out_features == 6
    loaded, checkpoint = text.load_ticket_network()
    assert checkpoint['epochs'] == 100 and checkpoint['categories'] == text.CATEGORIES
    assert checkpoint['embedding_revision'] == text.EMBEDDING_REVISION
    np.testing.assert_allclose(pd.DataFrame(checkpoint['training_loss'])['Training loss'], history['Training loss'], atol=1e-6)
    for trained, saved in zip(model.parameters(), loaded.parameters()):
        torch.testing.assert_close(trained, saved)
    probabilities = text.network_probabilities(loaded, embeddings[test_indices])
    assert probabilities.shape == (180, 6)
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    predicted = np.array(checkpoint['categories'])[probabilities.argmax(axis=1)]
    _, matrix, _ = text.evaluate_tickets(tickets.loc[test_indices, 'category'], predicted)
    assert matrix.shape == (6, 6) and matrix.sum(axis=1).eq(30).all()


def test_network_evaluation_disables_dropout_and_gradients(monkeypatch):
    model = text.build_ticket_network()
    real_forward = model.forward

    def checked_forward(inputs):
        assert not model.training
        assert not torch.is_grad_enabled()
        return real_forward(inputs)

    monkeypatch.setattr(model, 'forward', checked_forward)
    probabilities = text.network_probabilities(model, np.zeros((2, 384), dtype=np.float32))
    assert probabilities.shape == (2, 6)


def test_comparison_and_error_analysis_use_actual_test_predictions(network_data, tmp_path):
    tickets, _, test_indices, embeddings = network_data
    tfidf = joblib.load(ROOT / 'models/ticket_tfidf_v1.pkl')
    network, checkpoint = text.load_ticket_network()
    predictions = {
        'TF-IDF Logistic Regression': tfidf.predict(tickets.loc[test_indices].ticket_text.map(text.preprocess)),
        'Sentence Embeddings MLP': np.array(checkpoint['categories'])[
            text.network_probabilities(network, embeddings[test_indices]).argmax(axis=1)],
    }
    comparison, selected, errors = text.compare_ticket_classifiers(tickets, test_indices, predictions)
    assert selected == comparison['Macro-F1'].idxmax()
    assert errors['Ticket ID'].is_unique and len(errors) == 5
    for _, error in errors.iterrows():
        row = tickets[tickets.ticket_id == error['Ticket ID']].iloc[0]
        position = list(test_indices).index(row.name)
        assert error['Predicted category'] == predictions[error.Classifier][position]
        assert error['Predicted category'] != row.category == error['Actual category']
        assert error['Original text'] == row.ticket_text
    path = tmp_path / 'report.md'
    note = '# Text report\n\n## Notes\n\nKeep this.\n'
    path.write_text(note, encoding='utf-8')
    text.write_comparison_report(comparison, selected, errors, predictions, tickets.loc[test_indices].category, path)
    first = path.read_text(encoding='utf-8')
    text.write_comparison_report(comparison, selected, errors, predictions, tickets.loc[test_indices].category, path)
    assert path.read_text(encoding='utf-8') == first and first.startswith(note)


def test_mlp_routing_uses_saved_label_mapping_and_eval_probabilities(network_data, monkeypatch):
    _, _, test_indices, embeddings = network_data
    network, checkpoint = text.load_ticket_network()
    sample = embeddings[test_indices[:1]]
    expected = text.network_probabilities(network, sample)[0]
    monkeypatch.setattr(text, 'load_routing_classifier', lambda: ('Sentence Embeddings MLP', network, checkpoint['categories']))
    monkeypatch.setattr(text, 'encode_texts', lambda texts: sample)
    category, confidence = text.classify_ticket('a valid complaint about delivery')
    assert category == checkpoint['categories'][expected.argmax()]
    assert confidence == pytest.approx(float(expected.max()))
