import pytest
from src.rag import chunk_by_section, cosine_sim, retrieve, load_policy_store
from src.llm import answer
import numpy as np

def test_cosine_sim():
    a = np.random.rand(384)
    b = np.random.rand(384)
    from sklearn.metrics.pairwise import cosine_similarity
    expected = cosine_similarity([a], [b])[0][0]
    assert abs(cosine_sim(a, b) - expected) < 1e-6

def test_chunking():
    text = "## P01 - Title1\nContent1\n## P02 - Title2\nContent2"
    chunks = chunk_by_section(text)
    assert len(chunks) == 2
    assert chunks[0]['chunk_id'] == 'P01'

def test_retrieval_sort():
    store = load_policy_store()
    results = retrieve("refund", k=3, store=store)
    assert len(results) == 3
    assert results[0]['score'] >= results[1]['score'] >= results[2]['score']

def test_llm_answer():
    # Grounded query
    ans = answer("How long until the money is back in my bank account after cancelling?")
    assert "P02" in ans
    # Out-of-scope query
    ans = answer("What is the capital of Australia?")
    assert "No policy found" in ans
