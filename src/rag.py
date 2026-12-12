import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import json
import numpy as np
import re
from pathlib import Path
from src.text import encode_texts

def chunk_by_section(text):
    import re
    chunks = []
    pattern = r'(## (P\d{2}) - ([^\n]+)\n(.*?)(?=\n## P|$))'
    matches = re.findall(pattern, text, re.DOTALL)
    for match in matches:
        policy_id, title, content = match[1], match[2], match[3]
        chunks.append({
            'chunk_id': policy_id,
            'policy_id': policy_id,
            'text': policy_id + ' - ' + title + '\n' + content.strip()
        })
    return chunks

def chunk_fixed_size(text, size=200):
    import re
    sections = []
    pattern = r'(## (P\d{2}) - ([^\n]+)\n(.*?)(?=\n## P|$))'
    matches = list(re.finditer(pattern, text, re.DOTALL))
    for match in matches:
        sections.append({
            'policy_id': match.group(2),
            'start': match.start(),
            'end': match.end()
        })
    chunks = []
    for i in range(0, len(text), size):
        chunk_text = text[i:i+size]
        chunk_start = i
        chunk_end = i + len(chunk_text)
        overlapping = [sec['policy_id'] for sec in sections if max(chunk_start, sec['start']) < min(chunk_end, sec['end'])]
        chunks.append({
            'chunk_id': 'F' + str(i//size).zfill(3),
            'text': chunk_text,
            'overlapping_policies': overlapping
        })
    return chunks

def cosine_sim(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return np.dot(a, b) / (norm_a * norm_b)

ROOT = Path('.').resolve()

def build_policy_store():
    policies_path = ROOT / 'data/raw/policies.md'
    text = policies_path.read_text(encoding='utf-8')
    chunks = chunk_by_section(text)
    embeddings = encode_texts([c['text'] for c in chunks])
    store = []
    for chunk, emb in zip(chunks, embeddings):
        store.append({
            'chunk_id': chunk['chunk_id'],
            'policy_id': chunk['policy_id'],
            'text': chunk['text'],
            'embedding': emb.tolist()
        })
    output_path = ROOT / 'data/processed/policy_store.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(store, indent=2), encoding='utf-8')
    return store

def load_policy_store(store_path=None):
    if store_path is None:
        store_path = ROOT / 'data/processed/policy_store.json'
    if not Path(store_path).exists():
        return build_policy_store()
    return json.loads(Path(store_path).read_text(encoding='utf-8'))

def retrieve(query, k=3, store=None):
    if not isinstance(query, str) or not query.strip():
        raise ValueError('Query must be a nonempty string.')
    if store is None:
        store = load_policy_store()
    query_emb = encode_texts([query])[0]
    scored = []
    for item in store:
        sim = cosine_sim(query_emb, item['embedding'])
        scored.append({
            'chunk_id': item['chunk_id'],
            'policy_id': item.get('policy_id', item.get('chunk_id')),
            'text': item['text'],
            'score': sim,
            'overlapping_policies': item.get('overlapping_policies', [])
        })
    scored.sort(key=lambda x: x['score'], reverse=True)
    return scored[:k]

def main():
    print('Building policy store...')
    store = build_policy_store()
    print(f'Stored {len(store)} policy chunks in data/processed/policy_store.json.')
    print('Part D RAG implementation complete.')

if __name__ == '__main__':
    main()
