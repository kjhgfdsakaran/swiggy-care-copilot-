import re
from pathlib import Path
from src.rag import retrieve

MIN_SCORE = 0.21

def build_prompt(query, chunks, history=None):
    system_prompt_path = Path(__file__).resolve().parents[1] / 'prompts/system_prompt.md'
    template = system_prompt_path.read_text(encoding='utf-8')
    
    context_lines = []
    if history:
        for turn in history:
            role = turn.get('role', 'user')
            text = turn.get('text', '')
            context_lines.append(f'[MEMORY] {role.upper()}: {text}')
            
    for chunk in chunks:
        policy_id = chunk.get('policy_id', chunk.get('chunk_id', 'P00'))
        text = chunk.get('text', '')
        context_lines.append(f'[{policy_id}]\n{text}')
        
    context_str = '\n\n'.join(context_lines)
    if not context_str.strip():
        context_str = 'Insufficient context.'
        
    prompt = template.replace('{context}', context_str)
    prompt += f'\n\nQuery: {query}\nAnswer:'
    return prompt

def mock_llm(prompt):
    sections = re.split(r'# (Goal|Context|Constraint|Format|Example)', prompt)
    context_content = ''
    for i in range(len(sections)):
        if sections[i] == 'Context':
            context_content = sections[i+1]
            break
            
    if 'Insufficient context.' in context_content or not context_content.strip():
        return 'No policy found for this question.'
    
    match = re.search(r'\[(P\d{2}|MEMORY)\]', context_content)
    if not match:
        return 'No policy found for this question.'
    
    tag = match.group(0)
    tag_pos = context_content.find(tag)
    sub = context_content[tag_pos:]
    next_tag_match = re.search(r'\n\[(P\d{2}|MEMORY)\]', sub[len(tag):])
    if next_tag_match:
        chunk_content = sub[:len(tag) + next_tag_match.start()].strip()
    else:
        chunk_content = sub.strip()
        
    lines = [line.strip() for line in chunk_content.split('\n') if line.strip() and not line.strip().startswith('[')]
    body = ' '.join(lines).strip()
    if not body:
        body = 'Policy rule applies.'
        
    words = body.split()
    if len(words) > 50:
        body = ' '.join(words[:50]) + '...'
        
    return f'{body} {tag}'

def answer(query, history=None):
    if not isinstance(query, str) or not query.strip():
        raise ValueError('Query must be a nonempty string.')
    retrieved = retrieve(query, k=3)
    if not retrieved or retrieved[0]['score'] < MIN_SCORE:
        return 'No policy found for this question.'
    prompt = build_prompt(query, retrieved, history=history)
    return mock_llm(prompt)