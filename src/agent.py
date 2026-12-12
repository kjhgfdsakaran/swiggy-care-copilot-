import re
from src.text import classify_ticket
from src.tools import get_order_details, check_delay_compensation, predict_refund_risk, search_policy
from src.memory import Memory
from src.llm import build_prompt, mock_llm

def run_agent(message, session):
  trace = []
  if not message or not message.strip():
    return {'answer': 'Please provide a valid, non-empty message.', 'trace': trace}
  v_match = re.search(r'ORD\d{6}', message, re.I)
  m_match = re.search(r'ORD\d+', message, re.I)
  if m_match and not v_match:
    return {'answer': 'Invalid order ID format. Expected ORD followed by 6 digits.', 'trace': trace}
  order_id = v_match.group(0).upper() if v_match else None
  is_comp = any(w in message.lower() for w in ['compensation', 'refund', 'late', 'delay', 'reached', 'delivered'])
  if not order_id and is_comp:
    order_id = session.facts.get('last_order_id')
  ticket = classify_ticket(message)
  chunks = []
  is_mem = any(w in message.lower() for w in ['remind', 'what did i', 'my name', 'which order'])
  if (v_match or (order_id and is_comp)) and not is_mem:
    trace.append({'thought': f'Processing order {order_id}', 'action': 'get_order_details', 'action_input': order_id, 'observation': None})
    details = get_order_details(order_id)
    trace[-1]['observation'] = details
    if 'error' in details:
      return {'answer': f'Order {order_id} not found.', 'trace': trace}
    trace.append({'thought': 'Checking compensation', 'action': 'check_delay_compensation', 'action_input': order_id, 'observation': None})
    comp = check_delay_compensation(order_id)
    trace[-1]['observation'] = comp
    chunks.append({'policy_id': 'P01', 'text': f"Order {order_id} delay is {comp['delay_min']} min. Compensation of INR {comp['compensation_inr']} issued."})
  elif is_mem:
    recalled = session.recall(message)
    name, oid = session.facts.get('customer_name'), session.facts.get('last_order_id')
    txt = f"Customer name: {name or 'Unknown'}. Order: {oid or 'None'}Li"
    if recalled: txt += " Recalled: " + recalled[0]['text']
    chunks.append({'policy_id': 'MEMORY', 'text': txt})
    trace.append({'thought': 'Recalling memory', 'action': 'memory_recall', 'action_input': message, 'observation': recalled})
  else:
    trace.append({'thought': 'Searching policy', 'action': 'search_policy', 'action_input': message, 'observation': None})
    policy_res = search_policy(message)
    trace[-1]['observation'] = policy_res
    chunks.extend(policy_res)
  prompt = build_prompt(message, chunks, history=session.history_for_prompt())
  ans = mock_llm(prompt)
  session.add_turn('user', message)
  session.add_turn('ai', ans)
  return {'answer': ans, 'trace': trace}
