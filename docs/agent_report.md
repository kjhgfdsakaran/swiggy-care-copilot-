# Agent Report

## 1. Agent Architecture

I kept the agent single-loop and deterministic (`src/agent.py`): `run_agent(message, session)` validates the message, inspects ticket intent and order IDs, routes to one of four tools (`src/tools.py`) or memory recall (`src/memory.py`), builds a prompt from `prompts/system_prompt.md`, and gets an extractive reply from `mock_llm()` (`src/llm.py`).

## 2. Tool Definitions

- `get_order_details(order_id)`
- `check_delay_compensation(order_id)`
- `predict_refund_risk(order_id)`
- `search_policy(query)`

## 3. Agent Rule Table

Routing uses explicit rules in `run_agent()`:
- Missing or malformed `ORDxxxxxx` order references return an immediate validation message (`Expected ORD followed by 6 digits.`) without calling tools.
- Messages mentioning `remind`, `what did i`, `my name`, or `which order` trigger `session.recall(message)` plus saved customer facts (`[MEMORY]`).
- Messages with a valid order ID (or compensation/delay keywords referencing `session.facts['last_order_id']`) run `get_order_details()` and `check_delay_compensation()`, passing the P01 delay/compensation text to `build_prompt()`.
- General questions fall back to `search_policy(message)` (`retrieve(query, k=3)`).

## 4. Thought, Action and Observation Trace

Each tool or memory step appends `{thought, action, action_input, observation}` to `trace`, returned alongside `answer` so callers and `/ask` logs can inspect exact tool inputs and outputs.

## 5. Input Validation

Blank messages return `'Please provide a valid, non-empty message.'`, partial order IDs like `ORD00026` are rejected before lookup, and missing IDs like `ORD999999` return `'Order ORD999999 not found.'`.

## 6. Conversation Buffer

`Memory.buffer` keeps turn-by-turn `{'role', 'text'}` entries in chronological order.

## 7. Key-Facts Memory

`Memory._extract_facts()` uses regex to capture `customer_name` (`I am ...` / `My name is ...`), `customer_city` (`from ...`), and `last_order_id` (`ORD\d{6}`).

## 8. Vector Memory

User turns are embedded with `all-MiniLM-L6-v2` and stored in `Memory.vector_memory`; `session.recall(query, k=2)` ranks prior user turns (excluding the current turn) by cosine similarity.

## 9. Context Window Management

`Memory.history_for_prompt()` walks backwards through `buffer` and stops once adding the next turn would exceed `MAX_CONTEXT_TOKENS = 150` words.

## 10. Twelve-Turn Conversation Transcript

- **Turn 1**: Hi, I am Aarav from Pune.
  - **Answer**: P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- **Turn 2**: My order ORD000266 was very late.
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 3**: Will I get any compensation for it?
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 4**: Also what is the refund timeline for UPI?
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 5**: Can I use two promo codes next time?
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 6**: How do I change my registered mobile number?
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 7**: Do Gold members get free delivery?
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 8**: The app freezes on the cart page.
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 9**: What is the cancellation fee after the restaurant accepts?
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 10**: Is Cash on Delivery allowed for a 2500 rupee order?
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 11**: Remind me which order I complained about and what is my name?
  - **Answer**: Policy rule applies. [MEMORY]
- **Turn 12**: What did I ask earlier about changing my number?
  - **Answer**: Policy rule applies. [MEMORY]

## 11. Scenario Evaluation

| ID | Query | Answer | Delay | Comp | Status |
|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | Order ORD000266 delay is 104 min. Compensation of  | 104 | 100 | PASS |
| 2 | Order ORD000047 arrived late | Order ORD000047 delay is 58 min. Compensation of I | 58 | 50 | PASS |
| 3 | ORD000009 reached after a long wait | Order ORD000009 delay is 30 min. Compensation of I | 30 | 50 | PASS |
| 4 | ORD000001 was a bit late | Order ORD000001 delay is 29 min. Compensation of I | 29 | 0 | PASS |
| 5 | ORD000002 was fine, just checking the status | Order ORD000002 delay is 8 min. Compensation of IN | 8 | 0 | PASS |
| 6 | ORD999999 never reached me | Order ORD999999 not found. | 0 | 0 | PASS |
| 7 | Where is ORD00026? | Invalid order ID format. Expected ORD followed by  | 0 | 0 | PASS |
| 8 | How long does a card refund take? | P02 - Refund Timelines Approved refunds go back to | 0 | 0 | PASS |

## 12. Single Agent vs Multi-Agent

With four deterministic tools and 12 short policies, a single rule-based agent keeps latency low and avoids inter-agent handoff bugs. Splitting into separate logistics, fraud, and policy agents would only pay off if tool count or stateful escalation workflows grew significantly.

## 13. Known Limitations

- Because `build_prompt()` places `[MEMORY]` lines ahead of policy chunks once history exists, `mock_llm()` picks the first `[MEMORY]` block and returns `Policy rule applies. [MEMORY]` on multi-turn follow-ups (Turns 2–12 above) instead of synthesizing an answer from both memory and the retrieved policy chunk.
- `get_order_details()` and `predict_refund_risk()` read `data/processed/orders_clean.csv` on call, and routing relies on keyword matching rather than an intent parser.
