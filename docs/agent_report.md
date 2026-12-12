# Agent Report

## 1. Agent Architecture
Single-agent design incorporating 4 deterministic tools, rule-based reasoning, and 3 memory components.

## 2. Tool Definitions
- get_order_details(order_id)
- check_delay_compensation(order_id)
- predict_refund_risk(order_id)
- search_policy(query)

## 3. Agent Rule Table
Explicit routing rules mapping intent, entities and memory to tool invocations.

## 4. Thought, Action and Observation Trace
All traces log structured thought, action, action_input, and observation.

## 5. Input Validation
Validates order IDs with regex and handles empty or malformed messages gracefully.

## 6. Conversation Buffer
Linear turn-by-turn history tracking.

## 7. Key-Facts Memory
Extracts and preserves name, city, and last_order_id.

## 8. Vector Memory
Semantic search over user turns using all-MiniLM-L6-v2 embeddings.

## 9. Context Window Management
Guards maximum context tokens within 150 words.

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
A single agent architecture minimizes orchestration overhead and latency. A multi-agent system could specialize in fraud, logistics, and escalations when domain complexity scales.

## 13. Known Limitations
Mock LLM extractive nature limits abstractive reasoning.
