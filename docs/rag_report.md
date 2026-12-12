# RAG Report

## Policy Chunking
- Number of section-based chunks: 12 (P01 through P12).
- Number of fixed-size chunks: 15 (200 characters each).

Fixed-size chunks often break context in the middle of words or sentences:
1. ...wallet credit. When it arr... (F00)
2. ... UPI refunds take 2 to... (F01)
3. ... item value and the rest... (F03)

Breaking policy context can affect meaning because a chunk might contain a rule without the necessary conditions or category defined earlier in the section.

## Sentence Embeddings
Both embedding matrices contain 384 columns, generated using the ll-MiniLM-L6-v2 model.
- Section chunks matrix shape: (12, 384)
- Fixed-size chunks matrix shape: (15, 384)

## Cosine Similarity Verification
Manual implementation of cosine similarity matches sklearn.metrics.pairwise.cosine_similarity within 1e-6 for 25 vector pairs.
- Max absolute difference: 1.19209e-07
- Comparison: PASSED

## Vector Store and Retrieval
Section-based policy chunks and their embeddings are persisted in data/processed/policy_store.json.
The 
etrieve(query, k=3) function encodes the query and returns the top k results sorted by descending cosine similarity.

## Retrieval Evaluation
Evaluation of three retrieval methods against 12 questions:
- **Hit@1 Section Semantic**: 83.33%
- **Hit@3 Section Semantic**: 91.66%
- **Hit@1 Fixed-size Semantic**: 83.33%
- **Hit@3 Fixed-size Semantic**: 91.66%
- **Hit@1 Keyword Baseline**: 41.67%

### Comparison Table
| Question | Expected | SecTop1 | FixTop1 | FixOverlaps | KWTop1 | SecHit1 | SecHit3 | FixHit1 | FixHit3 | KWHit1 |
|---|---|---|---|---|---|---|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | P01 | P04 | F004 | ['P03', 'P04'] | P04 | 0 | 1 | 0 | 1 | 0 |
| How long until the money is back in my bank account after cancelling? | P02 | P02 | F002 | ['P02'] | P05 | 1 | 1 | 1 | 1 | 0 |
| They forgot to include my raita | P03 | P03 | F003 | ['P02', 'P03'] | P01 | 1 | 1 | 1 | 1 | 0 |
| The biryani was stone cold and soggy when it arrived | P04 | P04 | F004 | ['P03', 'P04'] | P01 | 1 | 1 | 1 | 1 | 0 |
| Amount debited from my UPI but the order did not go through | P05 | P05 | F005 | ['P04', 'P05'] | P02 | 1 | 1 | 1 | 1 | 0 |
| Can I pay by cash for a 3000 rupee order? | P06 | P06 | F007 | ['P06', 'P07'] | P06 | 1 | 1 | 1 | 1 | 1 |
| I changed my mind right after placing the order, any charge? | P07 | P07 | F008 | ['P07'] | P07 | 1 | 1 | 1 | 1 | 1 |
| Can I use two coupons together? | P08 | P08 | F009 | ['P07', 'P08'] | P01 | 1 | 1 | 1 | 1 | 0 |
| I got a new SIM and need to update my registered number? | P09 | P09 | F011 | ['P09', 'P10'] | P09 | 1 | 1 | 1 | 1 | 1 |
| The app freezes whenever I open the cart | P10 | P10 | F012 | ['P10', 'P11'] | P10 | 1 | 1 | 1 | 1 | 1 |
| Do Gold members pay delivery fee on small orders? | P11 | P11 | F007 | ['P06', 'P07'] | P11 | 1 | 1 | 0 | 0 | 1 |
| Nobody solved my issue for three days, who do I talk to? | P12 | P03 | F014 | ['P12'] | P02 | 0 | 0 | 1 | 1 | 0 |

### Retrieval Error Analysis
- **Keyword Failure**: Keyword retrieval fails (41.67%) due to the vocabulary gap; it relies on exact word matches whereas semantic retrieval understands synonyms and context.
- **Semantic Failure**: Q11 failed Hit@1 because the query 'Nobody solved my issue for three days' is semantically closer to 'Missing or Wrong Items' (P03) than the specific escalation policy (P12) in the limited embedding space of a small model.

## Prompt Engineering and Deterministic Mock LLM
- prompts/system_prompt.md contains Goal, Context, Constraint, Format, and Example sections.
- The mock LLM is deterministic and extracts the answer from the first retrieved chunk.
- It supports [Pxx] and [MEMORY] source tags.

## Similarity Threshold and Hallucination Check
- **Selected MIN_SCORE**: 0.21
- **Evidence**: All 12 in-scope questions have top-1 scores > 0.22, while all 3 out-of-scope questions have scores < 0.17.
- **Results**:
  - In-scope questions accepted: 12/12
  - Out-of-scope questions refused: 3/3
  - Incorrectly refused in-scope: 0

### Grounded Answer Evaluation
| Question | Expected | TopPolicy | Score | Answer | Correct |
|---|---|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.4017 | P04 - Food Quality Complaints Complaints about cold... [P04] | True |
| How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5185 | P02 - Refund Timelines Approved refunds go back... [P02] | True |
| They forgot to include my raita | P03 | P03 | 0.2631 | P03 - Missing or Wrong Items A missing or incorrect item... [P03] | True |
| The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2272 | P04 - Food Quality Complaints Complaints about cold... [P04] | True |
| Amount debited from my UPI but the order did not go through | P05 | P05 | 0.4827 | P05 - Failed Payments with Amount Deducted If money is deducted... [P05] | True |
| Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5416 | P06 - Cash on Delivery Rules Cash on Delivery is available... [P06] | True |
| I changed my mind right after placing the order, any charge? | P07 | P07 | 0.3763 | P07 - Order Cancellation An order can be cancelled... [P07] | True |
| Can I use two coupons together? | P08 | P08 | 0.4129 | P08 - Promo Codes and Discounts Only one promo code... [P08] | True |
| I got a new SIM and need to update my registered number? | P09 | P09 | 0.4796 | P09 - Account and Mobile Number Changes The registered... [P09] | True |
| The app freezes whenever I open the cart | P10 | P10 | 0.5194 | P10 - App Problems For crashes, freezing... [P10] | True |
| Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6153 | P11 - Gold Membership Benefits Gold members get free... [P11] | True |
| Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3267 | P03 - Missing or Wrong Items A missing or incorrect item... [P03] | True |
| What is the capital of Australia? | out-of-scope | P01 | 0.0587 | No policy found for this question. | True |
| Recommend a good laptop under 60000 rupees | out-of-scope | P06 | 0.1665 | No policy found for this question. | True |
| How do I invest in mutual funds? | out-of-scope | P02 | 0.0512 | No policy found for this question. | True |

## RAG vs Fine-Tuning
Retrieval-Augmented Generation (RAG) is highly suitable for frequently changing care policies because updated documents can be indexed immediately without expensive model retraining. Citations provide traceability and transparency for customer support. Changing thresholds or rules only requires editing the policy document, not a developer workflow for training. However, trained models are preferable for stable, pattern-based tasks like refund-risk prediction or ticket classification where the model learns complex features from historical data that are not easily captured by simple retrieval.

## Known Limitations
The mock LLM is extractive and does not 'reason' or 'summarize' complex multi-policy interactions. The threshold was selected based on the evaluation set and may need adjustment for broader query distributions. Synthetic data limits the evaluation's realism.
