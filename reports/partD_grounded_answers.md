# Part D – Grounded Answer Generation

## 1. Objective

The objective is to generate customer support answers using retrieved Zomato help-center policies while avoiding unsupported or fabricated information.

## 2. Architecture

The grounded answer generation pipeline integrates:

1. Hybrid Retriever
2. Dense semantic retrieval
3. BM25 keyword retrieval
4. Reciprocal Rank Fusion
5. Cross-encoder reranking
6. Relevance validation
7. Policy-based answer generation

The answer generator uses the retrieved policy documents as its source of information.

## 3. Answer Generation Strategy

The system follows a retrieval-based response strategy.

- Retrieves relevant policy documents.
- Checks the reranker score against a relevance threshold.
- Checks meaningful keyword overlap.
- Selects the highest-ranked relevant policy.
- Generates an answer using the selected policy text.
- Includes the policy document ID as a source.
- Returns a fixed refusal response if no relevant policy is found.

The system does not generate unsupported policy claims.

## 4. Integration Testing

Five questions were tested using the actual Hybrid Retriever and Answer Generator.

| Test Case               | Expected Behaviour              | Result  |
| ----------------------- | ------------------------------- | ------- |
| Cancellation refund     | Provide refund policy           | Passed  |
| UPI payment failure     | Provide payment reversal policy | Passed  |
| Multiple promo codes    | Provide promotion policy        | Passed  |
| Rider not reachable     | Avoid unsupported answer        | Refused |
| Unrelated movie tickets | Refuse unrelated question       | Passed  |

## 5. Sample Grounded Answers

### Cancellation Refund

**Policy:** ZPOL-RF-02

An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.

### Payment Failure

**Policy:** ZPOL-PY-01

When money is debited but the order is not placed, the amount is automatically reversed within 3 working days.

### Multiple Promo Codes

**Policy:** ZPOL-PR-01

Only one promo code can be applied to an order; stacking codes is not allowed.

## 6. Refusal Behaviour

The system refuses to answer when no sufficiently relevant policy is retrieved.

Example refusal:

"I'm sorry, I couldn't find a sufficiently relevant policy to answer your question. Please contact customer support for assistance."

The unrelated movie-ticket question was correctly refused.

## 7. Limitations

- The answer generation currently uses policy-based templates rather than a generative LLM.
- The rider-unreachable test did not retrieve the expected policy.
- The relevance threshold and keyword overlap rules require further evaluation.
- More paraphrased test questions are needed.

## 8. Generated Components

- `app/answer_generator.py`
- `app/test_answer_generator.py`
- `scripts/partD_hybrid_retrieval.py`

## 9. Conclusion

The grounded answer generation component successfully integrates with the hybrid retrieval system.

It provides policy-based answers with source IDs and refuses unsupported or unrelated questions. Further improvements are required for difficult paraphrased queries and broader retrieval coverage.
