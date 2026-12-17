# Part D: LLM Support Assistant

## 1. Overview

Developed a local customer support assistant for the Zomato Order Intelligence Platform.

The system combines ticket classification, hybrid policy retrieval, grounded answer generation, safety guardrails and experimental LLM-based evaluation.

## 2. Ticket Triage

- Dataset: 600 support tickets.
- Categories: Account, delivery delay, food quality, payment failure, refund and wrong item.
- Model: TF-IDF + Logistic Regression.
- Train/test split: 75% / 25%.
- Test samples: 150.
- Accuracy: 1.0000.
- Invalid prediction rate: 0.0000.
- Per-class precision, recall and F1-score: 1.00.

Limitation: The dataset is synthetic, so performance may not generalise to real customer support tickets.

## 3. Hybrid RAG Retrieval

Implemented a hybrid retrieval pipeline using:

- Dense embeddings: all-MiniLM-L6-v2.
- Vector database: ChromaDB.
- Keyword retrieval: BM25.
- Fusion: Reciprocal Rank Fusion (RRF), k=60.
- Reranking: cross-encoder/ms-marco-MiniLM-L-6-v2.
- Final retrieval: Top 3 documents.

### Retrieval Evaluation

- Golden questions: 16.
- Hit@3: 0.8750.
- Mean Reciprocal Rank (MRR): 0.8438.
- Successful retrievals: 14/16.
- Failed retrievals: 2/16.

Failure cases involved missing-item refund policy retrieval and delivery partner call-related policy retrieval.

## 4. Grounded Answer Generation

Implemented a policy-based answer generator that:

- Uses retrieved policy documents.
- Includes policy references in answers.
- Applies relevance checks before answering.
- Refuses unsupported questions.
- Avoids generating unsupported policy claims.

Current implementation uses template-based generation rather than a generative LLM.

## 5. Safety Guardrails

### Input Guardrails

Implemented checks for:

- Empty inputs.
- Excessively long inputs.
- Prompt injection attempts.
- Harmful requests.

### Output Guardrails

Implemented checks for:

- Sensitive information patterns.
- Unsafe instructions.
- Unsupported refund or compensation promises.
- Empty responses.

These checks use rule-based pattern matching and are not a complete security solution.

## 6. LLM Judge Evaluation

Used the local `google/flan-t5-small` model to evaluate answers using:

- Relevance.
- Correctness.
- Policy grounding.

Three sample test cases were evaluated.

The model produced identical scores across different answers in the observed evaluation runs, including an answer contradicting the policy.

This indicates poor score discrimination in the current setup.

The LLM judge results are therefore considered experimental and not reliable enough for automated quality decisions.

## 7. Human vs LLM Judge Comparison

Human-reviewed reference scores were compared against LLM judge scores.

| Criterion   | Human Average | LLM Average | Exact Agreement |
| ----------- | ------------: | ----------: | --------------: |
| Relevance   |          5.00 |        1.00 |           0.00% |
| Correctness |          3.67 |        1.00 |          33.33% |
| Grounding   |          3.67 |        1.00 |          33.33% |

Only three test cases were evaluated. These results are preliminary and cannot establish general evaluation reliability.

## 8. Key Limitations

1. Ticket classification was evaluated on synthetic data.
2. Hybrid retrieval failed on two golden questions.
3. Answer generation is template-based, not a fully generative LLM.
4. The local LLM judge has poor score discrimination.
5. Guardrails are rule-based and may have false positives or false negatives.
6. Human-vs-LLM comparison uses only three reviewed examples.

## 9. Conclusion

Part D implements the main customer support pipeline, including ticket triage, hybrid retrieval, policy-grounded responses, input/output safety checks and experimental answer evaluation.

The evaluation results and limitations are documented transparently. Further improvements require more realistic test data, better retrieval coverage, a stronger local language model and a larger human-reviewed evaluation set.
