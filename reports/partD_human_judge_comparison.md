# Part D: Human vs LLM Judge Comparison

## Evaluation setup

- Human-reviewed test cases: 3
- LLM judge: google/flan-t5-small
- Scoring range: 1 to 5
- Criteria: relevance, correctness, grounding

## Comparison results

| Criterion | Human Average | LLM Average | Exact Agreement | Cases |
|---|---:|---:|---:|---:|
| relevance | 5.00 | 1.00 | 0.00% | 3 |
| correctness | 3.67 | 1.00 | 33.33% | 3 |
| grounding | 3.67 | 1.00 | 33.33% | 3 |

## Interpretation

The human evaluation provides a small reference set for comparison.
Exact agreement measures how often the LLM judge gives the same score as the human reviewer.

The evaluation uses only three test cases, so the results are exploratory and cannot establish general judge reliability.

The local FLAN-T5-small judge produced identical scores across different answers in the observed run. This indicates limited discrimination and should be treated as a model limitation.

Human ratings are reference labels, not proof of broad evaluation accuracy. More independently reviewed examples are required.