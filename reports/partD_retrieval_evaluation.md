# Part D – Hybrid Retrieval Evaluation

## 1. Retrieval Architecture

The support assistant uses a hybrid retrieval pipeline combining semantic search and keyword-based search.

- **Dense Retrieval:** sentence-transformers/all-MiniLM-L6-v2
- **Vector Database:** ChromaDB with persistent storage
- **Sparse Retrieval:** BM25
- **Fusion Strategy:** Reciprocal Rank Fusion (RRF), k=60
- **Reranking:** cross-encoder/ms-marco-MiniLM-L-6-v2
- **Final Retrieval:** Top 3 documents

Each indexed document follows the required format:

`<doc_id>: <text>`

## 2. Evaluation Dataset

The retrieval system was evaluated using the project's golden dataset.

- Total evaluation questions: 16
- Expected result: Each question contains an expected policy document ID.
- Metrics: Hit@3 and Mean Reciprocal Rank (MRR).

## 3. Evaluation Results

| Metric                      |         Result |
| --------------------------- | -------------: |
| Total Questions             |             16 |
| Correct Retrievals in Top 3 |             14 |
| Hit@3                       | 0.8750 (87.5%) |
| MRR                         |         0.8438 |
| Failed Questions            |              2 |

The system successfully retrieved the expected policy document within the top three results for 14 out of 16 questions.

## 4. Failure Analysis

### Failure 1: Missing or Wrong Item

- **Question:** I never received the paneer roll I paid for, can I get compensated?
- **Expected Document:** ZPOL-RF-01
- **Retrieved Documents:** ZPOL-RF-02, ZPOL-RP-09, ZPOL-RF-03

The query describes a missing food item, but the retrieval system returned policies related to cancellation and partner disputes. The semantic similarity between refund-related documents may have affected the ranking.

### Failure 2: Delivery Partner Not Reachable

- **Question:** The delivery partner is not picking up calls.
- **Expected Document:** ZPOL-DL-02
- **Retrieved Documents:** ZPOL-PY-02, ZPOL-SF-02, ZPOL-SF-01

The expected policy describes the procedure when a rider cannot be reached. The retrieval system instead returned documents related to payment and delivery instructions.

## 5. Improvements Tested

The following improvements were tested:

- Exact policy ID matching.
- Query expansion with related terms.
- Policy-specific keyword scoring.
- Adding keyword-matched documents to the reranking candidate list.
- Cross-encoder reranking with keyword score adjustment.

Exact policy ID matching successfully retrieved the ZPOL-GC-04 document at rank 1.

However, the overall Hit@3 remained at 87.5% after these improvements. The two failure cases require further investigation.

## 6. Limitations

- The golden evaluation dataset contains only 16 questions.
- Keyword-based query expansion may not cover every customer phrasing.
- Similar policy documents can compete during semantic ranking.
- More diverse paraphrased questions are required for robust evaluation.

## 7. Conclusion

The hybrid retrieval system combines dense semantic retrieval, BM25 keyword retrieval, Reciprocal Rank Fusion, and cross-encoder reranking.

It achieved **87.5% Hit@3** and an **MRR of 0.8438** on the 16-question golden dataset. The results demonstrate that the hybrid approach can retrieve relevant support policies for most test questions, while also identifying areas for improvement.
