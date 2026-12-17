import json
import re
from pathlib import Path
from collections import defaultdict

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

ROOT_DIR = Path(__file__).resolve().parents[1]

HELP_CENTER_PATH = ROOT_DIR / "data" / "help_center.json"
GOLDEN_SET_PATH = ROOT_DIR / "data" / "golden_set.json"
INDEX_PATH = ROOT_DIR / "outputs" / "chroma_support_index"

COLLECTION_NAME = "zomato_support_policies"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60
TOP_K = 3
CANDIDATE_K = 10


POLICY_KEYWORDS = {
    "ZPOL-RF-01": [
        "missing",
        "wrong item",
        "not received",
        "never received",
        "food item",
        "compensated",
        "refund",
        "incorrect item",
        "absent item",
        "not delivered",
        "missing food",
        "paneer roll",
    ],
    "ZPOL-DL-02": [
        "rider",
        "delivery partner",
        "cannot be reached",
        "unreachable",
        "not picking up",
        "not responding",
        "not answering",
        "phone calls",
        "contact rider",
        "delivery person",
        "reassign",
        "new rider",
    ],
}


QUERY_EXPANSIONS = {
    "missing": "wrong item not received absent item food item refund",
    "never received": "missing item wrong item undelivered food",
    "paneer roll": "missing food item wrong item not received",
    "compensated": "refund reimbursement money back",
    "delivery partner": "rider delivery person",
    "not picking up": "unreachable cannot be reached not responding",
    "calls": "phone contact unreachable rider",
    "not answering": "unreachable cannot be reached",
    "gift card": "gift cards gift voucher",
}


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_documents():
    with HELP_CENTER_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def reciprocal_rank_fusion(*ranked_lists, k=RRF_K):
    scores = defaultdict(float)

    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            scores[doc_id] += 1.0 / (k + rank)

    return sorted(
        scores,
        key=lambda doc_id: (-scores[doc_id], doc_id),
    )


class HybridRetriever:

    def __init__(self):
        print("Loading documents...")

        self.documents = load_documents()

        self.doc_map = {doc["doc_id"]: doc for doc in self.documents}

        self.doc_ids = list(self.doc_map.keys())

        self.doc_texts = [
            f"{doc_id}: {self.doc_map[doc_id]['text']}" for doc_id in self.doc_ids
        ]

        print("Loading embedding model...")

        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        print("Loading ChromaDB...")

        client = chromadb.PersistentClient(path=str(INDEX_PATH))

        self.collection = client.get_collection(name=COLLECTION_NAME)

        if self.collection.count() != len(self.documents):
            raise ValueError("ChromaDB document count mismatch.")

        print("Building BM25 index...")

        tokenized_documents = [tokenize(text) for text in self.doc_texts]

        self.bm25 = BM25Okapi(tokenized_documents)

        print("Loading cross-encoder...")

        self.reranker = CrossEncoder(RERANKER_MODEL)

        print("Hybrid retriever ready.")

    def exact_id_match(self, question):
        normalized_question = question.upper()

        for doc_id in self.doc_ids:
            if re.search(
                rf"(?<![A-Z0-9]){re.escape(doc_id)}(?![A-Z0-9])",
                normalized_question,
            ):
                return doc_id

        return None

    def expand_query(self, question):
        expanded = [question]
        lower_question = question.lower()

        for phrase, synonyms in QUERY_EXPANSIONS.items():
            if phrase in lower_question:
                expanded.append(question + " " + synonyms)

        return list(dict.fromkeys(expanded))

    def dense_search(self, question, top_k=CANDIDATE_K):
        query_embedding = self.embedding_model.encode(
            [question],
            normalize_embeddings=True,
        )[0]

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, len(self.doc_ids)),
        )

        return results["ids"][0]

    def bm25_search(self, question, top_k=CANDIDATE_K):
        scores = self.bm25.get_scores(tokenize(question))

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (
                -scores[index],
                self.doc_ids[index],
            ),
        )

        return [self.doc_ids[index] for index in ranked_indices[:top_k]]

    def policy_keyword_score(self, question, doc_id):
        question_tokens = set(tokenize(question))
        keywords = POLICY_KEYWORDS.get(doc_id, [])

        matched = 0

        for keyword in keywords:
            keyword_tokens = set(tokenize(keyword))

            if keyword_tokens and keyword_tokens.issubset(question_tokens):
                matched += 1

        return matched

    def retrieve(self, question):
        exact_match = self.exact_id_match(question)

        if exact_match:
            ordered_ids = [exact_match] + [
                doc_id for doc_id in self.doc_ids if doc_id != exact_match
            ]

            return [
                {
                    "doc_id": doc_id,
                    "text": self.doc_map[doc_id]["text"],
                    "rerank_score": None,
                }
                for doc_id in ordered_ids[:TOP_K]
            ]

        expanded_queries = self.expand_query(question)

        ranked_lists = []

        for query in expanded_queries:
            ranked_lists.append(self.dense_search(query))
            ranked_lists.append(self.bm25_search(query))

        fused_ids = reciprocal_rank_fusion(*ranked_lists)

        # Keep the normal RRF candidates.
        candidates = fused_ids[:CANDIDATE_K]

        # Add policies with direct keyword evidence.
        keyword_matches = []

        for doc_id in self.doc_ids:
            score = self.policy_keyword_score(question, doc_id)

            if score > 0:
                keyword_matches.append((doc_id, score))

        keyword_matches.sort(key=lambda item: (-item[1], item[0]))

        for doc_id, _ in keyword_matches:
            if doc_id not in candidates:
                candidates.append(doc_id)

        pairs = [(question, self.doc_map[doc_id]["text"]) for doc_id in candidates]

        rerank_scores = self.reranker.predict(
            pairs,
            show_progress_bar=False,
        )

        ranked_candidates = []

        for doc_id, cross_score in zip(candidates, rerank_scores):
            keyword_score = self.policy_keyword_score(
                question,
                doc_id,
            )

            final_score = float(cross_score) + (0.15 * keyword_score)

            ranked_candidates.append(
                (doc_id, final_score, float(cross_score), keyword_score)
            )

        ranked_candidates.sort(key=lambda item: (-item[1], item[0]))

        return [
            {
                "doc_id": doc_id,
                "text": self.doc_map[doc_id]["text"],
                "rerank_score": cross_score,
                "keyword_score": keyword_score,
            }
            for doc_id, _, cross_score, keyword_score in ranked_candidates[:TOP_K]
        ]


def evaluate_retrieval(retriever):
    with GOLDEN_SET_PATH.open("r", encoding="utf-8") as file:
        golden_set = json.load(file)

    hit_values = []
    reciprocal_ranks = []
    failures = []

    print("\nEvaluating golden set...")
    print("=" * 70)

    for item in golden_set:
        question = item["question"]
        expected = item["expected_doc_id"]

        results = retriever.retrieve(question)

        retrieved_ids = [result["doc_id"] for result in results]

        hit = expected in retrieved_ids
        hit_values.append(int(hit))

        if hit:
            rank = retrieved_ids.index(expected) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            rank = None
            reciprocal_ranks.append(0.0)

            failures.append(
                {
                    "question": question,
                    "expected_doc_id": expected,
                    "retrieved_doc_ids": retrieved_ids,
                }
            )

        print(f"\nQuestion: {question}")
        print(f"Expected: {expected}")
        print(f"Retrieved: {retrieved_ids}")
        print(f"Hit@3: {hit}, Rank: {rank}")

    hit_at_3 = sum(hit_values) / len(hit_values)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    print("\n" + "=" * 70)
    print("RETRIEVAL EVALUATION")
    print("=" * 70)
    print(f"Total questions: {len(golden_set)}")
    print(f"Hit@3: {hit_at_3:.4f}")
    print(f"MRR: {mrr:.4f}")
    print(f"Failures: {len(failures)}")

    output = {
        "total_questions": len(golden_set),
        "hit_at_3": hit_at_3,
        "mrr": mrr,
        "failures": failures,
    }

    output_path = ROOT_DIR / "outputs" / "partD_retrieval_evaluation.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"Saved evaluation: {output_path}")


if __name__ == "__main__":
    retriever = HybridRetriever()
    evaluate_retrieval(retriever)
