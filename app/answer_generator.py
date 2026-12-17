from typing import Any
import re

# Replace this message if the assignment specifies an exact refusal sentence.
REFUSAL_MESSAGE = (
    "I'm sorry, I couldn't find a sufficiently relevant policy "
    "to answer your question. Please contact customer support for assistance."
)

# Conservative relevance threshold for the cross-encoder score.
MIN_RERANK_SCORE = -4.0

# Minimum meaningful word overlap between the question and policy.
MIN_TOKEN_OVERLAP = 2

STOP_WORDS = {
    "the",
    "is",
    "a",
    "an",
    "and",
    "or",
    "to",
    "for",
    "of",
    "in",
    "on",
    "at",
    "it",
    "my",
    "me",
    "i",
    "we",
    "you",
    "can",
    "could",
    "would",
    "do",
    "does",
    "did",
    "what",
    "how",
    "when",
    "where",
    "why",
    "please",
    "tell",
    "about",
    "have",
    "has",
    "had",
    "am",
    "are",
    "was",
    "were",
}


def tokenize(text: str) -> set[str]:
    """Convert text into a set of meaningful lowercase words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word for word in words if word not in STOP_WORDS}


def check_relevance(
    question: str,
    document: dict[str, Any],
) -> tuple[bool, str]:
    """Check whether a retrieved policy is relevant enough to use."""

    policy_text = document.get("text", "")
    doc_id = document.get("doc_id", "")
    score = document.get("rerank_score")

    if not policy_text or not doc_id:
        return False, "Missing document information."

    if score is None:
        return False, "Missing reranker score."

    try:
        score = float(score)
    except (TypeError, ValueError):
        return False, "Invalid reranker score."

    if score < MIN_RERANK_SCORE:
        return False, "Reranker score below threshold."

    question_tokens = tokenize(question)
    policy_tokens = tokenize(f"{doc_id} {policy_text}")

    overlap = question_tokens.intersection(policy_tokens)

    if len(overlap) < MIN_TOKEN_OVERLAP:
        return False, "Insufficient keyword overlap."

    return True, "Relevant policy found."


def generate_answer(
    question: str,
    retrieved_documents: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Generate a grounded response using retrieved policy documents.

    The answer only uses policy text returned by the retriever.
    """

    if not question or not question.strip():
        return {
            "answer": REFUSAL_MESSAGE,
            "status": "refused",
            "sources": [],
        }

    if not retrieved_documents:
        return {
            "answer": REFUSAL_MESSAGE,
            "status": "refused",
            "sources": [],
        }

    relevant_documents = []

    for document in retrieved_documents:
        is_relevant, reason = check_relevance(question, document)

        if is_relevant:
            relevant_documents.append(document)

    if not relevant_documents:
        return {
            "answer": REFUSAL_MESSAGE,
            "status": "refused",
            "sources": [],
        }

    # Use the highest-ranked relevant policy.
    selected_document = relevant_documents[0]

    doc_id = selected_document["doc_id"]
    policy_text = selected_document["text"]

    answer = "According to support policy " f"{doc_id}: {policy_text}"

    return {
        "answer": answer,
        "status": "answered",
        "sources": [doc_id],
    }


if __name__ == "__main__":
    sample_question = "What happens if my order is cancelled before acceptance?"

    sample_documents = [
        {
            "doc_id": "ZPOL-RF-02",
            "text": (
                "An order cancelled before the restaurant accepts it "
                "is refunded in full to the original payment method "
                "within 5 to 7 working days."
            ),
            "rerank_score": 2.5,
        }
    ]

    result = generate_answer(sample_question, sample_documents)

    print("\nQuestion:", sample_question)
    print("Answer:", result["answer"])
    print("Status:", result["status"])
    print("Sources:", result["sources"])
