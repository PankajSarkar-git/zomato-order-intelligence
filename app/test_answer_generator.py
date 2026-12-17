import sys
from pathlib import Path

# Add project root to Python import path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.partD_hybrid_retrieval import HybridRetriever
from app.answer_generator import generate_answer


def main():
    print("Initializing Hybrid Retriever...")
    retriever = HybridRetriever()

    test_questions = [
        "What happens if my order is cancelled before acceptance?",
        "My UPI payment was deducted but my order was not placed.",
        "Can I use two promo codes in one order?",
        "My delivery partner is not picking up my calls.",
        "What is the policy for an unrelated topic like movie tickets?",
    ]

    print("\n========== GROUNDED ANSWER TESTING ==========")

    for index, question in enumerate(test_questions, start=1):
        print(f"\nTest {index}")
        print("Question:", question)

        retrieved_documents = retriever.retrieve(question)

        result = generate_answer(
            question=question,
            retrieved_documents=retrieved_documents,
        )

        print("Answer:", result["answer"])
        print("Status:", result["status"])
        print("Sources:", result["sources"])


if __name__ == "__main__":
    main()
