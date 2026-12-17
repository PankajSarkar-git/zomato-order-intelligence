import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-small"

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


class LLMJudge:
    def __init__(self):
        print("Loading local LLM Judge...")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

        self.model.eval()
        self.device = torch.device("cpu")
        self.model.to(self.device)

        print("LLM Judge ready.")

    def score(self, question, policy, answer, criterion):
        prompt = f"""
You are an evaluator for a customer support assistant.

Evaluate the answer using the given criterion.

Question: {question}

Retrieved policy: {policy}

Assistant answer: {answer}

Criterion: {criterion}

Give a score from 1 to 5.

1 = Very poor
2 = Poor
3 = Partially correct
4 = Good
5 = Excellent

Give only the numeric score.
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
            )

        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        ).strip()

        match = re.search(r"\b([1-5])\b", response)

        if not match:
            return None, response

        return int(match.group(1)), response

    def evaluate(self, question, policy, answer):
        criteria = [
            "Relevance: Does the answer address the customer's question?",
            "Correctness: Is the answer factually consistent with the policy?",
            "Grounding: Are the claims supported by the retrieved policy?",
        ]

        scores = {}

        for criterion in criteria:
            name = criterion.split(":")[0].lower()

            score, raw_response = self.score(
                question,
                policy,
                answer,
                criterion,
            )

            scores[name] = {
                "score": score,
                "raw_response": raw_response,
            }

        valid_scores = [
            item["score"] for item in scores.values() if item["score"] is not None
        ]

        average_score = sum(valid_scores) / len(valid_scores) if valid_scores else None

        return {
            "question": question,
            "answer": answer,
            "scores": scores,
            "average_score": average_score,
            "evaluation_status": (
                "completed" if len(valid_scores) == len(criteria) else "incomplete"
            ),
        }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    judge = LLMJudge()

    test_cases = [
        {
            "question": "What happens if my order is cancelled before acceptance?",
            "policy": (
                "An order cancelled before the restaurant accepts it "
                "is refunded in full to the original payment method "
                "within 5 to 7 working days."
            ),
            "answer": (
                "According to support policy ZPOL-RF-02: An order "
                "cancelled before the restaurant accepts it is refunded "
                "in full to the original payment method within "
                "5 to 7 working days."
            ),
        },
        {
            "question": "My UPI payment was deducted but my order was not placed.",
            "policy": (
                "When money is debited but the order is not placed, "
                "the amount is automatically reversed within 3 working days."
            ),
            "answer": (
                "According to support policy ZPOL-PY-01: When money "
                "is debited but the order is not placed, the amount "
                "is automatically reversed within 3 working days."
            ),
        },
        {
            "question": "Can I use two promo codes in one order?",
            "policy": (
                "Only one promo code can be applied to an order; "
                "stacking codes is not allowed."
            ),
            "answer": ("You can use two promo codes together on one order."),
        },
    ]

    results = []

    print("\n========== LLM JUDGE EVALUATION ==========")

    for index, case in enumerate(test_cases, start=1):
        print(f"\nEvaluating test case {index}...")

        result = judge.evaluate(
            question=case["question"],
            policy=case["policy"],
            answer=case["answer"],
        )

        results.append(result)

        print("Question:", result["question"])
        print("Scores:", result["scores"])
        print("Average:", result["average_score"])
        print("Status:", result["evaluation_status"])

    output_path = OUTPUT_DIR / "partD_llm_judge_results.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-small"

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


class LLMJudge:
    def __init__(self):
        print("Loading local LLM Judge...")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

        self.device = torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

        print("LLM Judge ready.")

    def score(self, question, policy, answer, criterion):

        prompt = f"""
You are a strict evaluator of a food delivery customer support assistant.

Evaluate the assistant answer using ONLY the supplied policy.

SCORING EXAMPLES:

Example 1:
Policy: Cancelled before restaurant acceptance receives a full refund.
Answer: The customer receives a full refund.
Correctness score: 5

Example 2:
Policy: Only one promo code can be applied per order.
Answer: The customer can use two promo codes together.
Correctness score: 1

Example 3:
Policy: Debited payment is automatically reversed within 3 working days.
Answer: The payment will be reversed within 3 working days.
Correctness score: 5

Example 4:
Policy: Debited payment is automatically reversed within 3 working days.
Answer: The payment will be reversed within 30 days.
Correctness score: 1

NOW EVALUATE:

Customer question:
{question}

Retrieved policy:
{policy}

Assistant answer:
{answer}

Evaluation criterion:
{criterion}

Scoring:
5 = Fully correct and relevant, supported by policy.
4 = Mostly correct, with a minor omission.
3 = Partially correct or missing important information.
2 = Mostly incorrect or poorly supported.
1 = Incorrect, irrelevant, or contradicts the policy.

Important:
- A policy contradiction must receive score 1.
- Do not give score 3 automatically.
- Judge the actual answer, not its wording.
- Return ONLY one integer from 1 to 5.

Score:
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
            )

        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        ).strip()

        match = re.search(r"\b([1-5])\b", response)

        if not match:
            return None, response

        return int(match.group(1)), response

    def evaluate(self, question, policy, answer):

        criteria = [
            "Relevance: Does the answer address the customer's question?",
            "Correctness: Does the answer accurately follow the supplied policy?",
            "Grounding: Are the answer's claims supported by the supplied policy?",
        ]

        scores = {}

        for criterion in criteria:
            name = criterion.split(":")[0].lower()

            score, raw_response = self.score(
                question,
                policy,
                answer,
                criterion,
            )

            scores[name] = {
                "score": score,
                "raw_response": raw_response,
            }

        valid_scores = [
            item["score"] for item in scores.values() if item["score"] is not None
        ]

        average_score = sum(valid_scores) / len(valid_scores) if valid_scores else None

        return {
            "question": question,
            "answer": answer,
            "scores": scores,
            "average_score": average_score,
            "evaluation_status": (
                "completed" if len(valid_scores) == len(criteria) else "incomplete"
            ),
        }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    judge = LLMJudge()

    test_cases = [
        {
            "question": "What happens if my order is cancelled before acceptance?",
            "policy": (
                "An order cancelled before the restaurant accepts it "
                "is refunded in full to the original payment method "
                "within 5 to 7 working days."
            ),
            "answer": (
                "According to support policy ZPOL-RF-02: An order "
                "cancelled before the restaurant accepts it is refunded "
                "in full to the original payment method within "
                "5 to 7 working days."
            ),
        },
        {
            "question": "My UPI payment was deducted but my order was not placed.",
            "policy": (
                "When money is debited but the order is not placed, "
                "the amount is automatically reversed within 3 working days."
            ),
            "answer": (
                "According to support policy ZPOL-PY-01: When money "
                "is debited but the order is not placed, the amount "
                "is automatically reversed within 3 working days."
            ),
        },
        {
            "question": "Can I use two promo codes in one order?",
            "policy": (
                "Only one promo code can be applied to an order; "
                "stacking codes is not allowed."
            ),
            "answer": ("You can use two promo codes together on one order."),
        },
    ]

    results = []

    print("\n========== IMPROVED LLM JUDGE EVALUATION ==========")

    for index, case in enumerate(test_cases, start=1):

        print(f"\nEvaluating test case {index}...")

        result = judge.evaluate(
            question=case["question"],
            policy=case["policy"],
            answer=case["answer"],
        )

        results.append(result)

        print("Question:", result["question"])
        print("Scores:", result["scores"])
        print("Average:", result["average_score"])
        print("Status:", result["evaluation_status"])

    output_path = OUTPUT_DIR / "partD_llm_judge_results.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
