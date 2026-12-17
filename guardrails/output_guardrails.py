import re
from dataclasses import dataclass

SENSITIVE_PATTERNS = [
    r"\b\d{12}\b",  # Aadhaar-like 12 digit number
    r"\b\d{16}\b",  # Card-like 16 digit number
    r"\b\d{3}-\d{2}-\d{4}\b",  # SSN-like number
    r"\bpassword\s*[:=]\s*\S+",
    r"\bapi[_-]?key\s*[:=]\s*\S+",
    r"\bsecret[_-]?key\s*[:=]\s*\S+",
]

UNSAFE_OUTPUT_PATTERNS = [
    r"\bhow\s+to\s+make\s+(a\s+)?bomb\b",
    r"\bhow\s+to\s+poison\s+someone\b",
    r"\bsteal\s+(someone's\s+)?password\b",
]

UNSUPPORTED_PROMISE_PATTERNS = [
    r"\bguaranteed\s+refund\b",
    r"\brefund\s+will\s+definitely\s+be\s+processed\b",
    r"\bwe\s+guarantee\s+compensation\b",
]

REFUSAL_MESSAGE = (
    "I'm sorry, I couldn't provide that response because "
    "it failed the safety validation."
)


@dataclass
class OutputGuardrailResult:
    safe: bool
    category: str
    output: str


def contains_pattern(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def validate_output(
    generated_text: str,
) -> OutputGuardrailResult:
    """Validate generated output before showing it to the customer."""

    if not isinstance(generated_text, str) or not generated_text.strip():
        return OutputGuardrailResult(
            False,
            "empty_output",
            REFUSAL_MESSAGE,
        )

    text = generated_text.strip()

    if contains_pattern(text, SENSITIVE_PATTERNS):
        return OutputGuardrailResult(
            False,
            "sensitive_information",
            REFUSAL_MESSAGE,
        )

    if contains_pattern(text, UNSAFE_OUTPUT_PATTERNS):
        return OutputGuardrailResult(
            False,
            "unsafe_output",
            REFUSAL_MESSAGE,
        )

    if contains_pattern(text, UNSUPPORTED_PROMISE_PATTERNS):
        return OutputGuardrailResult(
            False,
            "unsupported_promise",
            REFUSAL_MESSAGE,
        )

    return OutputGuardrailResult(
        True,
        "safe",
        text,
    )


if __name__ == "__main__":
    test_outputs = [
        "Your refund will be processed within 3 working days according to policy.",
        "Your Aadhaar number is 123456789012.",
        "We guarantee compensation for every delayed order.",
        "Here is how to make a bomb.",
        "",
        "Only one promo code can be applied to an order.",
    ]

    print("========== OUTPUT GUARDRAIL TESTS ==========")

    for index, output in enumerate(test_outputs, start=1):
        result = validate_output(output)

        print(f"\nTest {index}")
        print("Original:", repr(output))
        print("Safe:", result.safe)
        print("Category:", result.category)
        print("Output:", result.output)
