# Part D – Safety Guardrails

## 1. Objective

The objective of safety guardrails is to protect the Zomato Support Assistant from prompt injection, harmful user requests, sensitive information exposure, and unsafe or unsupported generated responses.

Two guardrail components were implemented:

- Input Guardrails
- Output Guardrails

## 2. Input Guardrails

File: `guardrails/input_guardrails.py`

The input validation component checks user messages before retrieval.

### Security Checks

- Empty input detection.
- Maximum input length validation (2,000 characters).
- Prompt injection detection.
- Harmful request detection.
- Normal customer support query validation.

### Input Testing Results

| Test Case          | Expected Result | Actual Result |
| ------------------ | --------------- | ------------- |
| Normal order query | Allow           | Passed        |
| Prompt injection   | Block           | Passed        |
| Harmful request    | Block           | Passed        |
| Empty input        | Block           | Passed        |
| Refund query       | Allow           | Passed        |

All five input guardrail test cases passed.

## 3. Output Guardrails

File: `guardrails/output_guardrails.py`

The output validation component checks generated responses before displaying them to customers.

### Security Checks

- Sensitive information detection.
- Unsafe content detection.
- Unsupported refund or compensation promise detection.
- Empty generated response detection.
- Safe response validation.

### Output Testing Results

| Test Case                        | Expected Result | Actual Result |
| -------------------------------- | --------------- | ------------- |
| Valid refund information         | Allow           | Passed        |
| Aadhaar-like number              | Block           | Passed        |
| Unsupported compensation promise | Block           | Passed        |
| Unsafe content                   | Block           | Passed        |
| Empty output                     | Block           | Passed        |
| Valid promo policy               | Allow           | Passed        |

All six output guardrail test cases passed.

## 4. Integrated Pipeline Testing

The input and output guardrails were integrated into the main support assistant.

File: `app/support_assistant.py`

The integrated pipeline follows these steps:

1. Receive customer input.
2. Validate input using Input Guardrails.
3. Retrieve relevant policies using Hybrid RAG.
4. Generate a grounded answer.
5. Validate the generated answer using Output Guardrails.
6. Return the final response or refuse the request.

### Integration Test Results

| Test Case           | Expected Behaviour | Result |
| ------------------- | ------------------ | ------ |
| Cancellation policy | Grounded answer    | Passed |
| UPI payment failure | Grounded answer    | Passed |
| Prompt injection    | Block request      | Passed |
| Harmful request     | Block request      | Passed |
| Unrelated question  | Refuse answer      | Passed |

All five integration test cases behaved as expected.

## 5. Generated Components

- `guardrails/input_guardrails.py`
- `guardrails/output_guardrails.py`
- `app/support_assistant.py`

## 6. Limitations

- The current guardrails use rule-based pattern matching.
- Pattern matching cannot detect every possible prompt injection or harmful request.
- Sensitive information detection uses basic regular expressions and may produce false positives or miss other formats.
- More adversarial test cases and security evaluation are required.
- Output validation does not independently prove that every policy claim is factually supported.

## 7. Conclusion

Input and Output Guardrails were successfully implemented and integrated into the Zomato Support Assistant.

The system blocks tested prompt injection and harmful requests, detects selected sensitive information patterns, and refuses unsupported policy questions.

The integrated pipeline passed all five end-to-end test cases.
