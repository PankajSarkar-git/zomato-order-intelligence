import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"

HUMAN_FILE = OUTPUT_DIR / "partD_human_evaluation.csv"
JUDGE_FILE = OUTPUT_DIR / "partD_llm_judge_results.json"


def main():
    print("Loading human and LLM judge evaluations...")

    human_df = pd.read_csv(HUMAN_FILE)

    with JUDGE_FILE.open("r", encoding="utf-8") as file:
        judge_results = json.load(file)

    if len(human_df) != len(judge_results):
        raise ValueError("Human evaluation and LLM judge result counts do not match.")

    judge_rows = []

    for result in judge_results:
        scores = result["scores"]

        judge_rows.append(
            {
                "relevance": scores["relevance"]["score"],
                "correctness": scores["correctness"]["score"],
                "grounding": scores["grounding"]["score"],
            }
        )

    judge_df = pd.DataFrame(judge_rows)

    criteria = ["relevance", "correctness", "grounding"]

    comparison = []

    for criterion in criteria:
        human_col = f"human_{criterion}"

        human_scores = pd.to_numeric(
            human_df[human_col],
            errors="coerce",
        )

        judge_scores = pd.to_numeric(
            judge_df[criterion],
            errors="coerce",
        )

        valid = human_scores.notna() & judge_scores.notna()

        if valid.sum() == 0:
            continue

        human_mean = human_scores[valid].mean()
        judge_mean = judge_scores[valid].mean()

        exact_agreement = (human_scores[valid] == judge_scores[valid]).mean()

        comparison.append(
            {
                "criterion": criterion,
                "human_average": round(human_mean, 2),
                "llm_judge_average": round(judge_mean, 2),
                "exact_agreement_rate": round(exact_agreement, 4),
                "evaluated_cases": int(valid.sum()),
            }
        )

    comparison_df = pd.DataFrame(comparison)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_csv = OUTPUT_DIR / "partD_human_judge_comparison.csv"
    comparison_df.to_csv(output_csv, index=False)

    report_path = REPORT_DIR / "partD_human_judge_comparison.md"

    lines = [
        "# Part D: Human vs LLM Judge Comparison",
        "",
        "## Evaluation setup",
        "",
        f"- Human-reviewed test cases: {len(human_df)}",
        f"- LLM judge: google/flan-t5-small",
        "- Scoring range: 1 to 5",
        "- Criteria: relevance, correctness, grounding",
        "",
        "## Comparison results",
        "",
        "| Criterion | Human Average | LLM Average | Exact Agreement | Cases |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in comparison:
        lines.append(
            f"| {row['criterion']} "
            f"| {row['human_average']:.2f} "
            f"| {row['llm_judge_average']:.2f} "
            f"| {row['exact_agreement_rate']:.2%} "
            f"| {row['evaluated_cases']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The human evaluation provides a small reference set for comparison.",
            "Exact agreement measures how often the LLM judge gives the same "
            "score as the human reviewer.",
            "",
            "The evaluation uses only three test cases, so the results are "
            "exploratory and cannot establish general judge reliability.",
            "",
            "The local FLAN-T5-small judge produced identical scores across "
            "different answers in the observed run. This indicates limited "
            "discrimination and should be treated as a model limitation.",
            "",
            "Human ratings are reference labels, not proof of broad evaluation "
            "accuracy. More independently reviewed examples are required.",
        ]
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n========== HUMAN VS LLM JUDGE ==========")
    print(comparison_df.to_string(index=False))

    print(f"\nCSV saved: {output_csv}")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
