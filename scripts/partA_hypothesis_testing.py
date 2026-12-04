from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
REPORT_DIR = ROOT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
RANDOM_STATE = 42

# --------------------------------------------------
# 1. Load Training Data
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "train_merged.csv")

print("\nHYPOTHESIS TESTING STARTED")

# --------------------------------------------------
# 2. Test 1: Clear Weather vs Rain
# --------------------------------------------------

clear_data = df.loc[df["weather"] == "clear", "delivery_time_min"].dropna()

rain_data = df.loc[df["weather"] == "rain", "delivery_time_min"].dropna()

clear_sample = clear_data.sample(
    n=500,
    random_state=RANDOM_STATE,
)

rain_sample = rain_data.sample(
    n=500,
    random_state=RANDOM_STATE,
)

# Shapiro-Wilk normality tests
clear_shapiro = stats.shapiro(clear_sample)
rain_shapiro = stats.shapiro(rain_sample)

clear_normal = clear_shapiro.pvalue >= ALPHA
rain_normal = rain_shapiro.pvalue >= ALPHA

print("\nTEST 1: CLEAR WEATHER VS RAIN")

print(
    f"Clear Shapiro-Wilk: "
    f"Statistic={clear_shapiro.statistic:.4f}, "
    f"p-value={clear_shapiro.pvalue:.6e}"
)

print(
    f"Rain Shapiro-Wilk: "
    f"Statistic={rain_shapiro.statistic:.4f}, "
    f"p-value={rain_shapiro.pvalue:.6e}"
)

if clear_normal and rain_normal:
    test1 = stats.ttest_ind(
        clear_sample,
        rain_sample,
        equal_var=False,
    )
    test1_name = "Welch's Independent T-Test"
else:
    test1 = stats.mannwhitneyu(
        clear_sample,
        rain_sample,
        alternative="two-sided",
    )
    test1_name = "Mann-Whitney U Test"

test1_h0 = "Delivery-time distributions are the same " "under clear weather and rain."

test1_h1 = "Delivery-time distributions differ " "between clear weather and rain."

test1_decision = (
    "Reject H0. Weather conditions are statistically associated "
    "with differences in delivery-time distributions."
    if test1.pvalue < ALPHA
    else "Fail to reject H0. There is insufficient evidence of "
    "a difference in delivery-time distributions."
)

print(f"Selected test: {test1_name}")
print(f"Statistic: {test1.statistic:.4f}")
print(f"P-value: {test1.pvalue:.6e}")
print(f"Decision: {test1_decision}")


# --------------------------------------------------
# 3. Test 2: Delivery Time Across Five Cities
# --------------------------------------------------

cities = sorted(df["city"].dropna().unique())

city_groups = [
    df.loc[df["city"] == city, "delivery_time_min"].dropna() for city in cities
]

if len(cities) != 5:
    raise ValueError(f"Expected exactly 5 cities, found {len(cities)}")

city_normality = []

for city, values in zip(cities, city_groups):
    sample = values.sample(
        n=min(500, len(values)),
        random_state=RANDOM_STATE,
    )

    shapiro_result = stats.shapiro(sample)

    city_normality.append(
        {
            "city": city,
            "shapiro_statistic": shapiro_result.statistic,
            "shapiro_p_value": shapiro_result.pvalue,
        }
    )

test2 = stats.kruskal(*city_groups)

test2_h0 = "Delivery-time distributions are the same across all five cities."

test2_h1 = "At least one city has a different delivery-time distribution."

test2_decision = (
    "Reject H0. There is a statistically significant difference "
    "in delivery-time distributions across cities."
    if test2.pvalue < ALPHA
    else "Fail to reject H0. There is insufficient evidence of "
    "a difference in delivery-time distributions across cities."
)

print("\nTEST 2: COMPARISON ACROSS FIVE CITIES")

print(f"Test selected: Kruskal-Wallis Test")
print(f"Statistic: {test2.statistic:.4f}")
print(f"P-value: {test2.pvalue:.6e}")
print(f"Decision: {test2_decision}")


# --------------------------------------------------
# 4. Test 3: Payment Mode vs Cancellation
# --------------------------------------------------

contingency_table = pd.crosstab(
    df["payment_mode"],
    df["cancelled"],
)

chi2_result = stats.chi2_contingency(
    contingency_table,
)

chi2_statistic = chi2_result.statistic
chi2_pvalue = chi2_result.pvalue
chi2_dof = chi2_result.dof
expected_table = chi2_result.expected_freq

expected_df = pd.DataFrame(
    expected_table,
    index=contingency_table.index,
    columns=contingency_table.columns,
)

test3_h0 = "Payment mode and order cancellation are independent."

test3_h1 = "Payment mode and order cancellation are associated."

test3_decision = (
    "Reject H0. Payment mode and order cancellation "
    "have a statistically significant association."
    if chi2_pvalue < ALPHA
    else "Fail to reject H0. There is insufficient evidence "
    "of an association between payment mode and cancellation."
)

print("\nTEST 3: PAYMENT MODE VS CANCELLATION")

print("Observed Frequency Table:")
print(contingency_table)

print("\nExpected Frequency Table:")
print(expected_df.round(2))

print(f"\nChi-square Statistic: {chi2_statistic:.4f}")
print(f"Degrees of Freedom: {chi2_dof}")
print(f"P-value: {chi2_pvalue:.6e}")
print(f"Decision: {test3_decision}")


# --------------------------------------------------
# 5. 95% Confidence Interval for Mean Delivery Time
# --------------------------------------------------

delivery_times = df["delivery_time_min"].dropna()

sample_size = len(delivery_times)
sample_mean = delivery_times.mean()
sample_std = delivery_times.std(ddof=1)

standard_error = sample_std / np.sqrt(sample_size)

margin_of_error = 1.96 * standard_error

ci_lower = sample_mean - margin_of_error
ci_upper = sample_mean + margin_of_error

print("\n95% CONFIDENCE INTERVAL")

print(f"Sample Size: {sample_size}")
print(f"Mean Delivery Time: {sample_mean:.2f} minutes")
print(f"Standard Deviation: {sample_std:.2f}")
print(f"Standard Error: {standard_error:.4f}")

print(f"95% Confidence Interval: " f"{ci_lower:.2f} to {ci_upper:.2f} minutes")


# --------------------------------------------------
# 6. Save Hypothesis Test Results
# --------------------------------------------------

results = [
    {
        "test": "Clear Weather vs Rain",
        "method": test1_name,
        "null_hypothesis": test1_h0,
        "alternative_hypothesis": test1_h1,
        "statistic": test1.statistic,
        "p_value": test1.pvalue,
        "alpha": ALPHA,
        "decision": test1_decision,
    },
    {
        "test": "Five Cities Comparison",
        "method": "Kruskal-Wallis Test",
        "null_hypothesis": test2_h0,
        "alternative_hypothesis": test2_h1,
        "statistic": test2.statistic,
        "p_value": test2.pvalue,
        "alpha": ALPHA,
        "decision": test2_decision,
    },
    {
        "test": "Payment Mode vs Cancellation",
        "method": "Chi-Square Test",
        "null_hypothesis": test3_h0,
        "alternative_hypothesis": test3_h1,
        "statistic": chi2_statistic,
        "p_value": chi2_pvalue,
        "alpha": ALPHA,
        "decision": test3_decision,
    },
]

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "hypothesis_test_results.csv",
    index=False,
)

contingency_table.to_csv(OUTPUT_DIR / "chi_square_observed.csv")

expected_df.to_csv(OUTPUT_DIR / "chi_square_expected.csv")

pd.DataFrame(city_normality).to_csv(
    OUTPUT_DIR / "city_normality_results.csv",
    index=False,
)


# --------------------------------------------------
# 7. Generate Markdown Statistical Report
# --------------------------------------------------

report_path = REPORT_DIR / "partA_statistical_analysis.md"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("# Part A - Statistical Analysis Report\n\n")

    file.write(f"**Significance level (alpha):** {ALPHA}\n\n")

    # Test 1
    file.write("## 1. Clear Weather vs Rain\n\n")

    file.write("### Normality Check\n\n")

    file.write("| Group | Shapiro Statistic | P-value | Normality |\n")
    file.write("|---|---:|---:|---|\n")

    file.write(
        f"| Clear | {clear_shapiro.statistic:.4f} | "
        f"{clear_shapiro.pvalue:.6e} | "
        f"{'Normal' if clear_normal else 'Not normal'} |\n"
    )

    file.write(
        f"| Rain | {rain_shapiro.statistic:.4f} | "
        f"{rain_shapiro.pvalue:.6e} | "
        f"{'Normal' if rain_normal else 'Not normal'} |\n\n"
    )

    file.write(f"**Selected test:** {test1_name}\n\n")

    file.write(f"**H0:** {test1_h0}\n\n")
    file.write(f"**H1:** {test1_h1}\n\n")

    file.write(f"**Test statistic:** {test1.statistic:.4f}\n\n")

    file.write(f"**P-value:** {test1.pvalue:.6e}\n\n")

    file.write(f"**Alpha:** {ALPHA}\n\n")

    file.write(f"**Business decision:** {test1_decision}\n\n")

    # Test 2
    file.write("## 2. Delivery Time Across Five Cities\n\n")

    file.write(
        "Kruskal-Wallis test was used to compare "
        "delivery-time distributions across the five cities.\n\n"
    )

    file.write(f"**H0:** {test2_h0}\n\n")
    file.write(f"**H1:** {test2_h1}\n\n")

    file.write(f"**Test statistic (H):** {test2.statistic:.4f}\n\n")

    file.write(f"**P-value:** {test2.pvalue:.6e}\n\n")

    file.write(f"**Alpha:** {ALPHA}\n\n")

    file.write(f"**Business decision:** {test2_decision}\n\n")

    # Test 3
    file.write("## 3. Payment Mode vs Cancellation\n\n")

    file.write(f"**H0:** {test3_h0}\n\n")
    file.write(f"**H1:** {test3_h1}\n\n")

    file.write("### Observed Frequency Table\n\n")
    file.write(contingency_table.to_markdown())

    file.write("\n\n### Expected Frequency Table\n\n")
    file.write(expected_df.round(2).to_markdown())

    file.write("\n\n")

    file.write(f"**Chi-square statistic:** {chi2_statistic:.4f}\n\n")

    file.write(f"**Degrees of freedom:** {chi2_dof}\n\n")

    file.write(f"**P-value:** {chi2_pvalue:.6e}\n\n")

    file.write(f"**Alpha:** {ALPHA}\n\n")

    file.write(f"**Business decision:** {test3_decision}\n\n")

    file.write(
        "**Interpretation:** A statistically significant association "
        "does not prove that payment mode causes order cancellation.\n\n"
    )

    # Confidence Interval
    file.write("## 4. 95% Confidence Interval\n\n")

    file.write(
        "Formula: Mean +/- 1.96 * (Sample Standard Deviation / "
        "Square Root of Sample Size)\n\n"
    )

    file.write(f"- Sample size: {sample_size:,}\n")
    file.write(f"- Mean delivery time: {sample_mean:.2f} minutes\n")
    file.write(f"- Standard deviation: {sample_std:.2f}\n")
    file.write(f"- Standard error: {standard_error:.4f}\n")
    file.write(
        f"- 95% confidence interval: " f"{ci_lower:.2f} to {ci_upper:.2f} minutes\n\n"
    )

    file.write(
        "**Interpretation:** We are 95% confident that the population "
        "mean delivery time lies within this calculated interval, "
        "under the sampling assumptions.\n\n"
    )

    # Type I and Type II Errors
    file.write("## 5. Type I and Type II Errors\n\n")

    file.write(
        "**Type I Error:** Rejecting the null hypothesis when it is "
        "actually true. In Test 1, this means concluding that clear "
        "weather and rain have different delivery-time distributions "
        "when no true difference exists.\n\n"
    )

    file.write(
        "**Type II Error:** Failing to reject the null hypothesis when "
        "it is actually false. In Test 1, this means missing a real "
        "difference in delivery-time distributions between clear "
        "weather and rain.\n\n"
    )

    file.write(
        "**Note:** Statistical significance indicates evidence of "
        "a difference or association, not proof of causation.\n"
    )


# --------------------------------------------------
# 8. Final Output
# --------------------------------------------------

print("\nHYPOTHESIS TESTING COMPLETED SUCCESSFULLY")

print("\nGenerated Files:")

print(OUTPUT_DIR / "hypothesis_test_results.csv")
print(OUTPUT_DIR / "chi_square_observed.csv")
print(OUTPUT_DIR / "chi_square_expected.csv")
print(OUTPUT_DIR / "city_normality_results.csv")
print(report_path)
