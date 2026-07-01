"""
=================================================================
DAY 2: DESCRIPTIVE STATISTICS & EXPLORATORY DATA ANALYSIS (EDA)
=================================================================
GOAL: Understand the shape, spread, and relationships in the cleaned
dataset BEFORE building models or dashboards. EDA answers questions
like: "What does a typical beneficiary look like?", "Which programs
perform best?", "Are there outliers or unusual patterns we missed?"
This step protects us from building conclusions on flawed assumptions.
=================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")

# ---- Load the flat analysis view produced at the end of Day 1 ----
df = pd.read_csv("output/analysis_flat_view.csv", parse_dates=["Date", "Last_Disbursement_Date"])
print("Loaded flat analysis dataset:", df.shape)

# =================================================================
# STEP 1: DESCRIPTIVE STATISTICS (the "five-number summary" and more)
# WHY: Before any chart, we need the raw numbers -- mean, median,
# std dev, min/max -- to know the central tendency and spread of
# each numeric field. This also surfaces columns that still look odd.
# =================================================================
numeric_cols = ["Age", "Household_Size", "No_of_Disbursements", "Total_Benefit_Amount",
                 "Avg_Benefit_Per_Disbursement", "Program_Tenure_Days",
                 "Outcome_Score", "Satisfaction_Rating"]

desc_stats = df[numeric_cols].describe().T
desc_stats["skewness"] = df[numeric_cols].skew()   # positive skew = long right tail (common for money fields)
desc_stats["kurtosis"] = df[numeric_cols].kurt()   # >0 = heavier tails/more outliers than a normal distribution
desc_stats.to_csv("reports/day2_descriptive_stats.csv", index=True)
print("\nSTEP 1 - Descriptive statistics:\n", desc_stats.round(2))

# =================================================================
# STEP 2: OUTLIER DETECTION using the IQR (Interquartile Range) rule
# WHY: Even after Day 1's domain-based cleaning, statistical outliers
# can remain -- these aren't necessarily errors, but we flag them so
# analysts know which records are driving extreme averages.
# =================================================================
def iqr_outlier_count(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return ((series < lower) | (series > upper)).sum()

outlier_summary = {col: iqr_outlier_count(df[col]) for col in numeric_cols}
print("\nSTEP 2 - Outlier counts (IQR method):", outlier_summary)

# =================================================================
# STEP 3: CATEGORICAL DISTRIBUTION SUMMARIES
# WHY: Understand representation -- e.g. is one gender, state, or
# income bracket over/under-represented? Critical for equity analysis
# in a public-sector welfare context.
# =================================================================
cat_cols = ["Gender", "Age_Group", "State", "Income_Bracket", "Program_Category",
            "Program_Status", "Education_Level", "Employment_Status"]
for c in cat_cols:
    print(f"\n{c} distribution:\n", df[c].value_counts(normalize=True).round(3) * 100)

# =================================================================
# STEP 4: CORRELATION ANALYSIS between numeric variables
# WHY: Identifies which factors move together -- e.g. does tenure
# correlate with outcome score? Does benefit amount correlate with
# satisfaction? This guides which relationships to investigate with
# regression, and which factors might drive program success.
# =================================================================
corr = df[numeric_cols].corr(method="pearson")
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, linewidths=0.5)
plt.title("Correlation Matrix - Numeric Program Variables")
plt.tight_layout()
plt.savefig("reports/day2_correlation_heatmap.png", dpi=150)
plt.close()

# =================================================================
# STEP 5: DISTRIBUTION VISUALS (histograms) for key numeric fields
# =================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.histplot(df["Age"], bins=30, kde=True, ax=axes[0,0], color="#2980b9")
axes[0,0].set_title("Age Distribution")
sns.histplot(df["Total_Benefit_Amount"], bins=40, kde=True, ax=axes[0,1], color="#27ae60")
axes[0,1].set_title("Total Benefit Amount Distribution (Right-Skewed)")
sns.histplot(df["Outcome_Score"], bins=30, kde=True, ax=axes[1,0], color="#8e44ad")
axes[1,0].set_title("Outcome Score Distribution")
sns.histplot(df["Program_Tenure_Days"], bins=30, kde=True, ax=axes[1,1], color="#e67e22")
axes[1,1].set_title("Program Tenure (Days) Distribution")
plt.tight_layout()
plt.savefig("reports/day2_distributions.png", dpi=150)
plt.close()

# =================================================================
# STEP 6: PROGRAM COMPLETION / DROPOUT ANALYSIS BY CATEGORY
# WHY: Directly addresses the business question -- which program
# categories retain beneficiaries, and which lose them?
# =================================================================
status_by_program = pd.crosstab(df["Program_Category"], df["Program_Status"], normalize="index") * 100
status_by_program = status_by_program.sort_values("Completed", ascending=False)
status_by_program.to_csv("reports/day2_status_by_program.csv", index=True)
fig, ax = plt.subplots(figsize=(11, 6))
status_by_program.plot(kind="barh", stacked=True, ax=ax,
                        color={"Completed": "#27ae60", "Ongoing": "#f1c40f", "Dropped Out": "#c0392b"})
ax.set_title("Program Status Composition by Program Category (%)")
ax.set_xlabel("Percentage of Beneficiaries")
plt.tight_layout()
plt.savefig("reports/day2_status_by_program.png", dpi=150)
plt.close()

# =================================================================
# STEP 7: OUTCOME SCORE BY INCOME BRACKET AND STATE (equity lens)
# WHY: A core public-sector question -- is the program equally
# effective across income groups and regions, or are some being
# left behind? This directly feeds the "resource allocation"
# objective in the problem statement.
# =================================================================
fig, ax = plt.subplots(figsize=(10, 6))
order = df.groupby("Income_Bracket")["Outcome_Score"].median().sort_values(ascending=False).index
sns.boxplot(data=df, x="Income_Bracket", y="Outcome_Score", order=order, ax=ax)
ax.set_title("Outcome Score Distribution by Income Bracket")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("reports/day2_correlation_heatmap.png", dpi=150)
plt.close()

state_outcome = df.groupby("State").agg(
    avg_outcome=("Outcome_Score", "mean"),
    total_disbursed=("Total_Benefit_Amount", "sum"),
    beneficiaries=("Beneficiary_ID", "nunique")
).sort_values("avg_outcome", ascending=False)
state_outcome.to_csv("reports/day2_state_outcome_summary.csv", index=True)
fig, ax = plt.subplots(figsize=(10, 6))
state_outcome["avg_outcome"].sort_values().plot(kind="barh", ax=ax, color="#2980b9")
ax.set_title("Average Outcome Score by State")
ax.set_xlabel("Average Outcome Score")
plt.tight_layout()
plt.savefig("reports/day2_outcome_by_state.png", dpi=150)
plt.close()

# =================================================================
# STEP 8: STATISTICAL SIGNIFICANCE TEST
# WHY: A visual difference isn't proof of a real effect. We run a
# simple ANOVA to check whether the outcome-score difference across
# income brackets is statistically significant, or could be due to
# random chance -- standard practice before making policy claims.
# =================================================================
groups = [g["Outcome_Score"].values for _, g in df.groupby("Income_Bracket")]
f_stat, p_val = stats.f_oneway(*groups)
print(f"\nSTEP 8 - ANOVA test (Outcome Score across Income Brackets): F={f_stat:.2f}, p-value={p_val:.5f}")
sig_text = "statistically significant (p < 0.05)" if p_val < 0.05 else "not statistically significant (p >= 0.05)"
print("Interpretation: The difference in outcome scores across income brackets is", sig_text)

with open("reports/day2_anova_result.txt", "w") as f:
     f.write(f"ANOVA F-statistic: {f_stat:.3f}\np-value: {p_val:.5f}\nConclusion: {sig_text}\n")

print("\nDay 2 EDA completed successfully!")
print("Reports and charts are saved in the 'reports' folder.")