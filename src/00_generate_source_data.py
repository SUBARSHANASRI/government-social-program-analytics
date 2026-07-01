"""
00_generate_source_data.py
---------------------------------------------------------------
PURPOSE (why this script exists):
The original file "MasterGovernment&_Public_Sector_Data.xlsx" was not
attached to the conversation. To let the student run a REAL, working
Day 1-3 pipeline (not just a description of one), this script builds a
synthetic but realistic "raw" social-welfare-program dataset, on purpose
containing the kinds of messiness (duplicates, missing values, mixed
date formats, inconsistent text casing, typos, outliers) that a real
government data extract would have. Day 1's ETL script then cleans it.

When the student has the real file, they simply point Day 1's script at
it instead of this generated file -- nothing else in the pipeline changes.
---------------------------------------------------------------
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# Fix the random seed so results are reproducible every time this runs
np.random.seed(42)
random.seed(42)

N = 6000  # number of beneficiary-program enrollment records to simulate

# ---------------------------------------------------------------
# 1. Reference lists used to build realistic categorical values
# ---------------------------------------------------------------
states = ["Tamil Nadu", "Maharashtra", "Uttar Pradesh", "Karnataka", "West Bengal",
          "Bihar", "Rajasthan", "Gujarat", "Kerala", "Madhya Pradesh"]

state_zone_map = {
    "Tamil Nadu": "South", "Karnataka": "South", "Kerala": "South",
    "Maharashtra": "West", "Gujarat": "West", "Rajasthan": "West",
    "Uttar Pradesh": "North", "Bihar": "East", "West Bengal": "East",
    "Madhya Pradesh": "Central"
}

programs = [
    ("PMAY", "Housing", "In-Kind Subsidy"),
    ("PMKVY", "Skill Employment", "Training + Stipend"),
    ("PM-KISAN", "Agriculture Income Support", "Cash Transfer"),
    ("Ayushman Bharat", "Health Insurance", "Insurance Coverage"),
    ("Mid-Day Meal", "Education Nutrition", "In-Kind"),
    ("NSAP Old Age Pension", "Social Pension", "Cash Transfer"),
    ("MGNREGA", "Rural Employment", "Wage Employment"),
    ("Beti Bachao Beti Padhao", "Girl Child Welfare", "Cash Incentive + Awareness"),
]

education_levels = ["Illiterate", "Primary", "Secondary", "Higher Secondary", "Graduate", "Post Graduate"]
employment_status = ["Unemployed", "Self-Employed", "Daily Wage Labour", "Salaried", "Farmer"]
income_brackets = ["Below Poverty Line", "Low Income", "Lower Middle Income", "Middle Income"]
genders_clean = ["Male", "Female", "Other"]
# messy gender variants that a real government form/data-entry system would produce
gender_variants = {"Male": ["Male", "M", "male", "MALE", "m"],
                    "Female": ["Female", "F", "female", "FEMALE", "f"],
                    "Other": ["Other", "O", "other"]}
completion_status = ["Completed", "Ongoing", "Dropped Out"]
disability_status = ["No", "Yes"]
caste_category = ["General", "OBC", "SC", "ST"]

def random_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))

start_enroll = datetime(2019, 1, 1)
end_enroll = datetime(2025, 12, 31)

rows = []
for i in range(1, N + 1):
    state = random.choice(states)
    gender_true = random.choices(genders_clean, weights=[0.51, 0.47, 0.02])[0]
    gender_display = random.choice(gender_variants[gender_true])  # inconsistent formatting on purpose

    prog_code, prog_category, benefit_type = random.choice(programs)
    age = int(np.clip(np.random.normal(38, 15), 5, 95))
    hh_size = int(np.clip(np.random.poisson(4) + 1, 1, 12))

    enroll_dt = random_date(start_enroll, end_enroll)
    # simulate THREE different date text formats coming from different regional offices
    date_fmt = random.choice(["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y"])
    enroll_dt_str = enroll_dt.strftime(date_fmt)

    status = random.choices(completion_status, weights=[0.55, 0.30, 0.15])[0]
    n_disb = np.random.poisson(6) + 1
    benefit_amt = round(float(np.clip(np.random.gamma(4, 3500), 500, 120000)), 2)

    # outcome_score: 0-100 proxy for program impact (income uplift / learning gain / health improvement)
    base_outcome = np.random.normal(58, 18)
    if status == "Completed":
        base_outcome += 12
    elif status == "Dropped Out":
        base_outcome -= 15
    outcome_score = float(np.clip(base_outcome, 0, 100))

    satisfaction = int(np.clip(np.random.normal(3.6, 1.0), 1, 5))

    last_disb_dt = enroll_dt + timedelta(days=int(np.random.uniform(30, 1500)))
    if last_disb_dt > datetime(2026, 6, 30):
        last_disb_dt = datetime(2026, 6, 30)

    rec = {
        "Beneficiary_ID": f"BEN{i:06d}",
        "Age": age,
        "Gender": gender_display,
        "State": state,
        "Zone": state_zone_map[state],
        "Urban_Rural": random.choices(["Urban", "Rural"], weights=[0.35, 0.65])[0],
        "Education_Level": random.choice(education_levels),
        "Employment_Status": random.choice(employment_status),
        "Household_Size": hh_size,
        "Income_Bracket": random.choice(income_brackets),
        "Disability_Status": random.choices(disability_status, weights=[0.92, 0.08])[0],
        "Caste_Category": random.choice(caste_category),
        "Program_Code": prog_code,
        "Program_Category": prog_category,
        "Benefit_Type": benefit_type,
        "Enrollment_Date": enroll_dt_str,
        "Program_Status": status,
        "No_of_Disbursements": int(n_disb),
        "Total_Benefit_Amount": benefit_amt,
        "Last_Disbursement_Date": last_disb_dt.strftime("%Y-%m-%d"),
        "Outcome_Score": round(outcome_score, 1),
        "Satisfaction_Rating": satisfaction,
    }
    rows.append(rec)

df = pd.DataFrame(rows)

# ---------------------------------------------------------------
# 2. Inject realistic data-quality problems (this is what Day 1 must fix)
# ---------------------------------------------------------------

# a) Missing values scattered across several columns
for col, frac in [("Age", 0.02), ("Income_Bracket", 0.03), ("Total_Benefit_Amount", 0.015),
                   ("Satisfaction_Rating", 0.04), ("Education_Level", 0.02), ("Outcome_Score", 0.01)]:
    idx = df.sample(frac=frac, random_state=1).index
    df.loc[idx, col] = np.nan

# b) Duplicate rows (simulate double data-entry / duplicate export)
dupes = df.sample(n=120, random_state=2)
df = pd.concat([df, dupes], ignore_index=True)

# c) Inconsistent text casing / stray whitespace in State column
messy_idx = df.sample(frac=0.08, random_state=3).index
df.loc[messy_idx, "State"] = df.loc[messy_idx, "State"].str.upper() + "  "

# d) A few impossible / outlier values (data entry errors)
outlier_idx = df.sample(n=15, random_state=4).index
df.loc[outlier_idx, "Age"] = np.random.choice([150, -5, 0, 999], size=15)

outlier_idx2 = df.sample(n=10, random_state=5).index
df.loc[outlier_idx2, "Total_Benefit_Amount"] = np.random.choice([-500, 5000000], size=10)

# e) Inconsistent category spelling for Program_Status
df.loc[df.sample(frac=0.01, random_state=6).index, "Program_Status"] = "completed "
df.loc[df.sample(frac=0.01, random_state=7).index, "Program_Status"] = "DROPPED OUT"

df.to_excel("dataset/Master_Social_Program_Cleaned.xlsx", index=False)
print("Raw synthetic dataset created:", df.shape)
print(df.dtypes)
