"""
=================================================================
DAY 1: DATA INTEGRATION AND PREPROCESSING (ETL)
=================================================================
GOAL: Take the messy raw extract and turn it into a clean,
analysis-ready "master dataset" organised as a STAR SCHEMA
(one central FACT table + several DIMENSION tables). This is the
industry-standard way government/BI teams structure data so that
Power BI / Tableau can build fast, flexible dashboards on top of it.

WHY A STAR SCHEMA?
- The FACT table holds only measurable numbers (money disbursed,
  outcome scores, counts) plus foreign keys.
- The DIMENSION tables hold descriptive attributes (who, where, what
  program, what time) that we group/filter/slice by.
- This avoids repeating text data (e.g. "Tamil Nadu", "South") on
  every single row -- which is what a flat spreadsheet does -- and
  is exactly what Power Query in Excel / Power BI expects when you
  build relationships between tables.
=================================================================
"""

# ---- Import the libraries we need -----------------------------
import pandas as pd            # for reading/cleaning/reshaping tabular data
import numpy as np             # for numeric operations and NaN handling
import re                      # for text pattern cleaning (regex)

# ---- Step 0: Load the raw file ---------------------------------
# In real use, this would be the actual MasterGovernment&_Public_Sector_Data.xlsx.
# Here we load the synthetic "raw" file we generated to mimic it.
RAW_PATH = "dataset/Master_Social_Program_Cleaned.xlsx"
df = pd.read_excel(RAW_PATH)                      # read the Excel sheet into a DataFrame (a table in Python)
print("STEP 0 - Raw data loaded. Shape:", df.shape)  # shape = (rows, columns) - sanity check

# =================================================================
# STEP 1: REMOVE EXACT DUPLICATE ROWS
# WHY: Duplicate rows happen from double data-entry, repeated exports,
# or system merges. If left in, they will inflate every count and
# every average we calculate later (double-counting beneficiaries).
# =================================================================
before = len(df)                                   # remember row count before removing duplicates
df = df.drop_duplicates()                           # drop rows that are 100% identical across all columns
after = len(df)
print(f"STEP 1 - Removed {before - after} exact duplicate rows. New shape: {df.shape}")

# =================================================================
# STEP 2: STANDARDISE TEXT COLUMNS (trim spaces, fix casing)
# WHY: "Male", "male", "MALE", "M" all mean the same thing to a human,
# but a computer treats them as 4 different categories. If we don't
# fix this, our group-by counts and charts will be wrong/fragmented.
# =================================================================

# 2a) Standardise Gender into exactly 3 clean categories
def clean_gender(val):
    """Map every messy spelling of gender to one of: Male, Female, Other."""
    if pd.isna(val):
        return np.nan
    v = str(val).strip().lower()          # remove spaces, make lowercase for comparison
    if v in ("m", "male"):
        return "Male"
    elif v in ("f", "female"):
        return "Female"
    else:
        return "Other"

df["Gender"] = df["Gender"].apply(clean_gender)     # apply the mapping function to every row

# 2b) Standardise State names: trim whitespace, convert to Title Case
df["State"] = df["State"].astype(str).str.strip().str.title()

# 2c) Standardise Program_Status: trim whitespace, fix casing, fix known variants
def clean_status(val):
    v = str(val).strip().lower()
    if "complete" in v:
        return "Completed"
    elif "drop" in v:
        return "Dropped Out"
    elif "ongoing" in v:
        return "Ongoing"
    return val.title()

df["Program_Status"] = df["Program_Status"].apply(clean_status)

print("STEP 2 - Text columns standardised. Example Gender values:", df["Gender"].unique())
print("STEP 2 - Example Program_Status values:", df["Program_Status"].unique())

# =================================================================
# STEP 3: PARSE INCONSISTENT DATE FORMATS INTO ONE STANDARD FORMAT
# WHY: Different regional offices exported dates as "2023-05-01",
# "01/05/2023" and "01-May-2023". Excel/BI tools need ONE consistent
# datetime type to do any time-based analysis (trends by year/month).
# pandas' `dayfirst`/format guessing can misread these, so we try
# multiple known formats explicitly, safest for government DD/MM data.
# =================================================================
def parse_mixed_date(val):
    """Try each known raw format in turn until one works."""
    if pd.isna(val):
        return pd.NaT                      # NaT = pandas' 'missing date' marker
    val = str(val).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y"):
        try:
            return pd.to_datetime(val, format=fmt)
        except ValueError:
            continue
    return pd.to_datetime(val, errors="coerce")   # last resort: let pandas guess, else NaT

df["Enrollment_Date"] = df["Enrollment_Date"].apply(parse_mixed_date)
df["Last_Disbursement_Date"] = pd.to_datetime(df["Last_Disbursement_Date"], errors="coerce")

print("STEP 3 - Dates parsed. Nulls after parsing:",
      df["Enrollment_Date"].isna().sum(), "/", len(df))

# =================================================================
# STEP 4: FIX / REMOVE INVALID AND OUTLIER VALUES
# WHY: Age of 150 or -5, or a benefit amount of -500 or 50,00,000 are
# impossible / data-entry errors, not genuine extreme cases. Leaving
# them in would badly distort averages, regression models, and charts.
# We use domain-reasonable bounds (Age 0-100, Benefit amount >= 0 and
# below a generous cap) rather than blindly using IQR, because a
# government welfare context has known real-world limits.
# =================================================================
before_age = df["Age"].isna().sum()
df.loc[(df["Age"] < 0) | (df["Age"] > 100), "Age"] = np.nan   # impossible ages -> missing
print(f"STEP 4 - Invalid ages converted to NaN. NaNs before: {before_age}, after: {df['Age'].isna().sum()}")

df.loc[df["Total_Benefit_Amount"] < 0, "Total_Benefit_Amount"] = np.nan       # negative money impossible
cap = df["Total_Benefit_Amount"].quantile(0.999)                              # generous statistical cap
df.loc[df["Total_Benefit_Amount"] > cap, "Total_Benefit_Amount"] = np.nan     # extreme outlier -> missing
print(f"STEP 4 - Benefit amount cap used: {cap:,.0f}")

# =================================================================
# STEP 5: HANDLE MISSING VALUES (IMPUTATION)
# WHY: Simply deleting every row with any missing value would throw
# away good data in other columns (wasteful). Instead we impute
# sensibly, matching the data type and business meaning of each field:
#   - Numeric, roughly symmetric  -> median (robust to outliers)
#   - Categorical                 -> mode (most frequent category) or
#                                     an explicit "Not Reported" label
# We NEVER impute the outcome/target-like fields silently without
# flagging, so we create an "was_imputed" flag for auditability --
# a standard government-analytics practice for transparency.
# =================================================================
df["Age_was_imputed"] = df["Age"].isna()
df["Age"] = df["Age"].fillna(df["Age"].median())

df["Outcome_Score_was_imputed"] = df["Outcome_Score"].isna()
df["Outcome_Score"] = df["Outcome_Score"].fillna(df["Outcome_Score"].median())

df["Total_Benefit_Amount"] = df["Total_Benefit_Amount"].fillna(df["Total_Benefit_Amount"].median())

df["Satisfaction_Rating"] = df["Satisfaction_Rating"].fillna(df["Satisfaction_Rating"].median())

df["Education_Level"] = df["Education_Level"].fillna("Not Reported")
df["Income_Bracket"] = df["Income_Bracket"].fillna("Not Reported")

print("STEP 5 - Missing values imputed. Remaining NaNs per column:")
print(df.isna().sum()[df.isna().sum() > 0])

# =================================================================
# STEP 6: FEATURE ENGINEERING (derive useful analysis columns)
# WHY: Raw columns alone don't answer "how long were people enrolled"
# or "which age group" -- these derived fields make later EDA,
# segmentation, and dashboard slicing much easier and are standard
# practice before loading into Power BI.
# =================================================================
df["Enrollment_Year"] = df["Enrollment_Date"].dt.year
df["Enrollment_Quarter"] = df["Enrollment_Date"].dt.quarter
df["Enrollment_Month"] = df["Enrollment_Date"].dt.month

# Tenure = how many days between enrollment and last disbursement (proxy for engagement duration)
df["Program_Tenure_Days"] = (df["Last_Disbursement_Date"] - df["Enrollment_Date"]).dt.days
df.loc[df["Program_Tenure_Days"] < 0, "Program_Tenure_Days"] = np.nan  # guard against bad data
df["Program_Tenure_Days"] = df["Program_Tenure_Days"].fillna(df["Program_Tenure_Days"].median())

# Age Group bucket - common government reporting standard
bins = [0, 18, 30, 45, 60, 100]
labels = ["Below 18", "18-30", "31-45", "46-60", "60+"]
df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels, right=True)

# Average benefit per disbursement -> useful efficiency metric
df["Avg_Benefit_Per_Disbursement"] = (df["Total_Benefit_Amount"] / df["No_of_Disbursements"]).round(2)

print("STEP 6 - Derived columns added:",
      ["Enrollment_Year", "Enrollment_Quarter", "Enrollment_Month",
       "Program_Tenure_Days", "Age_Group", "Avg_Benefit_Per_Disbursement"])

# =================================================================
# STEP 7: BUILD THE STAR SCHEMA (fact + dimension tables)
# WHY: Splitting the flat table into fact + dimensions removes
# repeated text, keeps the model efficient, and matches what a
# Power BI / Tableau data model expects for relationships and
# performant slicing/dicing on large datasets.
# =================================================================

# ---- Dim_Beneficiary: one row per unique beneficiary profile ----
dim_beneficiary = (
    df[["Beneficiary_ID", "Age", "Age_Group", "Gender", "Education_Level",
        "Employment_Status", "Household_Size", "Income_Bracket",
        "Disability_Status", "Caste_Category"]]
    .drop_duplicates(subset="Beneficiary_ID")
    .reset_index(drop=True)
)

# ---- Dim_Program: one row per unique program ----
dim_program = (
    df[["Program_Code", "Program_Category", "Benefit_Type"]]
    .drop_duplicates(subset="Program_Code")
    .reset_index(drop=True)
)
dim_program.insert(0, "Program_ID", range(1, len(dim_program) + 1))

# ---- Dim_Region: one row per unique State/Zone/Urban-Rural combo ----
dim_region = (
    df[["State", "Zone", "Urban_Rural"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
dim_region.insert(0, "Region_ID", range(1, len(dim_region) + 1))

# ---- Dim_Time: one row per unique enrollment date ----
dim_time = (
    df[["Enrollment_Date", "Enrollment_Year", "Enrollment_Quarter", "Enrollment_Month"]]
    .drop_duplicates(subset="Enrollment_Date")
    .reset_index(drop=True)
)
dim_time.insert(0, "Date_ID", range(1, len(dim_time) + 1))
dim_time = dim_time.rename(columns={"Enrollment_Date": "Date"})

# ---- Fact_Enrollment: the numeric/measurable core table ----
fact = df.merge(dim_program, on=["Program_Code", "Program_Category", "Benefit_Type"], how="left")
fact = fact.merge(dim_region, on=["State", "Zone", "Urban_Rural"], how="left")
fact = fact.merge(dim_time.rename(columns={"Date": "Enrollment_Date"}),
                   on=["Enrollment_Date", "Enrollment_Year", "Enrollment_Quarter", "Enrollment_Month"],
                   how="left")

fact_enrollment = fact[[
    "Beneficiary_ID", "Program_ID", "Region_ID", "Date_ID",
    "Last_Disbursement_Date", "Program_Status", "No_of_Disbursements",
    "Total_Benefit_Amount", "Avg_Benefit_Per_Disbursement",
    "Program_Tenure_Days", "Outcome_Score", "Satisfaction_Rating",
    "Age_was_imputed", "Outcome_Score_was_imputed"
]].reset_index(drop=True)
fact_enrollment.insert(0, "Enrollment_ID", range(1, len(fact_enrollment) + 1))

print("\nSTEP 7 - Star schema built:")
print("  fact_enrollment :", fact_enrollment.shape)
print("  dim_beneficiary :", dim_beneficiary.shape)
print("  dim_program     :", dim_program.shape)
print("  dim_region      :", dim_region.shape)
print("  dim_time        :", dim_time.shape)

# =================================================================
# STEP 8: DATA QUALITY VALIDATION CHECKS
# WHY: Before handing data to stakeholders/dashboards, we verify
# referential integrity (every foreign key exists in its dimension)
# and that no unexpected nulls slipped through -- standard practice
# before "publishing" a dataset.
# =================================================================
assert fact_enrollment["Program_ID"].isin(dim_program["Program_ID"]).all(), "Broken Program_ID FK!"
assert fact_enrollment["Region_ID"].isin(dim_region["Region_ID"]).all(), "Broken Region_ID FK!"
assert fact_enrollment["Date_ID"].isin(dim_time["Date_ID"]).all(), "Broken Date_ID FK!"
assert fact_enrollment["Beneficiary_ID"].isin(dim_beneficiary["Beneficiary_ID"]).all(), "Broken Beneficiary_ID FK!"
print("STEP 8 - Referential integrity checks PASSED.")

# =================================================================
# STEP 9: EXPORT THE CLEAN, ANALYSIS-READY MASTER DATASET
# One Excel workbook, multiple sheets = the star schema, ready to be
# loaded into Power BI / Tableau / used directly with pandas.
# ===========================================================
# =================================================================
# STEP 9: EXPORT THE CLEAN DATASET
# =================================================================

OUT_PATH = "output/Master_Social_Program_Cleaned.xlsx"

with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
    fact_enrollment.to_excel(writer, sheet_name="Fact_Enrollment", index=False)
    dim_beneficiary.to_excel(writer, sheet_name="Dim_Beneficiary", index=False)
    dim_program.to_excel(writer, sheet_name="Dim_Program", index=False)
    dim_region.to_excel(writer, sheet_name="Dim_Region", index=False)
    dim_time.to_excel(writer, sheet_name="Dim_Time", index=False)

print(f"\nSTEP 9 - Clean master dataset exported to: {OUT_PATH}")
# Also save a single flat "analysis view" (fact joined with dimensions) --
# handy for quick pandas EDA in Day 2 without repeated merges.
flat = (fact_enrollment
        .merge(dim_beneficiary, on="Beneficiary_ID", how="left")
        .merge(dim_program, on="Program_ID", how="left")
        .merge(dim_region, on="Region_ID", how="left")
        .merge(dim_time, on="Date_ID", how="left"))
flat.to_csv("output/analysis_flat_view.csv", index=False)
print("Flat analysis view (for Day 2/3) saved to analysis_flat_view.csv, shape:", flat.shape)
