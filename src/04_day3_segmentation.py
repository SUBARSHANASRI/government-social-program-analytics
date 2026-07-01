"""
=================================================================
DAY 3: BENEFICIARY SEGMENTATION (RFM -> adapted to RFE)
=================================================================
WHY RFM (as-is) IS NOT A GOOD FIT HERE:
Classic RFM segments RETAIL CUSTOMERS using:
    R = Recency     -> days since last PURCHASE
    F = Frequency    -> number of PURCHASES
    M = Monetary      -> total money SPENT BY the customer

That model assumes a voluntary, repeat, transactional relationship
where "spending more/buying more often" = "a better customer".

In a social welfare program, none of that logic transfers cleanly:
  - Beneficiaries do not "spend" money -- the government DISBURSES
    money TO them. High "Monetary" value doesn't mean a "good"
    beneficiary; it might just mean a costly, large household.
  - "Frequency" of disbursement is often set by program rules
    (e.g. quarterly pension), not by beneficiary choice/engagement.
  - The real question for a public program isn't "who spends the
    most" but "who is actively engaged AND actually benefiting".

ADAPTED FRAMEWORK USED HERE: R-F-E (Recency - Frequency - Engagement)
    R = Recency    -> days since last disbursement (still relevant:
                       measures whether the beneficiary is still active)
    F = Frequency  -> number of disbursements received (still relevant:
                       measures continuity of program engagement)
    E = Engagement/Effectiveness -> Outcome_Score (replaces "Monetary").
                       This flips the lens from "money movement" to
                       "impact achieved" -- the actual objective stated
                       in the problem brief (beneficiary success rate,
                       long-term societal impact).

This RFE approach is a well-established adaptation used in public-
sector and non-profit analytics (sometimes called "RFE" or "RFV -
Recency Frequency Value" segmentation) specifically because it swaps
the profit-driven "Monetary" axis for a mission-driven "impact" axis.
=================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

plt.style.use("seaborn-v0_8-whitegrid")

df = pd.read_csv("output/analysis_flat_view.csv",
                 parse_dates=["Date", "Last_Disbursement_Date"])
# =================================================================
# STEP 1: Build the R-F-E table at the BENEFICIARY level
# WHY: Segmentation should describe a PERSON, not an individual
# enrollment row, so we aggregate up in case of multiple enrollments.
# =================================================================
snapshot_date = df["Last_Disbursement_Date"].max() + pd.Timedelta(days=1)  # reference "today"

rfe = df.groupby("Beneficiary_ID").agg(
    Recency_Days=("Last_Disbursement_Date", lambda x: (snapshot_date - x.max()).days),
    Frequency=("No_of_Disbursements", "sum"),
    Engagement_Score=("Outcome_Score", "mean")   # average program outcome/impact score
).reset_index()

print("STEP 1 - R-F-E table built. Shape:", rfe.shape)
print(rfe.describe().round(1))

# =================================================================
# STEP 2: Score each dimension into quartiles (classic RFM-style scoring)
# WHY: Quartile scoring (1-4) is the standard, explainable way to turn
# continuous R/F/E values into a simple combined segment label that
# non-technical stakeholders (program officers) can read at a glance.
# For Recency, LOWER days = BETTER, so scoring is reversed.
# =================================================================
rfe["R_Score"] = pd.qcut(rfe["Recency_Days"], 4, labels=[4, 3, 2, 1]).astype(int)   # low recency days = 4 (best)
rfe["F_Score"] = pd.qcut(rfe["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
rfe["E_Score"] = pd.qcut(rfe["Engagement_Score"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
rfe["RFE_Score"] = rfe["R_Score"].astype(str) + rfe["F_Score"].astype(str) + rfe["E_Score"].astype(str)
rfe["RFE_Sum"] = rfe["R_Score"] + rfe["F_Score"] + rfe["E_Score"]

# Business-friendly labels from the summed score (3-12 range)
def label_segment(s):
    if s >= 10:
        return "Champion Beneficiary"       # highly active, frequent, high impact
    elif s >= 8:
        return "Steady Performer"           # solid engagement and outcomes
    elif s >= 6:
        return "At-Risk / Needs Support"    # engagement or outcomes slipping
    else:
        return "Disengaged / High Priority for Intervention"

rfe["Segment"] = rfe["RFE_Sum"].apply(label_segment)
print("\nSTEP 2 - Rule-based RFE segment counts:\n", rfe["Segment"].value_counts())

# =================================================================
# STEP 3: K-MEANS CLUSTERING as a data-driven cross-check
# WHY: Rule-based quartile scoring is simple but arbitrary at the
# boundaries. K-Means finds natural groupings directly from the data,
# giving us a second, statistically-driven segmentation to validate
# (or refine) the business-rule segments above.
# =================================================================
features = rfe[["Recency_Days", "Frequency", "Engagement_Score"]]
scaler = StandardScaler()                      # scale features so no single axis dominates distance calc
scaled = scaler.fit_transform(features)

# Use the Elbow Method + Silhouette Score to choose the right number of clusters
inertias, sil_scores = [], []
K_range = range(2, 8)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(list(K_range), inertias, marker="o", color="#2980b9")
axes[0].set_title("Elbow Method (Inertia vs k)")
axes[0].set_xlabel("Number of clusters (k)"); axes[0].set_ylabel("Inertia")
axes[1].plot(list(K_range), sil_scores, marker="o", color="#27ae60")
axes[1].set_title("Silhouette Score vs k")
axes[1].set_xlabel("Number of clusters (k)"); axes[1].set_ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig("reports/day3_kmeans_k_selection.png", dpi=150)
plt.close()

best_k = list(K_range)[int(np.argmax(sil_scores))]
print(f"\nSTEP 3 - Best k chosen by silhouette score: {best_k}")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
rfe["KMeans_Cluster"] = kmeans.fit_predict(scaled)

cluster_profile = rfe.groupby("KMeans_Cluster")[["Recency_Days", "Frequency", "Engagement_Score"]].mean().round(1)
cluster_profile["Beneficiary_Count"] = rfe["KMeans_Cluster"].value_counts().sort_index()
print("\nSTEP 3 - K-Means cluster profile (average values):\n", cluster_profile)
cluster_profile.to_csv("reports/day3_kmeans_cluster_profile.csv")

# =================================================================
# STEP 4: VISUALS -- segment sizes and 3D-style scatter of RFE space
# =================================================================
fig, ax = plt.subplots(figsize=(8, 5))
order = rfe["Segment"].value_counts().index
sns.countplot(data=rfe, y="Segment", order=order, ax=ax, palette="Set2")
ax.set_title("Beneficiary Count by Rule-Based RFE Segment")
plt.tight_layout()
plt.savefig("reports/day3_rfe_segment_counts.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(9, 7))
scatter = ax.scatter(rfe["Frequency"], rfe["Engagement_Score"], c=rfe["KMeans_Cluster"],
                      cmap="Set2", s=25, alpha=0.7)
ax.set_xlabel("Frequency (Total Disbursements Received)")
ax.set_ylabel("Engagement Score (Average Outcome Score)")
ax.set_title(f"K-Means Clusters (k={best_k}) in Frequency vs Engagement Space")
legend1 = ax.legend(*scatter.legend_elements(), title="Cluster")
ax.add_artist(legend1)
plt.tight_layout()
plt.savefig("reports/day3_kmeans_scatter.png", dpi=150)
plt.close()

# Heatmap of average RFE values by rule-based segment (easy stakeholder read)
seg_summary = rfe.groupby("Segment")[["Recency_Days", "Frequency", "Engagement_Score"]].mean().round(1)
seg_summary = seg_summary.reindex(["Champion Beneficiary", "Steady Performer",
                                    "At-Risk / Needs Support", "Disengaged / High Priority for Intervention"])
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(seg_summary, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax)
ax.set_title("Average R / F / E Values per Segment")
plt.tight_layout()
plt.savefig("reports/day3_segment_heatmap.png", dpi=150)
plt.close()

seg_summary["Beneficiary_Count"] = rfe["Segment"].value_counts()
seg_summary.to_csv("reports/day3_rfe_segment_summary.csv")

# =================================================================
# STEP 5: EXPORT FINAL SEGMENTED DATASET
# =================================================================
rfe.to_csv("output/beneficiary_rfe_segments.csv", index=False)
print("\nDay 3 segmentation complete. Files saved to /project/data, /project/charts, /project/reports.")
print("\nFinal segment sizes:\n", rfe["Segment"].value_counts())
