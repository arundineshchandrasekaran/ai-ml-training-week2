# TASK 4 - K-MEANS CLUSTERING

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# STEP 1: CREATE OUTPUT FOLDER

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# PART 1: CREATE 300 DATA POINTS
# ==========================================

print("\n--- K-MEANS CLUSTERING ---")

X, y = make_blobs(
    n_samples=300,
    centers=4,
    random_state=7
)

print("Total Data Points:", len(X))


# ==========================================
# STEP 2: RUN K-MEANS FOR K = 2 TO 8
# ==========================================

k_values = range(2, 9)

inertia_values = []
silhouette_values = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=7,
        n_init=10
    )

    labels = model.fit_predict(X)

    inertia_values.append(model.inertia_)

    score = silhouette_score(X, labels)

    silhouette_values.append(score)

    print(
        "K:", k,
        "| Inertia:", round(model.inertia_, 2),
        "| Silhouette Score:", round(score, 4)
    )


# ==========================================
# STEP 3: PLOT ELBOW CURVE
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("K-Means Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(
    os.path.join(OUTPUT_DIR, "elbow_curve.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# STEP 4: PLOT SILHOUETTE SCORES
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    silhouette_values,
    marker="o"
)

plt.title("K-Means Silhouette Score")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(
    os.path.join(OUTPUT_DIR, "silhouette_scores.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# STEP 5: FIND BEST K
# ==========================================

best_index = np.argmax(silhouette_values)

best_k = list(k_values)[best_index]

best_score = silhouette_values[best_index]

print("\n--- BEST CLUSTER COUNT ---")

print("Best K by Silhouette:", best_k)
print("Best Silhouette Score:", round(best_score, 4))


# SAVE SILHOUETTE RESULTS

score_df = pd.DataFrame({
    "K": list(k_values),
    "Inertia": inertia_values,
    "Silhouette Score": silhouette_values
})

score_df.to_csv(
    os.path.join(OUTPUT_DIR, "kmeans_scores.csv"),
    index=False
)


# ==========================================
# STEP 6: TRAIN FINAL K-MEANS MODEL
# ==========================================

final_model = KMeans(
    n_clusters=best_k,
    random_state=7,
    n_init=10
)

final_labels = final_model.fit_predict(X)

centroids = final_model.cluster_centers_


# ==========================================
# STEP 7: PLOT FINAL CLUSTERS
# ==========================================

plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=final_labels,
    cmap="viridis",
    s=40
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

plt.title("Final K-Means Clusters")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()

plt.savefig(
    os.path.join(OUTPUT_DIR, "final_clusters.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# PART 2: MALL CUSTOMERS STYLE DATA
# ==========================================

print("\n--- MALL CUSTOMER SEGMENTATION ---")

# Create sample customer data.
# These are synthetic values, not actual Mall
# Customer dataset records.

np.random.seed(42)

customer_groups = [
    (25, 25, 40, 40), # Low income, low spending
    (25, 75, 40, 40), # Low income, high spending
    (75, 25, 40, 40), # High income, low spending
    (75, 75, 40, 40), # High income, high spending
    (50, 50, 25, 25) # Medium income, medium spending
]

customer_data = []

for income_mean, spending_mean, income_std, spending_std in customer_groups:

    for i in range(40):

        income = np.random.normal(
            income_mean,
            income_std / 4
        )

        spending = np.random.normal(
            spending_mean,
            spending_std / 4
        )

        customer_data.append([
            max(1, min(100, income)),
            max(1, min(100, spending))
        ])


customer_df = pd.DataFrame(
    customer_data,
    columns=[
        "Annual Income",
        "Spending Score"
    ]
)

print("Total Customers:", len(customer_df))


# ==========================================
# STEP 8: APPLY K-MEANS TO CUSTOMERS
# ==========================================

mall_model = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

customer_df["Cluster"] = mall_model.fit_predict(
    customer_df[["Annual Income", "Spending Score"]]
)


# ==========================================
# STEP 9: DESCRIBE CUSTOMER SEGMENTS
# ==========================================

segment_summary = customer_df.groupby("Cluster")[
    ["Annual Income", "Spending Score"]
].mean()

print("\n--- CUSTOMER SEGMENTS ---")

print(segment_summary.round(2))

for cluster, row in segment_summary.iterrows():

    income = row["Annual Income"]
    spending = row["Spending Score"]

    if income < 40 and spending < 40:
        description = "Low income and low spending customers"

    elif income < 40 and spending >= 40:
        description = "Low income and high spending customers"

    elif income >= 60 and spending < 40:
        description = "High income and low spending customers"

    elif income >= 60 and spending >= 60:
        description = "High income and high spending customers"

    else:
        description = "Medium income and medium spending customers"

    print("Cluster", cluster, ":", description)


# SAVE CUSTOMER DATA

customer_df.to_csv(
    os.path.join(OUTPUT_DIR, "mall_customer_segments.csv"),
    index=False
)


# ==========================================
# STEP 10: PLOT CUSTOMER SEGMENTS
# ==========================================

plt.figure(figsize=(9, 6))

plt.scatter(
    customer_df["Annual Income"],
    customer_df["Spending Score"],
    c=customer_df["Cluster"],
    cmap="viridis",
    s=40
)

mall_centroids = mall_model.cluster_centers_

plt.scatter(
    mall_centroids[:, 0],
    mall_centroids[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

plt.title("Mall Customer Segmentation")
plt.xlabel("Annual Income (Relative Units)")
plt.ylabel("Spending Score")
plt.legend()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mall_customer_clusters.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# FINAL RESULT
# ==========================================

print("\n===================================")
print("TASK 4 COMPLETED SUCCESSFULLY!")
print("===================================")
