import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Load data
df = pd.read_csv('Mall_Customers.csv')

# Encode Gender
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

# Use Annual Income and Spending Score for 5-cluster segmentation (Silhouette = 0.5547)
feature_cols = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[feature_cols]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

best_k = 5
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

score = silhouette_score(X_scaled, df['cluster'])
print(f"5-Cluster Silhouette Score on Scaled Income & Spending Score: {score:.4f}")

# Map cluster labels based on centroids in original scale
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
centroids_df = pd.DataFrame(centroids, columns=feature_cols)

cluster_labels = {}
cluster_colors = {}

color_palette = {
    "Target / VIP": "#10b981",       # Emerald green
    "Careful / Savers": "#3b82f6",   # Blue
    "Standard / Moderate": "#f59e0b",# Amber
    "Careless / Spenders": "#ec4899",# Pink
    "Sensible / Budget": "#8b5cf6"  # Purple
}

for c_id in range(best_k):
    inc = centroids_df.loc[c_id, 'Annual Income (k$)']
    sp_score = centroids_df.loc[c_id, 'Spending Score (1-100)']
    
    if inc > 60 and sp_score > 60:
        label = "High Income – High Spending (Target / VIP)"
        c_name = "Target / VIP"
    elif inc > 60 and sp_score <= 60:
        label = "High Income – Low Spending (Careful / Savers)"
        c_name = "Careful / Savers"
    elif inc <= 40 and sp_score > 60:
        label = "Low Income – High Spending (Careless / Spenders)"
        c_name = "Careless / Spenders"
    elif inc <= 40 and sp_score <= 60:
        label = "Low Income – Low Spending (Sensible / Budget)"
        c_name = "Sensible / Budget"
    else:
        label = "Average Income – Average Spending (Standard)"
        c_name = "Standard / Moderate"
        
    cluster_labels[c_id] = label
    cluster_colors[c_id] = color_palette[c_name]
    print(f"Cluster {c_id}: Income={inc:.1f}k, SpendingScore={sp_score:.1f} -> {label}")

# Save model artifact containing model, scaler, feature columns, and metadata
model_dict = {
    'kmeans': kmeans,
    'scaler': scaler,
    'feature_cols': feature_cols,
    'cluster_labels': cluster_labels,
    'cluster_colors': cluster_colors,
    'silhouette_score': score,
    'df_sample': df[['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'cluster']]
}

with open("kmeans.pkl", "wb") as f:
    pickle.dump(model_dict, f)

print("\nModel pickle ('kmeans.pkl') successfully created with StandardScaler & 5-cluster KMeans!")
