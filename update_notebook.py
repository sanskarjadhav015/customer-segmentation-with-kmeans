import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Customer Segmentation using K-Means Clustering\n",
    "**Author**: Sanskar Jadhav  \n",
    "**Objective**: Perform unsupervised customer segmentation on the Mall Customers dataset using K-Means clustering with feature normalization (`StandardScaler`) and Silhouette Score evaluation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import pickle\n",
    "from sklearn.cluster import KMeans\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.metrics import silhouette_score"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Load and Inspect Dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "metadata": {},
   "outputs": [],
   "source": [
    "df = pd.read_csv('Mall_Customers.csv')\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Preprocessing & Feature Scaling\n",
    "We encode categorical features (`Gender`) and apply `StandardScaler` to ensure Euclidean distance calculations in K-Means are unbiased by feature magnitude scales."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "metadata": {},
   "outputs": [],
   "source": [
    "df['Gender_Encoded'] = df['Gender'].map({'Male': 1, 'Female': 0})\n",
    "\n",
    "feature_cols = ['Annual Income (k$)', 'Spending Score (1-100)']\n",
    "X = df[feature_cols]\n",
    "\n",
    "scaler = StandardScaler()\n",
    "X_scaled = scaler.fit_transform(X)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Optimal K Selection: Elbow Method & Silhouette Analysis"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "metadata": {},
   "outputs": [],
   "source": [
    "sse = []\n",
    "silhouette_scores = []\n",
    "k_range = range(2, 9)\n",
    "\n",
    "for k in k_range:\n",
    "    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)\n",
    "    labels = kmeans.fit_predict(X_scaled)\n",
    "    sse.append(kmeans.inertia_)\n",
    "    score = silhouette_score(X_scaled, labels)\n",
    "    silhouette_scores.append(score)\n",
    "    print(f'K={k}: SSE={kmeans.inertia_:.2f}, Silhouette Score={score:.4f}')\n",
    "\n",
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
    "ax1.plot(k_range, sse, marker='o', color='#38bdf8')\n",
    "ax1.set_xlabel('Number of Clusters (K)')\n",
    "ax1.set_ylabel('Inertia (SSE)')\n",
    "ax1.set_title('Elbow Method')\n",
    "ax1.grid(True)\n",
    "\n",
    "ax2.plot(k_range, silhouette_scores, marker='s', color='#10b981')\n",
    "ax2.set_xlabel('Number of Clusters (K)')\n",
    "ax2.set_ylabel('Silhouette Score')\n",
    "ax2.set_title('Silhouette Analysis (Peak at K=5)')\n",
    "ax2.grid(True)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Train Final Model (K=5)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "metadata": {},
   "outputs": [],
   "source": [
    "best_k = 5\n",
    "kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)\n",
    "df['cluster'] = kmeans.fit_predict(X_scaled)\n",
    "\n",
    "final_silhouette = silhouette_score(X_scaled, df['cluster'])\n",
    "print(f'Final Model Silhouette Score: {final_silhouette:.4f}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Cluster Visualization & Mapping"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "metadata": {},
   "outputs": [],
   "source": [
    "centroids_orig = scaler.inverse_transform(kmeans.cluster_centers_)\n",
    "\n",
    "cluster_labels = {\n",
    "    0: \"Average Income – Average Spending (Standard)\",\n",
    "    1: \"High Income – High Spending (Target / VIP)\",\n",
    "    2: \"Low Income – High Spending (Careless / Spenders)\",\n",
    "    3: \"High Income – Low Spending (Careful / Savers)\",\n",
    "    4: \"Low Income – Low Spending (Sensible / Budget)\"\n",
    "}\n",
    "\n",
    "plt.figure(figsize=(10, 6))\n",
    "colors = ['#f59e0b', '#10b981', '#ec4899', '#3b82f6', '#8b5cf6']\n",
    "\n",
    "for c_id in range(best_k):\n",
    "    c_data = df[df['cluster'] == c_id]\n",
    "    plt.scatter(c_data['Annual Income (k$)'], c_data['Spending Score (1-100)'], \n",
    "                c=colors[c_id], label=f'Cluster {c_id}: {cluster_labels[c_id]}', s=60, alpha=0.8)\n",
    "\n",
    "plt.scatter(centroids_orig[:, 0], centroids_orig[:, 1], s=200, c='black', marker='X', label='Centroids')\n",
    "plt.xlabel('Annual Income (k$)')\n",
    "plt.ylabel('Spending Score (1-100)')\n",
    "plt.title('Customer Segmentation - 5 K-Means Clusters')\n",
    "plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')\n",
    "plt.grid(True)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Save Model Artifact"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "metadata": {},
   "outputs": [],
   "source": [
    "model_dict = {\n",
    "    'kmeans': kmeans,\n",
    "    'scaler': scaler,\n",
    "    'feature_cols': feature_cols,\n",
    "    'cluster_labels': cluster_labels,\n",
    "    'cluster_colors': {0: '#f59e0b', 1: '#10b981', 2: '#ec4899', 3: '#3b82f6', 4: '#8b5cf6'},\n",
    "    'silhouette_score': final_silhouette,\n",
    "    'df_sample': df[['Annual Income (k$)', 'Spending Score (1-100)', 'cluster']]\n",
    "}\n",
    "\n",
    "with open('kmeans.pkl', 'wb') as f:\n",
    "    pickle.dump(model_dict, f)\n",
    "\n",
    "print('Pipeline artifact kmeans.pkl saved successfully!')"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}

with open('customer_clustering.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

print('customer_clustering.ipynb successfully updated!')
