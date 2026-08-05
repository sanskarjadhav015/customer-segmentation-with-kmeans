import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Customer Segmentation AI",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="auto"
)

# Custom CSS Styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        color: #f8fafc;
    }

    h1, h2, h3 {
        color: #38bdf8 !important;
        text-align: center;
        font-family: 'Inter', sans-serif;
    }

    label {
        color: #cbd5e1 !important;
        font-weight: 600;
    }

    .stButton > button {
        background: linear-gradient(90deg, #2563eb, #38bdf8) !important;
        color: white !important;
        border-radius: 12px !important;
        padding: 12px 24px !important;
        font-size: 18px !important;
        border: none !important;
        font-weight: bold !important;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(56, 189, 248, 0.3);
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, #1d4ed8, #0ea5e9) !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(56, 189, 248, 0.5);
    }

    .metric-badge {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid #38bdf8;
        border-radius: 12px;
        padding: 10px;
        text-align: center;
        margin-bottom: 20px;
    }

    a {
        color: #38bdf8 !important;
        font-weight: 600;
        text-decoration: none;
    }
    a:hover {
        text-decoration: underline;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load model pipeline with caching
@st.cache_resource
def load_pipeline():
    with open("kmeans.pkl", "rb") as f:
        data = pickle.load(f)
    return data

pipeline = load_pipeline()

# Handle backward compatibility if old pickle format is present
if isinstance(pipeline, dict):
    kmeans = pipeline['kmeans']
    scaler = pipeline['scaler']
    feature_cols = pipeline['feature_cols']
    cluster_labels = pipeline['cluster_labels']
    cluster_colors = pipeline.get('cluster_colors', {
        0: "#f59e0b",
        1: "#10b981",
        2: "#ec4899",
        3: "#3b82f6",
        4: "#8b5cf6"
    })
    silhouette_val = pipeline.get('silhouette_score', 0.5547)
    df_sample = pipeline.get('df_sample', None)
else:
    # Fallback for plain KMeans model
    kmeans = pipeline
    scaler = None
    feature_cols = ['Annual Income (k$)', 'Spending Score (1-100)']
    cluster_labels = {
        0: "Low Income – Low Spending",
        1: "High Income – High Spending",
        2: "Young Low Income – High Spending"
    }
    cluster_colors = {0: "#ffd6a5", 1: "#caffbf", 2: "#9bf6ff"}
    silhouette_val = 0.34
    df_sample = None

# Header Section
st.markdown(
    """
    <h1 style='
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;'>
    Customer Segmentation Using K-Means
    </h1>

    <p style='text-align:center; color:#94a3b8; font-size:16px;'>
    AI-powered Customer Analytics & Clustering System
    </p>
    """,
    unsafe_allow_html=True
)

# Performance Metric Badge
st.markdown(
    f"""
    <div class="metric-badge">
        <span style="color:#94a3b8; font-size:14px;">Optimal Clusters: <b>5</b> | Model Silhouette Score: </span>
        <span style="color:#10b981; font-weight:bold; font-size:16px;">{silhouette_val:.4f}</span>
        <span style="color:#94a3b8; font-size:12px;"> (StandardScaler Normalized)</span>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# Input Section
st.subheader("🧾 Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.radio("Gender", ("Male", "Female"))
    age = st.slider("Age", 18, 70, 30)

with col2:
    income = st.slider("Annual Income (k$)", 10, 150, 50)
    score = st.slider("Spending Score (1–100)", 1, 100, 50)

st.markdown("---")

# Prediction Trigger
if st.button("🔍 Predict Customer Segment"):
    # Construct input dataframe matching exact feature names
    if scaler is not None:
        input_df = pd.DataFrame([[income, score]], columns=feature_cols)
        input_scaled = scaler.transform(input_df)
        cluster = kmeans.predict(input_scaled)[0]
    else:
        # Fallback if unscaled
        gender_val = 1 if gender == "Male" else 0
        input_data = np.array([[gender_val, age, income, score]])
        cluster = kmeans.predict(input_data)[0]

    segment = cluster_labels.get(cluster, "Unknown Segment")
    bg_color = cluster_colors.get(cluster, "#3b82f6")

    # Display Prediction Result Card
    st.markdown(
        f"""
        <div style="
            background:{bg_color}22;
            border: 2px solid {bg_color};
            padding: 25px;
            border-radius: 18px;
            text-align: center;
            box-shadow: 0 8px 25px rgba(0,0,0,0.4);
            margin-top: 20px;
            margin-bottom: 25px;">
            <h3 style="color:#94a3b8; margin-bottom:5px;">🎯 Predicted Customer Segment</h3>
            <h2 style="color:{bg_color} !important; font-size:24px; font-weight:700;">{segment}</h2>
            <p style="font-size:16px; color:#cbd5e1;">Cluster ID: <b>{cluster}</b></p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Live Customer Position Scatter Plot
    st.subheader("📊 Customer Segmentation Landscape")

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')

    # Plot existing dataset clusters if available
    if df_sample is not None and 'cluster' in df_sample.columns:
        for c_id in sorted(df_sample['cluster'].unique()):
            c_data = df_sample[df_sample['cluster'] == c_id]
            c_color = cluster_colors.get(c_id, '#94a3b8')
            c_label = cluster_labels.get(c_id, f"Cluster {c_id}").split(" (")[0]
            ax.scatter(
                c_data['Annual Income (k$)'], 
                c_data['Spending Score (1-100)'],
                c=c_color, 
                label=c_label, 
                alpha=0.6, 
                edgecolors='none', 
                s=50
            )

    # Plot Cluster Centroids in original scale
    if scaler is not None:
        centroids_orig = scaler.inverse_transform(kmeans.cluster_centers_)
        ax.scatter(
            centroids_orig[:, 0], 
            centroids_orig[:, 1], 
            s=180, 
            c='white', 
            marker='X', 
            edgecolors='black', 
            linewidths=1.5,
            label='Cluster Centroids',
            zorder=4
        )

    # Highlight current predicted customer position
    ax.scatter(
        income, 
        score, 
        s=300, 
        c=bg_color, 
        marker='*', 
        edgecolors='white', 
        linewidths=2, 
        label='Current Customer', 
        zorder=5
    )

    ax.set_xlabel("Annual Income (k$)", color='#e2e8f0', fontsize=12)
    ax.set_ylabel("Spending Score (1–100)", color='#e2e8f0', fontsize=12)
    ax.set_title("Customer Position vs. Market Clusters", color='#38bdf8', fontsize=14, pad=12)
    ax.tick_params(colors='#94a3b8')

    # Style grid and spines
    ax.grid(True, linestyle='--', alpha=0.3, color='#475569')
    for spine in ax.spines.values():
        spine.set_color('#475569')

    ax.legend(facecolor='#0f172a', edgecolor='#38bdf8', labelcolor='#e2e8f0', fontsize=9, loc='upper left', bbox_to_anchor=(1, 1))

    st.pyplot(fig)
    plt.close(fig)

# Footer Section
st.markdown("<br><hr style='border-color:#334155;'>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#64748b; font-size:14px;'>"
    "Built by <b>Sanskar Jadhav</b> | "
    "<a href='https://mern-portfolio-dun.vercel.app/' target='_blank'>🌐 Portfolio</a> | "
    "<a href='https://github.com/sanskarjadhav015' target='_blank'>💻 GitHub</a> | "
    "<a href='https://www.linkedin.com/in/jadhav-sanskar-kishor-722a52258' target='_blank'> 🔗 LinkedIn</a>"
    "</p>",
    unsafe_allow_html=True
)
