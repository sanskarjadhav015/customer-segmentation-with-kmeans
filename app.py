import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
 #imported libraries

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="auto"
)
## css stying 
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a, #1e293b);
    }

    h1, h2, h3 {
        color: #38bdf8 !important;
        text-align: center;
    }

    label {
        color: #e5e7eb !important;
        font-weight: 600;
    }

    input, select {
        background-color: #020617 !important;
        color: white !important;
        border-radius: 8px !important;
        border: 1px solid #38bdf8 !important;
    }

    .stButton > button {
        background: linear-gradient(90deg, #2563eb, #38bdf8) !important;
        color: white !important;
        border-radius: 12px !important;
        padding: 10px 24px !important;
        font-size: 16px !important;
        border: none !important;
        font-weight: bold !important;
        width: 100%;
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, #1d4ed8, #0ea5e9) !important;
    }

    a {
        color: #38bdf8 !important;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True
)

 # loading the kameans model'
kmeans = pickle.load(open("kmeans.pkl", "rb"))

cluster_labels = {
    0: "Low Income – Low Spending",
    1: "High Income – High Spending",
    2: "Young Low Income – High Spending"
}

# header section 
st.markdown(
    """
    <h1 style='
    background:linear-gradient(90deg,#00c6ff,#0072ff);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    font-weight:800;'>
    Customer Segmentation Using K-Means
    </h1>

    <p style='text-align:center;color:gray;font-size:16px;'>
    AI-powered real-time customer clustering system
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# input section 
st.subheader("🧾 Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.radio("Gender", ("Male", "Female"))
    age = st.slider("Age", 18, 70, 30)

with col2:
    income = st.slider("Annual Income (k$)", 10, 150, 50)
    score = st.slider("Spending Score (1–100)", 1, 100, 50)

gender_value = 1 if gender == "Male" else 0

st.markdown("---")

# prediction
if st.button("🔍 Predict Customer Segment"):
    input_data = np.array([[gender_value, age, income, score]])
    cluster = kmeans.predict(input_data)[0]
    segment = cluster_labels.get(cluster, "Unknown Segment")

    color_map = {
        0: "#ffd6a5",
        1: "#caffbf",
        2: "#9bf6ff"
    }

    st.markdown(
        f"""
        <div style="
            background-color:{color_map.get(cluster, '#ffffff')};
            padding:25px;
            border-radius:18px;
            text-align:center;
            box-shadow:0 8px 20px rgba(0,0,0,0.3);
            margin-top:20px;">
            <h3 style="color:#222;">🎯 Predicted Segment</h3>
            <h2 style="color:#000;">{segment}</h2>
            <p style="font-size:16px;">Cluster ID: <b>{cluster}</b></p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # live chart
    st.subheader("📊 Live Customer Position")

    plt.figure(figsize=(6, 5))
    plt.scatter(income, score, s=200, marker='X')
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")
    plt.title("Current Customer Position")
    plt.grid(True)
    st.pyplot(plt)
    plt.clf()   

#  footer with social media link

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;color:gray;font-size:14px;'>"
    "Built by <b>Sanskar Jadhav</b> | "
    "<a href='https://mern-portfolio-dun.vercel.app/' target='_blank'>🌐 Portfolio</a> | "
    "<a href='https://github.com/sanskarjadhav015' target='_blank'>💻 GitHub</a> | "
    "<a href='https://www.linkedin.com/in/jadhav-sanskar-kishor-722a52258' target='_blank'> 🔗 LinkedIn</a>"
    "</p>",
    unsafe_allow_html=True
)

