import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# ================= STYLE BACKGROUND =================
st.set_page_config(page_title="Traffic AI Dashboard", layout="wide")

st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #2c3e50, #4ca1af);
    }

    h1, h2, h3, h4, p, label {
        color: white !important;
    }

    .custom-card {
        background: rgba(0, 0, 0, 0.6);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        color: white;
        font-size: 26px;
        box-shadow: 0px 4px 20px rgba(0,0,0,0.5);
    }
    </style>
""", unsafe_allow_html=True)

# ================= LOAD MODEL & DATA =================
with open('models/traffic_model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('data/clean/traffic_clean.csv')
df['datetime'] = pd.to_datetime(df['datetime'])

# ================= HEADER =================
st.markdown("""
    <h1 style='text-align: center;'>🚦 Smart City Traffic Prediction</h1>
    <p style='text-align: center;'>AI-based prediction system for urban traffic 🚗</p>
""", unsafe_allow_html=True)

st.divider()

# ================= INPUT & OUTPUT =================
col1, col2 = st.columns(2)

# INPUT
with col1:
    st.subheader("🎛️ Input Data")

    hour = st.slider("🕒 Pilih Jam", 0, 23, 12)

    day = st.selectbox(
        "📅 Pilih Hari",
        ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    )

# Mapping hari
day_mapping = {
    "Senin": 0,
    "Selasa": 1,
    "Rabu": 2,
    "Kamis": 3,
    "Jumat": 4,
    "Sabtu": 5,
    "Minggu": 6
}

day_num = day_mapping[day]

# Prediksi
input_data = pd.DataFrame([[hour, day_num]], columns=['hour', 'day'])
prediction = model.predict(input_data)

# OUTPUT
with col2:
    st.subheader("📊 Hasil Prediksi")

    st.markdown(f"""
        <div class="custom-card">
            🚗 <b>{int(prediction[0])}</b> Kendaraan
        </div>
    """, unsafe_allow_html=True)

    if prediction[0] > 120:
        st.error("⚠️ Potensi Kemacetan Tinggi!")
    elif prediction[0] > 90:
        st.warning("🚦 Lalu lintas cukup padat")
    else:
        st.success("✅ Lalu lintas lancar")

st.divider()

# ================= GRAFIK INTERAKTIF =================
st.subheader("📈 Grafik Traffic Interaktif")

df_plot = df.reset_index()

fig = px.line(
    df_plot,
    x='datetime',
    y='traffic',
    title='Traffic Over Time'
)

st.plotly_chart(fig, use_container_width=True)

# ================= GRAFIK PER JAM =================
st.subheader("⏱️ Rata-rata Traffic per Jam")

df_plot['hour'] = df_plot['datetime'].dt.hour
avg_hour = df_plot.groupby('hour')['traffic'].mean().reset_index()

fig2 = px.bar(
    avg_hour,
    x='hour',
    y='traffic',
    title='Average Traffic by Hour'
)

st.plotly_chart(fig2, use_container_width=True)

# ================= GRAFIK PER HARI =================
st.subheader("📅 Traffic per Hari")

df_plot['day_name'] = df_plot['datetime'].dt.day_name()
avg_day = df_plot.groupby('day_name')['traffic'].mean().reset_index()

fig3 = px.bar(
    avg_day,
    x='day_name',
    y='traffic',
    title='Average Traffic by Day'
)

st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ================= FOOTER =================
st.markdown("""
    <p style='text-align:center; font-size:14px;'>
    💡 Powered by Machine Learning (Random Forest) | Smart City AI Project
    </p>
""", unsafe_allow_html=True)