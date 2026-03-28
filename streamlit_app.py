import streamlit as st
import joblib
import numpy as np
import os
import random

# 1. Page Configuration
st.set_page_config(
    page_title="Meteorite Oracle", 
    page_icon="☄️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Meteor Shower Animation Function (15 Meteors)
def meteor_shower():
    # Generate 15 meteors with randomized positions and timing
    meteor_html = "".join([
        f'<div class="meteor" style="top: {random.randint(-10, 70)}%; left: {random.randint(80, 120)}%; animation-delay: {random.uniform(0, 1.5)}s;"></div>'
        for _ in range(15)
    ])
    
    st.markdown(
        f"""
        <style>
        @keyframes shower-effect {{
            0% {{ transform: rotate(-35deg) translateX(0); opacity: 1; }}
            100% {{ transform: rotate(-35deg) translateX(-1800px); opacity: 0; }}
        }}
        .shower-container {{
            position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
            pointer-events: none; z-index: 9999; overflow: hidden;
        }}
        .meteor {{
            position: absolute; width: 200px; height: 2px;
            background: linear-gradient(to left, rgba(255,255,255,1), rgba(0,212,255,0.5), transparent);
            filter: drop-shadow(0 0 8px #ffffff);
            animation: shower-effect 1.2s linear forwards;
        }}
        </style>
        <div class="shower-container">{meteor_html}</div>
        """,
        unsafe_allow_html=True
    )

# 3. Model Loading (with Error Handling)
@st.cache_resource
def load_model_assets():
    try:
        model = joblib.load('meteorite_model.pkl')
        encoder = joblib.load('label_encoder.pkl')
        return model, encoder
    except Exception as e:
        st.error(f"Critical Error: Could not load model files. {e}")
        return None, None

model, encoder = load_model_assets()

# 4. Main UI Header
st.title("☄️ Meteorite Oracle: Deep Space Analysis")
st.markdown("---")

# 5. Layout: Inputs and Map
col1, col2 = st.columns([1, 2])

with col1:
    st.header("🔍 Specimen Data")
    mass = st.number_input("Mass (grams)", min_value=0.0, value=500.0, step=10.0)
    year = st.number_input("Year Found/Fell", min_value=1700, max_value=2026, value=2024)
    lat = st.slider("Latitude", -90.0, 90.0, 28.6)
    long = st.slider("Longitude", -180.0, 180.0, 77.2)
    
    predict_btn = st.button("Analyze Specimen", use_container_width=True)

with col2:
    st.header("Discovery Location")
    # Interactive Map
    st.map(data={"lat": [lat], "lon": [long]}, zoom=2)

# 6. Prediction Logic
if predict_btn:
    if model is not None and encoder is not None:
        # Prepare input features (Mass, Year, Lat, Long, Abs_Lat)
        abs_lat = abs(lat)
        features = np.array([[mass, year, lat, long, abs_lat]])
        
        # Get prediction and probability
        prediction_id = model.predict(features)[0]
        prediction_name = encoder.inverse_transform([prediction_id])[0]
        
        # Calculate confidence
        probs = model.predict_proba(features)[0]
        confidence = np.max(probs) * 100

        st.markdown("---")
        
        # Rare check logic
        rare_keywords = ["Iron", "Stony-Iron", "Pallasite", "Mesosiderite", "Ureilite"]
        is_rare = any(word in prediction_name for word in rare_keywords)
        is_massive = mass >= 100000.0

        if is_rare or is_massive:
            meteor_shower()
            st.warning(f"🚨 **RARE CLASSIFICATION DETECTED**")
            st.subheader(f"Result: {prediction_name}")
            st.write(f"Confidence: {confidence:.2f}%")
            st.info("Analysis suggests this specimen originated from a differentiated planetary core or a unique cosmic collision.")
        else:
            st.success(f"✅ **Classification Complete**")
            st.subheader(f"Result: {prediction_name}")
            st.write(f"Confidence: {confidence:.2f}%")
            st.progress(confidence / 100)
    else:
        st.error("Engine failure: The model brain is not connected.")

