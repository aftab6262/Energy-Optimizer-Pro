import streamlit as st
import joblib
import pandas as pd
import os
import plotly.graph_objects as go
import plotly.express as px

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Nexus Energy AI", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

# --- ENTERPRISE CSS ---
st.markdown("""
    <style>
    /* Global Styling */
    .main { background-color: #f8fafc; font-family: 'Inter', sans-serif; }
    h1 { color: #0f172a; font-weight: 900; letter-spacing: -1px; margin-bottom: 0px;}
    .subtitle { color: #64748b; font-size: 1.1rem; margin-bottom: 30px; font-weight: 500;}

    /* Sidebar Styling */
    [data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e2e8f0; }

    /* Glassmorphism Metric Cards */
    .pro-card { 
        background: rgba(255, 255, 255, 0.7); 
        backdrop-filter: blur(10px); 
        padding: 25px; 
        border-radius: 16px; 
        border: 1px solid rgba(255,255,255,0.5);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05);
        text-align: center;
        transition: transform 0.3s ease;
    }
    .pro-card:hover { transform: translateY(-5px); }
    .card-title { color: #64748b; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1.2px; font-weight: 700; margin-bottom: 10px;}
    .card-value { color: #0f172a; font-size: 2.8rem; font-weight: 800; line-height: 1; }
    .card-unit { font-size: 1.2rem; color: #94a3b8; font-weight: 600;}

    /* Highlight Card */
    .pro-card.highlight { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: none; }
    .pro-card.highlight .card-title { color: #94a3b8; }
    .pro-card.highlight .card-value { color: #38bdf8; }
    .pro-card.highlight .card-unit { color: #cbd5e1; }
    </style>
""", unsafe_allow_html=True)


# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    occ_path = 'model/occupancy_model.pkl' if os.path.exists('model/occupancy_model.pkl') else 'occupancy_model.pkl'
    eng_path = 'model/energy_model.pkl' if os.path.exists('model/energy_model.pkl') else 'energy_model.pkl'
    try:
        return joblib.load(occ_path), joblib.load(eng_path)
    except:
        return None, None


occ_model, eng_model = load_models()

# --- SIDEBAR CONTROL PANEL ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2060/2060284.png", width=60)
    st.markdown("### 🎛️ AI Control Panel")
    st.markdown("Configure parameters to run the simulation.")
    st.divider()

    st.markdown("#### 👤 Demand Parameters")
    month = st.selectbox("Arrival Month",
                         ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
                          'October', 'November', 'December'])
    lead_time = st.slider("Lead Time (Days)", 0, 365, 45)
    weekend_nights = st.slider("Weekend Nights", 0, 10, 2)
    week_nights = st.slider("Week Nights", 0, 20, 5)

    st.divider()
    st.markdown("#### 🏢 Building Physics")
    compactness = st.slider("Compactness", 0.60, 1.00, 0.82)
    surface_area = st.number_input("Surface Area (m²)", 500.0, 850.0, 650.0)
    wall_area = st.number_input("Wall Area (m²)", 200.0, 450.0, 300.0)
    roof_area = st.number_input("Roof Area (m²)", 100.0, 250.0, 150.0)

    st.divider()
    run_simulation = st.button("🚀 Execute Optimization", use_container_width=True)

# --- MAIN DASHBOARD AREA ---
st.title("Nexus Energy AI Optimizer")
st.markdown('<div class="subtitle">Real-time Machine Learning Pipeline for Hospitality Energy Management</div>',
            unsafe_allow_html=True)

if not occ_model or not eng_model:
    st.error("⚠️ System Offline: Machine Learning Models not found. Run the backend pipeline first.")
    st.stop()

if run_simulation:
    with st.spinner("Processing neural matrices..."):
        # 1. Predictions
        month_map = {'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6, 'July': 7, 'August': 8,
                     'September': 9, 'October': 10, 'November': 11, 'December': 12}
        input_occ = pd.DataFrame([[month_map[month], lead_time, weekend_nights, week_nights]],
                                 columns=['month_num', 'lead_time', 'stays_in_weekend_nights', 'stays_in_week_nights'])
        pred_guests = max(0, int(occ_model.predict(input_occ)[0]))

        input_eng = pd.DataFrame([[compactness, surface_area, wall_area, roof_area]],
                                 columns=['Compactness', 'Surface_Area', 'Wall_Area', 'Roof_Area'])
        base_energy = eng_model.predict(input_eng)[0]

        # 2. Mathematical Integration
        adjusted_energy = base_energy + (pred_guests * 0.18)
        surge_percentage = ((adjusted_energy - base_energy) / base_energy) * 100

        # --- TOP METRICS ---
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.markdown(
                f'<div class="pro-card"><div class="card-title">Expected Occupancy</div><div class="card-value">{pred_guests} <span class="card-unit">Guests</span></div></div>',
                unsafe_allow_html=True)
        with col2:
            st.markdown(
                f'<div class="pro-card"><div class="card-title">Base HVAC Load</div><div class="card-value">{base_energy:.1f} <span class="card-unit">kWh</span></div></div>',
                unsafe_allow_html=True)
        with col3:
            st.markdown(
                f'<div class="pro-card highlight"><div class="card-title">AI Optimized Target</div><div class="card-value">{adjusted_energy:.1f} <span class="card-unit">kWh</span></div></div>',
                unsafe_allow_html=True)

        st.markdown("<br><br>", unsafe_allow_html=True)

        # --- INTERACTIVE PLOTLY CHARTS ---
        chart_col1, chart_col2 = st.columns([1.5, 1], gap="large")

        with chart_col1:
            st.markdown("#### 📊 Load Comparison Analysis")
            # Interactive Bar Chart
            df_chart = pd.DataFrame({
                "Energy State": ["Baseline (Empty)", "Optimized (With Guests)"],
                "Consumption (kWh)": [base_energy, adjusted_energy]
            })
            fig = px.bar(df_chart, x="Energy State", y="Consumption (kWh)", text="Consumption (kWh)",
                         color="Energy State", color_discrete_sequence=["#cbd5e1", "#38bdf8"])
            fig.update_traces(texttemplate='%{text:.1f} kWh', textposition='outside', marker_line_width=0)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                              yaxis_showgrid=False)
            st.plotly_chart(fig, use_container_width=True)

        with chart_col2:
            st.markdown("#### ⚡ Surge Intensity")
            # Interactive Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=surge_percentage,
                title={'text': "Energy Surge %"},
                number={'suffix': "%", 'font': {'size': 40, 'color': '#0f172a'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "#ef4444"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 20], 'color': '#dcfce7'},
                        {'range': [20, 50], 'color': '#fef08a'},
                        {'range': [50, 100], 'color': '#fecaca'}],
                }
            ))
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_gauge, use_container_width=True)

        st.success(
            f"**System Recommendation:** The {surge_percentage:.1f}% surge indicates a need for proactive HVAC scaling prior to the arrival month.")
else:
    # Empty State when app opens
    st.info("👈 Open the AI Control Panel in the sidebar to initiate the optimization sequence.")