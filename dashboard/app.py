"""
Streamlit dashboard for DL-HIDS.

Tabs:
  1. Anomaly Score Graph
  2. Confusion Matrix
  3. Prediction Logs
  4. Real-time Alerts
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import requests

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ── Page config ──
st.set_page_config(
    page_title="DL-HIDS Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# ── Custom CSS ──
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }
    .metric-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .severity-high { color: #ff4444; font-weight: bold; font-size: 1.5em; }
    .severity-medium { color: #ffaa00; font-weight: bold; font-size: 1.5em; }
    .severity-low { color: #44ff44; font-weight: bold; font-size: 1.5em; }
    .header-title {
        text-align: center;
        font-size: 2.5em;
        font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5em;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="header-title">🛡️ DL-HIDS Dashboard</div>', unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#888;'>Deep Learning Host Intrusion Detection System</p>", unsafe_allow_html=True)

# ── Initialise session state for prediction logs ──
if "prediction_logs" not in st.session_state:
    st.session_state.prediction_logs = []

# ── Tabs ──
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Anomaly Scores",
    "🔢 Confusion Matrix",
    "📋 Prediction Logs",
    "🚨 Real-time Alerts",
])

# ──────────────────── Tab 1: Anomaly Score Graph ────────────────────

with tab1:
    st.subheader("Reconstruction Error Distribution")

    model_choice = st.selectbox(
        "Select model",
        ["autoencoder", "lstm_autoencoder"],
        key="tab1_model",
    )
    errors_path = os.path.join(RESULTS_DIR, f"{model_choice}_errors.npy")
    thresh_name = "ae_threshold.json" if model_choice == "autoencoder" else "lstm_threshold.json"
    thresh_path = os.path.join(RESULTS_DIR, thresh_name)

    if os.path.exists(errors_path) and os.path.exists(thresh_path):
        errors = np.load(errors_path)
        with open(thresh_path) as f:
            thresh_info = json.load(f)

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=errors, nbinsx=150, name="Reconstruction Error",
            marker_color="rgba(0, 210, 255, 0.6)",
        ))
        fig.add_vline(
            x=thresh_info["threshold"],
            line_dash="dash", line_color="red",
            annotation_text=f"Threshold: {thresh_info['threshold']:.4f}",
        )
        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Reconstruction Error (MSE)",
            yaxis_title="Count",
            height=450,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Summary metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Error", f"{thresh_info['mean']:.6f}")
        c2.metric("Std Error", f"{thresh_info['std']:.6f}")
        c3.metric("Threshold (μ+3σ)", f"{thresh_info['threshold']:.6f}")
    else:
        st.info("No evaluation results found. Run the training pipeline first.")

# ──────────────────── Tab 2: Confusion Matrix ────────────────────

with tab2:
    st.subheader("Confusion Matrix")

    model_choice2 = st.selectbox(
        "Select model",
        ["autoencoder", "lstm_autoencoder"],
        key="tab2_model",
    )
    metrics_path = os.path.join(RESULTS_DIR, f"{model_choice2}_metrics.json")

    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)

        cm = np.array(metrics["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Normal", "Anomaly"],
            y=["Normal", "Anomaly"],
            color_continuous_scale="Blues",
            text_auto=True,
        )
        fig_cm.update_layout(template="plotly_dark", height=420)
        st.plotly_chart(fig_cm, use_container_width=True)

        # Metrics cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        c2.metric("Precision", f"{metrics['precision']:.4f}")
        c3.metric("Recall", f"{metrics['recall']:.4f}")
        c4.metric("F1 Score", f"{metrics['f1_score']:.4f}")
    else:
        st.info("No metrics found. Run the training pipeline first.")

# ──────────────────── Tab 3: Prediction Logs ────────────────────

with tab3:
    st.subheader("Prediction Logs")

    if st.session_state.prediction_logs:
        df_logs = pd.DataFrame(st.session_state.prediction_logs)
        st.dataframe(df_logs, use_container_width=True, height=400)

        # Timeline chart
        if len(df_logs) > 1:
            fig_timeline = px.line(
                df_logs, x=df_logs.index, y="anomaly_score",
                title="Anomaly Score Over Time",
                markers=True,
            )
            fig_timeline.update_layout(template="plotly_dark")
            st.plotly_chart(fig_timeline, use_container_width=True)
    else:
        st.info("No predictions yet. Use the Real-time Alerts tab to submit predictions.")

    if st.button("Clear Logs"):
        st.session_state.prediction_logs = []
        st.rerun()

# ──────────────────── Tab 4: Real-time Alerts ────────────────────

with tab4:
    st.subheader("🚨 Real-time Prediction")

    api_url = st.text_input("API URL", value="http://localhost:8000/predict")

    st.markdown("#### Enter Activity Features")
    st.markdown("<p style='color:#bbb;'><i>True HIDS focuses on local operations (files, users, processes) rather than network packets.</i></p>", unsafe_allow_html=True)

    with st.form("predict_form"):
        st.markdown("##### 💻 Host Operations & Local Access")
        col1, col2, col3 = st.columns(3)

        with col1:
            logged_in = st.number_input("logged_in (Auth)", value=1, step=1)
            num_failed_logins = st.number_input("num_failed_logins", value=0, step=1)
            is_guest_login = st.number_input("is_guest_login", value=0, step=1)
            is_host_login = st.number_input("is_host_login", value=0, step=1)

        with col2:
            num_file_creations = st.number_input("num_file_creations (I/O)", value=0, step=1)
            num_access_files = st.number_input("num_access_files (I/O)", value=0, step=1)
            count = st.number_input("count (Processes/Conns)", value=8, step=1)
            srv_count = st.number_input("srv_count (Services)", value=8, step=1)

        with col3:
            num_root = st.number_input("num_root (Privilege)", value=0, step=1)
            su_attempted = st.number_input("su_attempted (Privilege)", value=0, step=1)
            root_shell = st.number_input("root_shell (Privilege)", value=0, step=1)
            num_shells = st.number_input("num_shells (Process)", value=0, step=1)

        st.markdown("---")
        with st.expander("Advanced / Simulated Network Padding (NSL-KDD compatibility)"):
            ncol1, ncol2, ncol3 = st.columns(3)
            with ncol1:
                duration = st.number_input("duration", value=0, step=1)
                protocol_type = st.selectbox("protocol_type", ["tcp", "udp", "icmp"])
                service = st.text_input("service", value="http")
                flag = st.text_input("flag", value="SF")
                src_bytes = st.number_input("src_bytes (Load)", value=181, step=1)
                dst_bytes = st.number_input("dst_bytes", value=5450, step=1)
                land = st.number_input("land", value=0, step=1)
                wrong_fragment = st.number_input("wrong_fragment", value=0, step=1)
                urgent = st.number_input("urgent", value=0, step=1)
                hot = st.number_input("hot", value=0, step=1)
                num_compromised = st.number_input("num_compromised", value=0, step=1)
            with ncol2:
                num_outbound_cmds = st.number_input("num_outbound_cmds", value=0, step=1)
                serror_rate = st.number_input("serror_rate", value=0.0, format="%.4f")
                srv_serror_rate = st.number_input("srv_serror_rate", value=0.0, format="%.4f")
                rerror_rate = st.number_input("rerror_rate", value=0.0, format="%.4f")
                srv_rerror_rate = st.number_input("srv_rerror_rate", value=0.0, format="%.4f")
                same_srv_rate = st.number_input("same_srv_rate", value=1.0, format="%.4f")
                diff_srv_rate = st.number_input("diff_srv_rate", value=0.0, format="%.4f")
                srv_diff_host_rate = st.number_input("srv_diff_host_rate", value=0.0, format="%.4f")
            with ncol3:
                dst_host_count = st.number_input("dst_host_count", value=9, step=1)
                dst_host_srv_count = st.number_input("dst_host_srv_count", value=9, step=1)
                dst_host_same_srv_rate = st.number_input("dst_host_same_srv_rate", value=1.0, format="%.4f")
                dst_host_diff_srv_rate = st.number_input("dst_host_diff_srv_rate", value=0.0, format="%.4f")
                dst_host_same_src_port_rate = st.number_input("dst_host_same_src_port_rate", value=0.11, format="%.4f")
                dst_host_srv_diff_host_rate = st.number_input("dst_host_srv_diff_host_rate", value=0.0, format="%.4f")
                dst_host_serror_rate = st.number_input("dst_host_serror_rate", value=0.0, format="%.4f")
                dst_host_srv_serror_rate = st.number_input("dst_host_srv_serror_rate", value=0.0, format="%.4f")
                dst_host_rerror_rate = st.number_input("dst_host_rerror_rate", value=0.0, format="%.4f")
                dst_host_srv_rerror_rate = st.number_input("dst_host_srv_rerror_rate", value=0.0, format="%.4f")

        submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

    if submitted:
        features = {
            "duration": duration, "protocol_type": protocol_type,
            "service": service, "flag": flag,
            "src_bytes": src_bytes, "dst_bytes": dst_bytes,
            "land": land, "wrong_fragment": wrong_fragment,
            "urgent": urgent, "hot": hot,
            "num_failed_logins": num_failed_logins, "logged_in": logged_in,
            "num_compromised": num_compromised, "root_shell": root_shell,
            "su_attempted": su_attempted, "num_root": num_root,
            "num_file_creations": num_file_creations, "num_shells": num_shells,
            "num_access_files": num_access_files, "num_outbound_cmds": num_outbound_cmds,
            "is_host_login": is_host_login, "is_guest_login": is_guest_login,
            "count": count, "srv_count": srv_count,
            "serror_rate": serror_rate, "srv_serror_rate": srv_serror_rate,
            "rerror_rate": rerror_rate, "srv_rerror_rate": srv_rerror_rate,
            "same_srv_rate": same_srv_rate, "diff_srv_rate": diff_srv_rate,
            "srv_diff_host_rate": srv_diff_host_rate,
            "dst_host_count": dst_host_count, "dst_host_srv_count": dst_host_srv_count,
            "dst_host_same_srv_rate": dst_host_same_srv_rate,
            "dst_host_diff_srv_rate": dst_host_diff_srv_rate,
            "dst_host_same_src_port_rate": dst_host_same_src_port_rate,
            "dst_host_srv_diff_host_rate": dst_host_srv_diff_host_rate,
            "dst_host_serror_rate": dst_host_serror_rate,
            "dst_host_srv_serror_rate": dst_host_srv_serror_rate,
            "dst_host_rerror_rate": dst_host_rerror_rate,
            "dst_host_srv_rerror_rate": dst_host_srv_rerror_rate,
        }

        try:
            resp = requests.post(api_url, json={"features": features}, timeout=30)
            resp.raise_for_status()
            result = resp.json()

            # Display result
            sev = result["severity"]
            sev_class = f"severity-{sev}"

            st.markdown("---")
            r1, r2, r3 = st.columns(3)
            r1.metric("Anomaly Score", f"{result['anomaly_score']:.6f}")
            r2.metric("Prediction", result["prediction"].upper())
            r3.markdown(
                f"**Severity**<br><span class='{sev_class}'>{sev.upper()}</span>",
                unsafe_allow_html=True,
            )

            if result["prediction"] == "anomaly":
                st.error(f"⚠️ INTRUSION DETECTED — Severity: {sev.upper()}")
            else:
                st.success("✅ Normal activity — No intrusion detected.")

            # Log
            st.session_state.prediction_logs.append(result)

        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API. Ensure the server is running (`uvicorn api.main:app`).")
        except Exception as e:
            st.error(f"❌ Error: {e}")
