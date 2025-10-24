# streamlit_dashboard_refined.py

import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from ultralytics import YOLO

# ==================== 1. Page Config ====================
st.set_page_config(
    page_title="DroneWatch Pro",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== 2. Load Models ====================
try:
    fire_model = load_model("Fire_Detection_model.h5", compile=False)
    human_model = YOLO("yolov8n.pt")
except Exception as e:
    st.error(f"FATAL ERROR: Failed to load models.\n{e}")
    st.stop()

# ==================== 3. Initialize Session State ====================
st.session_state.setdefault("connected", False)
st.session_state.setdefault("cap", None)
st.session_state.setdefault("fire_threshold", 0.3)
st.session_state.setdefault("human_threshold", 0.5)
st.session_state.setdefault("send_email", True)
st.session_state.setdefault("play_siren", False)

# ==================== 4. CSS Styling ====================
st.markdown("""
<style>
/* Sidebar */
[data-testid="stSidebar"] { background-color:#0c1825; color:#f0f2f6; }

/* Card Styles */
.card {
    background-color: #1f2a38;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.4);
    margin-bottom: 20px;
    border-left: 5px solid #4a90e2;
}
.card h4 { color:#e0e0e0; margin-bottom:10px; border-bottom:2px solid #4a90e2; padding-bottom:5px; }

/* Metrics */
.metric-badge {
    padding:6px 10px;
    border-radius:6px;
    font-weight:600;
    color:#fff;
    display:inline-block;
}

/* Status */
.status-connected { color:#3cb462; font-weight:bold; }
.status-disconnected { color:#e84c3d; font-weight:bold; }

/* Contact Cards */
.contact-card {
    background-color:#273444;
    border-radius:10px;
    padding:15px;
    margin-bottom:15px;
    border-left:4px solid #f6b352;
}
.contact-card h5 { color:#ffffff; margin-bottom:5px; font-weight:700; }
.contact-detail { margin-bottom:5px; }
.contact-role { font-size:0.9em; color:#aaa; }

/* Stream Overlay Labels */
.overlay-label {
    font-size:16px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

# ==================== 5. Sidebar ====================
st.sidebar.title("DroneWatch Pro")
st.sidebar.subheader("Autonomous Monitoring System")

page = st.sidebar.radio("Navigation", ["Dashboard", "Alerts Log", "Emergency Contacts", "System Settings"])
st.sidebar.markdown("---")

drone_url = st.sidebar.text_input("Stream Source (URL or 0 for webcam)", "")
if st.sidebar.button("Connect Drone"):
    source = 0 if drone_url.strip() == "" else drone_url
    st.session_state.cap = cv2.VideoCapture(source)
    st.session_state.connected = st.session_state.cap.isOpened()
    if not st.session_state.connected:
        st.sidebar.error("Connection failed! Check the stream source.")

status_text = "Connected" if st.session_state.connected else "Disconnected"
status_class = "status-connected" if st.session_state.connected else "status-disconnected"
st.sidebar.markdown(f"**Connection Status:** <span class='{status_class}'>{status_text}</span>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# ==================== 6. Helper Functions ====================
def preprocess_frame(frame, size=(224,224)):
    img = cv2.resize(frame, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = image.img_to_array(img)/255.0
    img = np.expand_dims(img, axis=0)
    return img

def overlay_label(frame, label, xy, color=(0,0,255)):
    x, y = xy
    cv2.rectangle(frame, (x, y-25), (x+300, y), color, -1)
    cv2.putText(frame, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

def confidence_badge(value):
    if value < 0.4:
        return f"<span class='metric-badge' style='background-color:#e84c3d'>{value:.2f}</span>"
    elif value < 0.7:
        return f"<span class='metric-badge' style='background-color:#f1c40f'>{value:.2f}</span>"
    else:
        return f"<span class='metric-badge' style='background-color:#3cb462'>{value:.2f}</span>"

# ==================== 7. Pages ====================

# ---------- 7.1 Dashboard ----------
if page=="Dashboard":
    st.title("Live Operations Dashboard")
    col_live, col_metrics = st.columns([3,1])

    with col_live:
        st.markdown("<div class='card'><h4>LIVE STREAM & ANALYSIS</h4></div>", unsafe_allow_html=True)
        live_frame = st.empty()

    with col_metrics:
        st.markdown("<div class='card'><h4>SYSTEM METRICS</h4></div>", unsafe_allow_html=True)
        st.markdown(f"Fire Detection Threshold: {confidence_badge(st.session_state.fire_threshold)}", unsafe_allow_html=True)
        st.markdown(f"Human Detection Threshold: {confidence_badge(st.session_state.human_threshold)}", unsafe_allow_html=True)
        st.markdown("---")
        if st.button("Load History"):
            st.info("Loaded historical alerts (Demo)")
        if st.button("Simulate Alert"):
            st.warning("Simulated alert triggered!")

    if st.session_state.connected and st.session_state.cap:
        cap = st.session_state.cap
        ret, frame = cap.read()
        if not ret:
            live_frame.warning("Stream ended or frame not received.")
            st.session_state.connected = False
        else:
            # Fire Detection
            img_input = preprocess_frame(frame)
            fire_prob = fire_model.predict(img_input, verbose=0)[0][0]
            label_fire = "🔥 FIRE DETECTED" if fire_prob>=st.session_state.fire_threshold else "No Fire"
            overlay_label(frame, f"{label_fire} ({fire_prob*100:.1f}%)", (10,30), (0,0,255) if fire_prob>=st.session_state.fire_threshold else (0,255,0))

            # Human Detection
            results = human_model(frame, conf=st.session_state.human_threshold, classes=0, verbose=False)
            for r in results:
                for box in r.boxes:
                    x1,y1,x2,y2 = box.xyxy[0].int().tolist()
                    cv2.rectangle(frame, (x1,y1),(x2,y2),(255,165,0),2)
                    overlay_label(frame, "👤 Human", (x1,y1), (255,165,0))

            live_frame.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
    else:
        st.info("Awaiting drone stream. Enter source and click Connect Drone.")

# ---------- 7.2 Alerts Log ----------
elif page=="Alerts Log":
    st.title("Historical Alert Log")
    alerts_data = {
        'Timestamp':['2025-10-24 10:30','2025-10-24 11:45','2025-10-24 15:01','2025-10-24 16:20'],
        'Type':['Fire Hazard','Unauthorized Human','Fire Hazard','Unauthorized Human'],
        'Confidence':['85.2%','92.1%','45.7%','99.0%'],
        'Status':['Resolved','Pending Dispatch','Acknowledged','Resolved']
    }
    st.dataframe(alerts_data,use_container_width=True)
    col_load, col_clear = st.columns(2)
    if col_load.button("Load Full History"):
        st.info("Loading full history from DB (Demo)")
    if col_clear.button("Clear Log (Admin Only)"):
        st.error("Alert log cleared (Demo)")

# ---------- 7.3 Emergency Contacts ----------
elif page=="Emergency Contacts":
    st.title("Emergency Response Directory")
    st.warning("⚠️ Verify numbers with local authorities. Placeholders only.")
    col1,col2 = st.columns(2)

    with col1:
        contacts = [
            ("FIRE & RESCUE", "98765 43210", "Immediate hazard containment"),
            ("DRONE SUPPORT", "90000 12345", "System malfunction & remote control")
        ]
        for name,num,role in contacts:
            st.markdown(f"<div class='contact-card'><h5>{name}</h5><p class='contact-detail'>📞 {num}</p><p class='contact-role'>{role}</p></div>", unsafe_allow_html=True)

    with col2:
        contacts2 = [
            ("LAW ENFORCEMENT", "100 / 011-23456789", "Unauthorized access control"),
            ("MEDICAL / AMBULANCE", "102 / 108", "Casualty response")
        ]
        for name,num,role in contacts2:
            st.markdown(f"<div class='contact-card'><h5>{name}</h5><p class='contact-detail'>📞 {num}</p><p class='contact-role'>{role}</p></div>", unsafe_allow_html=True)

# ---------- 7.4 System Settings ----------
elif page=="System Settings":
    st.title("System Configuration")
    st.info("Adjust detection sensitivity and alert preferences.")

    col1,col2 = st.columns(2)
    with col1:
        new_fire = st.slider("Fire Detection Confidence", 0.0,1.0,st.session_state.fire_threshold,0.05)
    with col2:
        new_human = st.slider("Human Detection Confidence",0.0,1.0,st.session_state.human_threshold,0.05)

    st.markdown("#### Alert Preferences")
    col_a1,col_a2 = st.columns(2)
    with col_a1:
        send_email = st.checkbox("Enable Email Alerts",value=st.session_state.send_email)
    with col_a2:
        play_siren = st.checkbox("Enable Local Siren",value=st.session_state.play_siren)

    if st.button("Apply & Save Configuration"):
        st.session_state.fire_threshold = new_fire
        st.session_state.human_threshold = new_human
        st.session_state.send_email = send_email
        st.session_state.play_siren = play_siren
        st.success("Configuration updated successfully!")
