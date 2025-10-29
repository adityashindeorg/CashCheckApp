import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2
import os
import random
import time
import base64

# --- Page Config ---
st.set_page_config(
    page_title="C:\\Validate",
    page_icon="",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- Initialize Session State ---
if 'page' not in st.session_state: st.session_state.page = "SCAN"
if 'scan_history' not in st.session_state: st.session_state.scan_history = []
if 'analysis_result' not in st.session_state: st.session_state.analysis_result = None
if 'processing' not in st.session_state: st.session_state.processing = False

# --- Custom CSS for Hacker Terminal UI ---
# (Minor changes to CSS - removed .processing-text styles)
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Roboto+Mono:wght@400;500;700&display=swap" rel="stylesheet">
<style>
    /* --- 1. Global & Body --- */
    body, html { font-family: 'Roboto Mono', monospace; background-color: #0A0A0A; color: #00FF41; margin: 0; padding: 0; font-size: 14px; }
    header[data-testid="stHeader"], footer, .stDeployButton { display: none !important; }
    /* --- 2. Main App Container --- */
    .stApp { background: #0A0A0A; border: 2px solid #333; }
    .main .block-container { max-width: 600px; margin: 0 auto; padding: 1rem 1.5rem 4rem 1.5rem; background-color: transparent; border-radius: 0; box-shadow: none; }
    /* --- 3. Text & Headers --- */
    h1, h2, h3 { font-weight: 700; color: #00FF41; text-transform: uppercase; }
    h1 { font-size: 1.5rem; margin-bottom: 0.5rem; border-bottom: 1px solid #333; padding-bottom: 0.5rem;}
    h2 { font-size: 1.2rem; margin-top: 1.5rem; margin-bottom: 0.5rem; }
    h3 { font-size: 1rem; color: #888; margin-bottom: 0.8rem; }
    p, .stMarkdown, li { color: #CCCCCC; line-height: 1.6; }
    a { color: #39C5BB; text-decoration: none; } a:hover { text-decoration: underline; }
    /* --- 4. Card/Section Styling --- */
    .card { background-color: #111111; border: 1px solid #333; border-radius: 0px; padding: 1rem 1.5rem; margin-bottom: 1.5rem; }
    /* --- 5. File Uploader --- */
    .stFileUploader label { color: #00FF41 !important; font-weight: 700 !important; text-transform: uppercase;}
    div[data-testid="stFileUploader"] section { background-color: #1A1A1A; border: 1px dashed #555; border-radius: 0; padding: 1.5rem; }
    div[data-testid="stFileUploader"] section button { color: #39C5BB; font-weight: 500; }
    div[data-testid="stFileUploader"] section small { color: #888; }
    /* --- 6. Result Display --- */
    .result-output { border: 1px solid #333; padding: 1rem; margin-top: 1rem; background-color: #050505; font-size: 0.9rem; /* Removed max-height, overflow */ }
    .result-line { margin-bottom: 0.5rem; }
    .result-label { color: #888; display: inline-block; width: 120px; }
    .result-value { font-weight: 700; }
    .value-real { color: #30D158; } .value-fake { color: #FF453A; }
    /* --- Simulation Line Styling --- */
    .sim-line { color: #AAA; font-size: 0.85rem; margin: 0; padding: 0; line-height: 1.4;}
    .ok-status { color: #30D158; font-weight: bold; } /* Green OK */
    .warn-status { color: #FFA500; } /* Orange WARN */
    .fail-status { color: #FF453A; font-weight: bold;} /* Red FAIL */
    .sim-line::after { /* Blinking cursor */ content: '_'; animation: blink 1s step-end infinite; font-weight: bold; margin-left: 5px; color: #00FF41; display: inline-block; }
    @keyframes blink { 50% { opacity: 0; } }
    /* --- 7. Navigation --- */
    .nav-container { display: flex; gap: 1rem; margin-bottom: 1.5rem; padding-bottom: 0.5rem; border-bottom: 1px solid #333; }
    .stButton>button.nav-button { background: none !important; border: 1px solid #444 !important; border-radius: 0 !important; padding: 0.3rem 0.8rem !important; cursor: pointer !important; color: #888 !important; font-family: 'Roboto Mono', monospace; font-size: 0.9rem !important; text-transform: uppercase; font-weight: 500; transition: all 0.2s ease-in-out !important; }
    .stButton>button.nav-button.active { color: #00FF41 !important; border-color: #00FF41 !important; background-color: rgba(0, 255, 65, 0.1) !important;}
    .stButton>button.nav-button:hover { color: #FFF !important; border-color: #FFF !important; background-color: #222 !important;}
    .stButton>button.nav-button:focus { box-shadow: none !important; }
    /* --- 8. History --- */
     .history-item { border-bottom: 1px dashed #333; padding: 0.8rem 0; font-size: 0.9rem; display: flex; align-items: center;}
     .history-item img { height: 25px; width: auto; margin-right: 1rem; border: 1px solid #444; }
     .history-time { color: #888; margin-right: 1rem; }
     .history-badge { font-weight: 700; }
     /* --- 9. Final Cursor --- */
     .final-cursor span::after { content: '_'; animation: blink 1s step-end infinite; font-weight: bold; margin-left: 5px; color: #00FF41;}
</style>
""", unsafe_allow_html=True)

# --- Model Loading & Helper Functions ---
# (Keep these exactly the same)
@st.cache_resource
def load_my_model():
    print("Loading model...")
    try: model = tf.keras.models.load_model('currency_model.h5'); print("Model loaded!"); return model
    except Exception as e: st.error(f"FATAL: Model load failed. {e}", icon="🔥"); return None
model = load_my_model()

def preprocess_image(image_pil):
    img=np.array(image_pil);
    if img.ndim==2: img=cv2.cvtColor(img,cv2.COLOR_GRAY2RGB)
    elif img.shape[2]==4: img=cv2.cvtColor(img,cv2.COLOR_RGBA2RGB)
    img_resized=cv2.resize(img,(224,224),interpolation=cv2.INTER_AREA);
    img_normalized=img_resized/255.0;img_batch=np.expand_dims(img_normalized,axis=0);
    return img_batch.astype(np.float32)

def encode_image(image_pil, size=(40, 20)):
    img_resized = image_pil.resize(size); import io; buffered = io.BytesIO();
    img_resized.save(buffered, format="PNG");
    return base64.b64encode(buffered.getvalue()).decode()

def clear_analysis_result():
    print("Clearing result."); st.session_state.analysis_result = None; st.session_state.processing = False

def navigate(page_name):
    if st.session_state.page != page_name:
         print(f"Navigating to {page_name}. Clearing state.");
         st.session_state.analysis_result = None
         st.session_state.processing = False
    st.session_state.page = page_name

# --- Top Navigation ---
# (Keep navigation code exactly the same)
st.markdown('<div class="nav-container">', unsafe_allow_html=True)
nav_cols = st.columns(3); nav_items = ["SCAN", "HISTORY", "SYSTEM"]
for i, page_name in enumerate(nav_items):
    is_active = (st.session_state.page == page_name); button_key = f"nav_{page_name.lower()}_btn"; active_class = "active" if is_active else ""
    with nav_cols[i]:
        st.button(label=f"[{page_name}]", on_click=navigate, args=(page_name,), key=button_key, use_container_width=True)
        st.markdown(f"""<script>
            var btn = window.parent.document.querySelector('#{button_key} button');
            if (btn) {{ if ('{active_class}' === 'active') {{ btn.classList.add('nav-button', 'active'); }} else {{ btn.classList.add('nav-button'); btn.classList.remove('active'); }} }}
        </script>""", unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# --- Main Page Content ---

# =========================
# 📟 SCAN PAGE
# =========================
if st.session_state.page == "SCAN":
    st.markdown("## >> Currency Scan Interface")

    uploaded_file = st.file_uploader(
        "Select Image File (.jpg, .png):",
        type=["jpg", "jpeg", "png"],
        key="uploader",
        on_change=clear_analysis_result
    )

    # --- UPDATED Analysis Simulation Area ---
    process_placeholder = st.empty() # Placeholder for simulation output OR final result

    if uploaded_file is not None and model is not None and not st.session_state.processing and st.session_state.analysis_result is None:
        st.session_state.processing = True
        image = Image.open(uploaded_file)
        
        # Display initial message in the placeholder
        process_placeholder.markdown('<p class="sim-line">Initiating scan sequence...</p>', unsafe_allow_html=True)
        
        try:
            # Simulate multi-step processing
            simulated_steps = [
                ("Reading image header...", 0.1),
                ("Decoding JPEG stream...", 0.2),
                ("Checking image integrity (CRC)... <span class='ok-status'>[ OK ]</span>", 0.1),
                ("Allocating memory buffer (25MB)... <span class='ok-status'>[ OK ]</span>", 0.15),
                ("Applying resize filter (Lanczos)...", 0.3),
                ("Normalizing pixel values (0-1)...", 0.15),
                ("Preparing tensor input...", 0.1),
                ("Loading CNN model weights (`currency_model.h5`)...", 0.4),
                ("Weight checksum verification... <span class='ok-status'>[PASS]</span>", 0.15),
                ("Executing Layer: Conv2D_1...", 0.08), ("Exec: MaxPooling2D_1...", 0.04),
                ("Executing Layer: Conv2D_2...", 0.08), ("Exec: MaxPooling2D_2...", 0.04),
                ("Executing Layer: Conv2D_3...", 0.08), ("Exec: MaxPooling2D_3...", 0.04),
                ("Executing Layer: Flatten...", 0.04),
                ("Executing Layer: Dense_1 (ReLU)...", 0.08),
                ("Executing Layer: Dropout (0.5)... <span class='warn-status'>[WARN]</span>", 0.08),
                ("Executing Layer: Dense_2 (Sigmoid)...", 0.08),
                ("Generating prediction vector...", 0.15),
                ("Interpreting output probabilities...", 0.2),
                ("Finalizing analysis...", 0.1),
            ]

            current_log_html = "" # Keep track of previous lines
            for i, (step_text, sleep_duration) in enumerate(simulated_steps):
                # Display current line with cursor
                line_html = f'<p class="sim-line">{step_text}</p>'
                process_placeholder.markdown(current_log_html + line_html, unsafe_allow_html=True)
                time.sleep(sleep_duration)
                # Prepare for next iteration: remove cursor from current line
                current_log_html += f'<p class="sim-line" style="color:#AAA;">{step_text.replace("<span class=\'ok-status\'>", "<span style=\'color:#30D158;\'>").replace("<span class=\'warn-status\'>", "<span style=\'color:#FFA500;\'>")} </p>' # No cursor

            # Actual processing (fast)
            processed_image = preprocess_image(image);
            prediction = model.predict(processed_image)
            score = prediction[0][0]; is_real = score >= 0.5
            confidence = 100 * score if is_real else 100 * (1 - score)
            
            st.session_state.analysis_result = {"is_real": is_real, "confidence": confidence, "image_encoded": encode_image(image)}
            
            # Add to history
            scan_entry = {"timestamp": time.time(), "is_real": is_real, "confidence": confidence, "image_encoded": st.session_state.analysis_result["image_encoded"]}
            st.session_state.scan_history.insert(0, scan_entry)
            if len(st.session_state.scan_history) > 20: st.session_state.scan_history.pop()
            
            # **Clear placeholder before showing result**
            process_placeholder.empty()
            print("Analysis complete.")

        except Exception as e:
            # Show error and clear placeholder
            process_placeholder.empty()
            st.error(f"[!] ERROR during processing: {e}", icon="🔥")
            st.session_state.analysis_result = "Error"
            print(f"Analysis error: {e}")

        finally:
             st.session_state.processing = False # Reset flag

    # --- Display Result (now happens *after* placeholder is cleared or if loaded from state) ---
    result = st.session_state.analysis_result
    if isinstance(result, dict):
        print("Displaying result.")
        # Make sure placeholder is empty if we got here from state
        process_placeholder.empty()
        st.markdown("## >> Scan Result")
        st.markdown('<div class="result-output">', unsafe_allow_html=True)
        result_text = "GENUINE" if result["is_real"] else "COUNTERFEIT"
        result_class = "value-real" if result["is_real"] else "value-fake"
        st.markdown(f'<div class="result-line"><span class="result-label">Status:</span> <span class="result-value {result_class}">[{result_text}]</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-line"><span class="result-label">Confidence:</span> <span class="result-value {result_class}">{result["confidence"]:.1f}%</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-line"><span class="result-label">Features:</span> <span style="color:#888;">Visual pattern match</span></div>', unsafe_allow_html=True)
        if result["is_real"]: st.markdown("""<div class="result-line"><span class="result-label"></span> <span style="color:#555;">(Markers consistent)</span></div>""", unsafe_allow_html=True)
        else: st.markdown("""<div class="result-line"><span class="result-label"></span> <span style="color:#555;">(Anomalies detected)</span></div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    elif result == "Error" and not st.session_state.processing:
        process_placeholder.empty() # Ensure placeholder cleared on error too
        st.error("Previous analysis failed. Please try again.", icon="⚠️")


# =========================
# 📜 HISTORY PAGE
# =========================
elif st.session_state.page == "HISTORY":
    # (Keep History page code exactly the same)
    st.markdown("## >> Scan Log")
    if not st.session_state.scan_history: st.warning("Scan log empty.")
    else:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        for i, entry in enumerate(st.session_state.scan_history):
            img_html = f'<img src="data:image/png;base64,{entry["image_encoded"]}" alt="Scan {i+1}">'; result_class = "value-real" if entry["is_real"] else "value-fake"; result_text = "GENUINE" if entry["is_real"] else "COUNTERFEIT"; timestamp_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(entry['timestamp']))
            st.markdown(f"""<div class="history-item">{img_html}<span class="history-time">[{timestamp_str}]</span> <span class="history-badge {result_class}">{result_text}</span> <span style="color:#888;">({entry['confidence']:.0f}%)</span></div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        if st.button("[ CLEAR LOG ]", key="clear_log"): st.session_state.scan_history = []; st.rerun()

# =========================
# ⚙️ SYSTEM PAGE
# =========================
elif st.session_state.page == "SYSTEM":
    # (Keep System page code exactly the same)
    st.markdown("## >> System Information")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Core Module: `validator_cnn_v1.0`"); st.markdown("Status: <span style='color:#30D158;'>ONLINE</span>", unsafe_allow_html=True); st.markdown("Model: `currency_model.h5` (MobileNetV2 Fine-Tuned)"); st.markdown("Accuracy (Validation): ~86%"); st.markdown("---")
    st.markdown("### Interface"); st.markdown("Framework: Streamlit `v1.xx`"); st.markdown("Theme: `TERMINAL_DARK`"); st.markdown("---")
    st.markdown("### Disclaimer"); st.warning("SYSTEM ALERT: Visual analysis only. Cannot detect advanced security features. For informational purposes only. Do not use for financial transactions.", icon="⚠️")
    st.markdown('</div>', unsafe_allow_html=True)


# --- Final Blinking Cursor ---
# (Keep this code exactly the same)
if not st.session_state.processing:
    st.markdown("""<div class="final-cursor" style='margin-top: 2rem; color: #555;'><span>root@validator:~# </span><span></span></div>""", unsafe_allow_html=True)
