import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import time
import io

# ---------------------------------------------------------
# Page config - this has to be the first streamlit command
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------
st.markdown("""
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #1e293b 0%, #0f172a 60%);
        }
        .header-banner {
            background: linear-gradient(120deg, #1e1b4b, #1e3a5f);
            border: 1px solid #334155;
            border-radius: 18px;
            padding: 28px 20px 22px 20px;
            text-align: center;
            margin-bottom: 24px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.35);
        }
        .main-title {
            font-size: 40px;
            font-weight: 800;
            background: linear-gradient(90deg, #38bdf8, #a78bfa, #f472b6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 6px;
        }
        .subtitle { color: #94a3b8; font-size: 15px; margin-top: 0px; }
        .section-label {
            color: #38bdf8;
            font-size: 15px;
            font-weight: 700;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            margin-bottom: 6px;
            margin-top: 6px;
        }
        div[data-testid="stForm"] {
            background-color: #1e293b;
            padding: 32px;
            border-radius: 18px;
            border: 1px solid #334155;
            box-shadow: 0 4px 25px rgba(0,0,0,0.3);
        }
        label, .stMarkdown p { color: #e2e8f0 !important; }
        div[data-baseweb="select"] > div {
            background-color: #0f172a;
            border-color: #334155;
        }
        .stButton button, .stFormSubmitButton button {
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            color: white;
            font-weight: 700;
            font-size: 16px;
            border-radius: 12px;
            border: none;
            padding: 12px 24px;
            width: 100%;
            transition: 0.2s;
            margin-top: 10px;
        }
        .stButton button:hover, .stFormSubmitButton button:hover {
            transform: scale(1.015);
            box-shadow: 0 0 20px rgba(56, 189, 248, 0.5);
        }
        .result-card {
            padding: 28px;
            border-radius: 18px;
            text-align: center;
            margin-top: 10px;
            margin-bottom: 20px;
        }
        .result-placed {
            background: linear-gradient(135deg, #064e3b, #065f46);
            border: 1px solid #10b981;
            box-shadow: 0 0 25px rgba(16, 185, 129, 0.25);
        }
        .result-not-placed {
            background: linear-gradient(135deg, #450a0a, #7f1d1d);
            border: 1px solid #ef4444;
            box-shadow: 0 0 25px rgba(239, 68, 68, 0.2);
        }
        .result-icon { font-size: 46px; margin-bottom: 6px; }
        .result-label { font-size: 26px; font-weight: 800; color: #f1f5f9; }
        .result-sub { font-size: 14px; color: #cbd5e1; margin-top: 4px; }
        .confidence-track {
            background-color: #0f172a;
            border-radius: 10px;
            height: 14px;
            width: 100%;
            margin-top: 14px;
            overflow: hidden;
            border: 1px solid #334155;
        }
        .confidence-fill-placed {
            height: 100%;
            background: linear-gradient(90deg, #10b981, #6ee7b7);
            border-radius: 10px;
        }
        .confidence-fill-not-placed {
            height: 100%;
            background: linear-gradient(90deg, #ef4444, #fca5a5);
            border-radius: 10px;
        }
        .chip {
            display: inline-block;
            background-color: #0f172a;
            border: 1px solid #334155;
            color: #cbd5e1;
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 13px;
            margin: 4px 4px 0 0;
        }
        .reason-box {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 14px 18px;
            margin-top: 8px;
        }
        .reason-positive { color: #6ee7b7; font-weight: 600; }
        .reason-negative { color: #fca5a5; font-weight: 600; }
        section[data-testid="stSidebar"] {
            background-color: #0f172a;
            border-right: 1px solid #334155;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 6px; }
        .stTabs [data-baseweb="tab"] {
            background-color: #1e293b;
            border-radius: 10px 10px 0 0;
            padding: 8px 18px;
            color: #94a3b8;
        }
        .stTabs [aria-selected="true"] {
            background-color: #334155;
            color: #f1f5f9 !important;
        }
        hr { border-color: #334155 !important; }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Header banner
# ---------------------------------------------------------
st.markdown("""
    <div class="header-banner">
        <div class="main-title">🎓 Student Placement Predictor</div>
        <div class="subtitle">Predict placement chances for one student or an entire batch, using a trained ML model</div>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load model safely
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open('model.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    return (
        artifacts['model'],
        artifacts['scaler'],
        artifacts['le_extracurricular'],
        artifacts['le_training'],
        artifacts['le_branch'],
        artifacts['le_target'],
    )

if not os.path.exists('model.pkl'):
    st.error(
        "🚫 **model.pkl not found.**\n\n"
        "This app needs `model.pkl` in the same folder as `app.py` to work. "
        "Please make sure you've uploaded it before deploying, then refresh this page."
    )
    st.stop()

try:
    model, scaler, le_extracurricular, le_training, le_branch, le_target = load_artifacts()
except Exception as e:
    st.error(
        "⚠️ **Something went wrong while loading the model.**\n\n"
        f"Technical details: `{e}`\n\n"
        "Try re-saving `model.pkl` from your training notebook and re-uploading it."
    )
    st.stop()

FEATURE_ORDER = ['CGPA', 'Internships', 'Projects', 'AptitudeTestScore', 'SoftSkillsRating',
                  'ExtracurricularActivities', 'PlacementTraining', 'HSC_Marks', 'Backlogs', 'Branch']

# friendly display names for the "why this prediction" section
FRIENDLY_NAMES = {
    'CGPA': 'CGPA',
    'Internships': 'Internships',
    'Projects': 'Projects',
    'AptitudeTestScore': 'Aptitude Test Score',
    'SoftSkillsRating': 'Soft Skills Rating',
    'ExtracurricularActivities': 'Extracurricular Activities',
    'PlacementTraining': 'Placement Training',
    'HSC_Marks': 'HSC Marks',
    'Backlogs': 'Backlogs',
    'Branch': 'Branch'
}

# ---------------------------------------------------------
# Helper: encode a raw dataframe the same way training data was encoded
# ---------------------------------------------------------
def encode_dataframe(raw_df):
    df = raw_df.copy()
    df['ExtracurricularActivities'] = le_extracurricular.transform(df['ExtracurricularActivities'])
    df['PlacementTraining'] = le_training.transform(df['PlacementTraining'])
    df['Branch'] = le_branch.transform(df['Branch'])
    return df

# ---------------------------------------------------------
# Helper: get top reasons behind a single prediction
# Works when the model exposes coefficients (e.g. Logistic Regression / linear SVM).
# Falls back to feature_importances_ (tree-based models) if coef_ isn't available.
# ---------------------------------------------------------
def get_top_reasons(scaled_row, top_n=3):
    reasons = []
    if hasattr(model, "coef_"):
        contributions = model.coef_[0] * scaled_row
        for feat, contrib in zip(FEATURE_ORDER, contributions):
            reasons.append((feat, contrib))
    elif hasattr(model, "feature_importances_"):
        # tree-based models don't give direction, only magnitude
        for feat, importance in zip(FEATURE_ORDER, model.feature_importances_):
            reasons.append((feat, importance))
    else:
        return []

    reasons.sort(key=lambda x: abs(x[1]), reverse=True)
    return reasons[:top_n]

def render_reasons(scaled_row, raw_values):
    reasons = get_top_reasons(scaled_row)
    if not reasons:
        return
    st.markdown("#### 🔍 Why this prediction?")
    st.caption("Based on how this student's values compare to the typical student in the training data.")
    for feat, contrib in reasons:
        direction = "helped push this student toward Placed" if contrib > 0 else "pulled this student toward Not Placed"
        css_class = "reason-positive" if contrib > 0 else "reason-negative"
        arrow = "▲" if contrib > 0 else "▼"
        value = raw_values[feat]

        # explain relative to average in plain words for the trickier features
        if feat == "Backlogs":
            comparison = f"having {value} backlog(s), which is fewer than average" if contrib > 0 else f"having {value} backlog(s), which is more than average"
        elif feat in ("CGPA", "AptitudeTestScore", "SoftSkillsRating", "HSC_Marks", "Internships", "Projects"):
            comparison = f"a value of {value}, which is above average" if contrib > 0 else f"a value of {value}, which is below average"
        else:
            comparison = f"being '{value}'"

        st.markdown(
            f'<div class="reason-box">{arrow} <span class="{css_class}">{FRIENDLY_NAMES[feat]}</span> '
            f'({comparison}) {direction}.</div>',
            unsafe_allow_html=True
        )

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About this app")
    st.write(
        "This app uses a trained **Machine Learning model** "
        "to predict whether a student is likely to get placed, "
        "based on academic performance and extracurricular factors."
    )
    st.markdown("---")
    st.write("**Features used:**")
    st.markdown("""
    🎯 CGPA &nbsp;•&nbsp; 💼 Internships &nbsp;•&nbsp; 🛠️ Projects  
    🧠 Aptitude Score &nbsp;•&nbsp; 🤝 Soft Skills  
    🎨 Extracurriculars &nbsp;•&nbsp; 🏆 Placement Training  
    📚 HSC Marks &nbsp;•&nbsp; ⚠️ Backlogs &nbsp;•&nbsp; 🏫 Branch
    """)
    st.markdown("---")
    if st.button("🗑️ Clear prediction history"):
        st.session_state.history = []
        st.rerun()
    st.markdown("---")
    st.caption("Built with Streamlit + Scikit-learn")

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------------------------------------
# Tabs: Single Prediction vs Batch Prediction
# ---------------------------------------------------------
tab1, tab2 = st.tabs(["🔮 Single Prediction", "📁 Batch Prediction (CSV)"])

# ===========================================================
# TAB 1 — SINGLE PREDICTION
# ===========================================================
with tab1:

    with st.expander("ℹ️ How to use this", expanded=False):
        st.write(
            "Fill in the student's details below and click **Predict Placement** "
            "to get an instant prediction, confidence score, and the top factors "
            "that influenced the result."
        )

    with st.form("prediction_form"):

        st.markdown('<div class="section-label">🎓 Academic Details</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            cgpa = st.slider("📊 CGPA", min_value=4.5, max_value=10.0, value=7.5, step=0.01)
            hsc_marks = st.slider("📚 HSC Marks (%)", min_value=40.0, max_value=100.0, value=75.0)
        with col2:
            backlogs = st.selectbox("⚠️ Number of Backlogs", [0, 1, 2, 3], index=0)
            branch = st.selectbox("🏫 Branch", ['CSE', 'IT', 'ECE', 'Mechanical', 'Civil', 'EEE'])

        st.markdown('<div class="section-label">💼 Experience & Skills</div>', unsafe_allow_html=True)
        col3, col4 = st.columns(2)
        with col3:
            internships = st.selectbox("💼 Number of Internships", [0, 1, 2, 3], index=1)
            projects = st.selectbox("🛠️ Number of Projects", [0, 1, 2, 3, 4], index=2)
        with col4:
            aptitude_score = st.slider("🧠 Aptitude Test Score", min_value=20.0, max_value=100.0, value=65.0)
            soft_skill_rating = st.slider("🤝 Soft Skills Rating", min_value=1.0, max_value=10.0, value=6.5)

        st.markdown('<div class="section-label">🎨 Extra Factors</div>', unsafe_allow_html=True)
        col5, col6 = st.columns(2)
        with col5:
            extracurricular = st.radio("🎨 Extracurricular Activities", ['Yes', 'No'], horizontal=True)
        with col6:
            placement_training = st.radio("🏆 Placement Training Attended", ['Yes', 'No'], horizontal=True)

        col_submit, col_reset = st.columns([3, 1])
        with col_submit:
            submitted = st.form_submit_button("🔮  Predict Placement")
        with col_reset:
            reset = st.form_submit_button("↺ Reset")

    if reset:
        st.rerun()

    if submitted:
        with st.spinner("Analyzing student profile..."):
            time.sleep(0.4)

            raw_data = pd.DataFrame([{
                'CGPA': cgpa, 'Internships': internships, 'Projects': projects,
                'AptitudeTestScore': aptitude_score, 'SoftSkillsRating': soft_skill_rating,
                'ExtracurricularActivities': extracurricular, 'PlacementTraining': placement_training,
                'HSC_Marks': hsc_marks, 'Backlogs': backlogs, 'Branch': branch
            }])[FEATURE_ORDER]

            try:
                encoded = encode_dataframe(raw_data)
                scaled = scaler.transform(encoded)

                prediction = model.predict(scaled)[0]
                probability = model.predict_proba(scaled)[0]
                confidence = probability[prediction] * 100
                label = le_target.inverse_transform([prediction])[0]
            except Exception as e:
                st.error(f"⚠️ Couldn't process this prediction. Details: `{e}`")
                st.stop()

        is_placed = label.lower() == "placed"

        st.session_state.history.append({
            "CGPA": cgpa, "Internships": internships, "Projects": projects,
            "Branch": branch, "Result": label, "Confidence (%)": round(confidence, 1)
        })

        st.markdown("#### 🧾 Profile Summary")
        st.markdown(f"""
            <span class="chip">CGPA: {cgpa}</span>
            <span class="chip">Internships: {internships}</span>
            <span class="chip">Projects: {projects}</span>
            <span class="chip">Aptitude: {aptitude_score}</span>
            <span class="chip">Soft Skills: {soft_skill_rating}</span>
            <span class="chip">Backlogs: {backlogs}</span>
            <span class="chip">Branch: {branch}</span>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        card_class = "result-placed" if is_placed else "result-not-placed"
        fill_class = "confidence-fill-placed" if is_placed else "confidence-fill-not-placed"
        icon = "✅" if is_placed else "❌"

        st.markdown(f"""
            <div class="result-card {card_class}">
                <div class="result-icon">{icon}</div>
                <div class="result-label">{label}</div>
                <div class="result-sub">Model confidence: {confidence:.1f}%</div>
                <div class="confidence-track">
                    <div class="{fill_class}" style="width:{confidence:.1f}%;"></div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # top 3 reasons behind this specific prediction
        render_reasons(scaled[0], raw_data.iloc[0].to_dict())

        if is_placed:
            st.balloons()

    if st.session_state.history:
        st.markdown("---")
        st.markdown("#### 🕒 This Session's Predictions")
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

# ===========================================================
# TAB 2 — BATCH PREDICTION
# ===========================================================
with tab2:
    st.markdown("#### 📁 Upload a CSV to predict placement for multiple students at once")

    with st.expander("ℹ️ Required CSV format", expanded=False):
        st.write("Your CSV must have exactly these column names (order doesn't matter):")
        st.code(", ".join(FEATURE_ORDER))
        st.write("Example values: `ExtracurricularActivities`/`PlacementTraining` → `Yes`/`No`, "
                  "`Branch` → one of `CSE, IT, ECE, Mechanical, Civil, EEE`.")

        # give them a downloadable template to avoid formatting errors
        template_df = pd.DataFrame([{
            'CGPA': 7.8, 'Internships': 1, 'Projects': 2, 'AptitudeTestScore': 70,
            'SoftSkillsRating': 7, 'ExtracurricularActivities': 'Yes', 'PlacementTraining': 'Yes',
            'HSC_Marks': 78, 'Backlogs': 0, 'Branch': 'CSE'
        }])
        st.download_button(
            "⬇️ Download CSV template",
            data=template_df.to_csv(index=False).encode('utf-8'),
            file_name="placement_template.csv",
            mime="text/csv"
        )

    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"⚠️ Couldn't read this file. Details: `{e}`")
            st.stop()

        missing_cols = [c for c in FEATURE_ORDER if c not in batch_df.columns]
        if missing_cols:
            st.error(f"🚫 Your CSV is missing these required columns: `{', '.join(missing_cols)}`")
            st.stop()

        with st.spinner(f"Predicting placement for {len(batch_df)} students..."):
            try:
                working_df = batch_df[FEATURE_ORDER].copy()
                encoded_batch = encode_dataframe(working_df)
                scaled_batch = scaler.transform(encoded_batch)

                preds = model.predict(scaled_batch)
                probs = model.predict_proba(scaled_batch)
                confidences = probs[np.arange(len(preds)), preds] * 100
                labels = le_target.inverse_transform(preds)
            except Exception as e:
                st.error(
                    "⚠️ Couldn't process this file. Common causes: a typo in Branch name, "
                    "or Yes/No values written differently (e.g. 'yes' instead of 'Yes').\n\n"
                    f"Technical details: `{e}`"
                )
                st.stop()

        result_df = batch_df.copy()
        result_df['PredictedStatus'] = labels
        result_df['Confidence (%)'] = np.round(confidences, 1)

        st.success(f"✅ Done! Predicted placement for {len(result_df)} students.")

        placed_count = (labels == 'Placed').sum() if 'Placed' in labels else (result_df['PredictedStatus'].str.lower() == 'placed').sum()
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("🎓 Predicted Placed", int(placed_count))
        with col_b:
            st.metric("📋 Predicted Not Placed", int(len(result_df) - placed_count))

        st.dataframe(result_df, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Download results as CSV",
            data=result_df.to_csv(index=False).encode('utf-8'),
            file_name="placement_predictions.csv",
            mime="text/csv"
        )

# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown("---")
st.caption("⚠️ This tool gives a probability-based estimate for educational purposes and should not be treated as a guaranteed outcome.")
