"""
Hospital Urgent Care Predictor
A clean Streamlit triage prototype that predicts urgent vs. non-urgent care
using a trained Random Forest model and explains each prediction with SHAP.
"""

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning


# ---------------------------------------------------------------------------
# 1. Page Configuration and Light-Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Hospital Urgent Care Predictor",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* Enforce crisp white background and clean sans-serif typography across the app */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', 'Roboto', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #FFFFFF;
    color: #4A5568;
}

.block-container {
    max-width: 860px;
    padding-top: 2.2rem;
    padding-bottom: 2.5rem;
}

/* Deep navy headings */
h1, h2, h3 {
    color: #1B3A6B !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
}

.app-subtitle {
    color: #4A5568;
    font-size: 1.02rem;
    margin-top: -0.35rem;
    margin-bottom: 1.5rem;
    line-height: 1.5;
}

/* Clean section headers inside the two-column intake form */
.section-heading {
    color: #1B3A6B;
    font-size: 1.05rem;
    font-weight: 700;
    margin-bottom: 0.75rem;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid #EEF5FB;
}

/* Form widget labels */
label[data-testid="stWidgetLabel"] p {
    color: #1B3A6B !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
}

/* Primary action button ("Check Urgency") in flat medium blue */
div.stButton > button[kind="primary"] {
    background-color: #2B6CB0 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.65rem 1.25rem !important;
    box-shadow: none !important;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #235A94 !important;
    color: #FFFFFF !important;
}

/* Secondary quick-fill preset buttons in soft ice-blue */
div.stButton > button[kind="secondary"] {
    background-color: #EEF5FB !important;
    color: #1B3A6B !important;
    border: 1px solid #CBD5E0 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    padding: 0.55rem 1rem !important;
    box-shadow: none !important;
}

div.stButton > button[kind="secondary"]:hover {
    background-color: #E2EEF9 !important;
    border-color: #2B6CB0 !important;
}

/* Result cards with solid left accent bars */
.result-card-urgent {
    background-color: #FFF5EB;
    border-left: 6px solid #DD6B20;
    border-radius: 6px;
    padding: 20px 24px;
    margin-top: 1.25rem;
    margin-bottom: 1.5rem;
}

.result-card-non-urgent {
    background-color: #EEF5FB;
    border-left: 6px solid #2B6CB0;
    border-radius: 6px;
    padding: 20px 24px;
    margin-top: 1.25rem;
    margin-bottom: 1.5rem;
}

.result-label-urgent {
    color: #DD6B20;
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.25rem;
}

.result-label-non-urgent {
    color: #2B6CB0;
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.25rem;
}

.result-title {
    color: #1B3A6B;
    font-size: 1.55rem;
    font-weight: 700;
    margin: 0;
    line-height: 1.25;
}

.result-metric-urgent {
    color: #DD6B20;
    font-size: 2rem;
    font-weight: 700;
    margin-top: 0.35rem;
    margin-bottom: 0.2rem;
}

.result-metric-non-urgent {
    color: #2B6CB0;
    font-size: 2rem;
    font-weight: 700;
    margin-top: 0.35rem;
    margin-bottom: 0.2rem;
}

.result-subtext {
    color: #4A5568;
    font-size: 0.95rem;
    margin: 0;
}

/* Subtle footer disclaimer */
.footer-note {
    margin-top: 2.25rem;
    padding-top: 1rem;
    border-top: 1px solid #E2E8F0;
    color: #4A5568;
    font-size: 0.88rem;
    text-align: center;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Load Model, Feature Column Order, and SHAP Explainer
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    """Load the trained Random Forest model, exact column list, and SHAP explainer."""
    with warnings.catch_warnings():
        # Suppress harmless scikit-learn minor-version unpickling warning
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        model = joblib.load(BASE_DIR / "model.pkl")
    columns = list(joblib.load(BASE_DIR / "columns.pkl"))
    explainer = shap.TreeExplainer(model)
    return model, columns, explainer


model, MODEL_COLUMNS, explainer = load_artifacts()


# ---------------------------------------------------------------------------
# 3. Form Mappings, Defaults, and One-Click Test Presets
# ---------------------------------------------------------------------------
SEX_OPTIONS = {
    "Female": 1,
    "Male": 2,
}

ARRIVAL_OPTIONS = {
    "Walking": 1,
    "Public Ambulance": 2,
    "Private Car": 3,
    "Private Ambulance": 4,
}

INJURY_OPTIONS = {
    "No": 1,
    "Yes": 2,
}

MENTAL_OPTIONS = {
    "Alert": 1,
    "Responds to Voice": 2,
    "Responds to Pain": 3,
    "Unresponsive": 4,
}

SYMPTOM_OPTIONS = [
    "Chest / Heart",
    "Breathing / Cough",
    "Stomach / Digestive",
    "Fever",
    "Head / Dizziness / Alertness",
    "Injury / Local Pain",
    "Other Symptom",
]

# Reverse lookup tables so SHAP labels can show plain-English text (e.g., "Male")
SEX_LABELS = {code: label for label, code in SEX_OPTIONS.items()}
ARRIVAL_LABELS = {code: label for label, code in ARRIVAL_OPTIONS.items()}
INJURY_LABELS = {code: label for label, code in INJURY_OPTIONS.items()}
MENTAL_LABELS = {code: label for label, code in MENTAL_OPTIONS.items()}

DEFAULTS = {
    "age": 45,
    "sex": "Female",
    "arrival": "Walking",
    "injury": "No",
    "mental": "Alert",
    "symptom": "Chest / Heart",
    "nrs_pain": 3,
    "sbp": 120,
    "dbp": 80,
    "hr": 80,
    "rr": 18,
    "bt": 36.8,
}

URGENT_PRESET = {
    "age": 72,
    "sex": "Male",
    "arrival": "Public Ambulance",
    "injury": "No",
    "mental": "Responds to Voice",
    "symptom": "Chest / Heart",
    "nrs_pain": 8,
    "sbp": 185,
    "dbp": 105,
    "hr": 124,
    "rr": 26,
    "bt": 37.8,
}

NON_URGENT_PRESET = {
    "age": 29,
    "sex": "Female",
    "arrival": "Walking",
    "injury": "Yes",
    "mental": "Alert",
    "symptom": "Injury / Local Pain",
    "nrs_pain": 2,
    "sbp": 118,
    "dbp": 76,
    "hr": 74,
    "rr": 16,
    "bt": 36.6,
}


def init_session_state():
    """Populate default form values on the first visit."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "preset_notice" not in st.session_state:
        st.session_state["preset_notice"] = ""
    if "show_prediction" not in st.session_state:
        st.session_state["show_prediction"] = False


def apply_preset(preset_values, label):
    """Fill all intake widgets from a preset dictionary before widgets render."""
    for key, value in preset_values.items():
        st.session_state[key] = value
    st.session_state["preset_notice"] = f"Loaded {label} preset values."
    st.session_state["show_prediction"] = False


init_session_state()


# ---------------------------------------------------------------------------
# 4. Data Preparation, SHAP Extraction, and Chart Helpers
# ---------------------------------------------------------------------------
def build_patient_dataframe(columns):
    """Build a 1-row DataFrame matching the exact column order in columns.pkl."""
    row = {col: 0 for col in columns}

    pain_score = int(st.session_state["nrs_pain"])
    selected_symptom = st.session_state["symptom"]

    row["Age"] = int(st.session_state["age"])
    row["Sex"] = SEX_OPTIONS[st.session_state["sex"]]
    row["Arrival mode"] = ARRIVAL_OPTIONS[st.session_state["arrival"]]
    row["Injury"] = INJURY_OPTIONS[st.session_state["injury"]]
    row["Mental"] = MENTAL_OPTIONS[st.session_state["mental"]]
    row["NRS_pain"] = pain_score
    row["Pain"] = 1 if pain_score > 0 else 0
    row["SBP"] = int(st.session_state["sbp"])
    row["DBP"] = int(st.session_state["dbp"])
    row["HR"] = int(st.session_state["hr"])
    row["RR"] = int(st.session_state["rr"])
    row["BT"] = float(st.session_state["bt"])

    # Set the chosen symptom group flag to 1 and leave all other symptom flags at 0
    symptom_col = f"Symptom_Group_{selected_symptom}"
    if symptom_col in row:
        row[symptom_col] = 1

    return pd.DataFrame([row], columns=columns)


def extract_urgent_shap_values(shap_values):
    """Safely extract class-1 (Urgent) SHAP values from list or 3D array outputs."""
    if isinstance(shap_values, list):
        # Older SHAP versions return a list of [class_0_array, class_1_array]
        return np.asarray(shap_values[1])[0]

    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # Newer SHAP versions return shape (n_samples, n_features, n_classes)
        return arr[0, :, 1]
    return arr[0]


def format_feature_label(col_name, patient_row):
    """Translate technical model column names into plain-English labels with values."""
    val = patient_row[col_name]

    if col_name == "Age":
        return f"Age ({int(val)} yrs)"
    if col_name == "Sex":
        return f"Sex ({SEX_LABELS.get(int(val), int(val))})"
    if col_name == "Arrival mode":
        return f"Arrival ({ARRIVAL_LABELS.get(int(val), int(val))})"
    if col_name == "Injury":
        return f"Injury Status ({INJURY_LABELS.get(int(val), int(val))})"
    if col_name == "Mental":
        return f"Alertness ({MENTAL_LABELS.get(int(val), int(val))})"
    if col_name == "Pain":
        return f"Pain Present ({'Yes' if int(val) == 1 else 'No'})"
    if col_name == "NRS_pain":
        return f"Pain Score ({int(val)}/10)"
    if col_name == "SBP":
        return f"Blood Pressure Top / SBP ({int(val)} mmHg)"
    if col_name == "DBP":
        return f"Blood Pressure Bottom / DBP ({int(val)} mmHg)"
    if col_name == "HR":
        return f"Heart Rate ({int(val)} bpm)"
    if col_name == "RR":
        return f"Breathing Rate ({int(val)}/min)"
    if col_name == "BT":
        return f"Body Temperature ({float(val):.1f} °C)"
    if col_name.startswith("Symptom_Group_"):
        symptom_name = col_name.replace("Symptom_Group_", "")
        if int(val) == 1:
            return f"Symptom: {symptom_name}"
        return f"Symptom: Not {symptom_name}"
    return col_name


def plot_shap_factors(columns, shap_vals, patient_row):
    """Plot a horizontal bar chart of the top 6 SHAP drivers for this patient."""
    # Sort by absolute impact descending and take the top 6 factors
    ranked = sorted(zip(columns, shap_vals), key=lambda item: abs(item[1]), reverse=True)[:6]
    # Reverse so the strongest factor appears at the top of the horizontal chart
    ranked.reverse()

    labels = [format_feature_label(col, patient_row) for col, _ in ranked]
    values = [float(val) for _, val in ranked]
    colors = ["#DD6B20" if val > 0 else "#2B6CB0" for val in values]

    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=colors, height=0.58, edgecolor="none", zorder=3)

    # Vertical reference line at zero in deep navy
    ax.axvline(0, color="#1B3A6B", linewidth=1.6, zorder=4)

    # Add generous horizontal limits so value annotations sit cleanly inside the frame
    max_abs = max((abs(v) for v in values), default=0.05)
    pad = max(max_abs * 0.32, 0.02)
    min_x = min(min(values), 0.0) - pad
    max_x = max(max(values), 0.0) + pad
    ax.set_xlim(min_x, max_x)

    # Direct numeric impact labels next to each bar
    offset = max_abs * 0.03 + 0.002
    for idx, val in enumerate(values):
        ha = "left" if val >= 0 else "right"
        x_text = val + offset if val >= 0 else val - offset
        ax.text(
            x_text,
            idx,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="bold",
            color="#1B3A6B",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, color="#1B3A6B")
    ax.set_xlabel("Impact on Urgent Care Score (SHAP Value)", fontsize=9.5, color="#4A5568", labelpad=8)
    ax.set_title(
        "Top 6 Factors Driving This Patient's Prediction",
        fontsize=12,
        fontweight="bold",
        color="#1B3A6B",
        loc="left",
        pad=14,
    )

    ax.tick_params(axis="x", colors="#4A5568", labelsize=9)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)

    # Remove top and right chart borders for a flat, clean look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E0")
    ax.spines["bottom"].set_color("#CBD5E0")

    legend_handles = [
        Patch(facecolor="#DD6B20", label="Pushes Urgency UP"),
        Patch(facecolor="#2B6CB0", label="Pushes Urgency DOWN"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=8.5,
    )

    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Page Header and Quick-Fill Preset Buttons
# ---------------------------------------------------------------------------
st.title("Hospital Urgent Care Predictor")
st.markdown(
    '<p class="app-subtitle">Enter patient intake details and vital signs below to estimate '
    "urgent care priority and review the top factors behind the score.</p>",
    unsafe_allow_html=True,
)

preset_col1, preset_col2 = st.columns(2, gap="medium")
with preset_col1:
    st.button(
        "Load Urgent Example",
        type="secondary",
        width="stretch",
        on_click=apply_preset,
        args=(URGENT_PRESET, "Urgent Example"),
    )
with preset_col2:
    st.button(
        "Load Non-Urgent Example",
        type="secondary",
        width="stretch",
        on_click=apply_preset,
        args=(NON_URGENT_PRESET, "Non-Urgent Example"),
    )

if st.session_state["preset_notice"]:
    st.caption(st.session_state["preset_notice"])

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 6. Two-Column Patient Intake Form
# ---------------------------------------------------------------------------
left_col, right_col = st.columns(2, gap="large")

with left_col:
    st.markdown('<div class="section-heading">Patient Details</div>', unsafe_allow_html=True)
    st.number_input("Age", min_value=18, max_value=110, step=1, key="age")
    st.selectbox("Sex", options=list(SEX_OPTIONS.keys()), key="sex")
    st.selectbox("Arrival Method", options=list(ARRIVAL_OPTIONS.keys()), key="arrival")
    st.selectbox("Injury Status", options=list(INJURY_OPTIONS.keys()), key="injury")
    st.selectbox("Alertness / Mental State", options=list(MENTAL_OPTIONS.keys()), key="mental")
    st.selectbox("Main Symptom", options=SYMPTOM_OPTIONS, key="symptom")

with right_col:
    st.markdown('<div class="section-heading">Vitals & Pain</div>', unsafe_allow_html=True)
    st.slider("Pain Score (0 = No Pain, 10 = Worst Pain)", min_value=0, max_value=10, step=1, key="nrs_pain")
    st.number_input("Blood Pressure Top / SBP (mmHg)", min_value=60, max_value=250, step=1, key="sbp")
    st.number_input("Blood Pressure Bottom / DBP (mmHg)", min_value=40, max_value=150, step=1, key="dbp")
    st.number_input("Heart Rate (bpm)", min_value=40, max_value=200, step=1, key="hr")
    st.number_input("Breathing Rate (breaths/min)", min_value=8, max_value=45, step=1, key="rr")
    st.number_input("Body Temperature (°C)", min_value=34.0, max_value=42.0, step=0.1, format="%.1f", key="bt")

st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
if st.button("Check Urgency", type="primary", width="stretch"):
    st.session_state["show_prediction"] = True


# ---------------------------------------------------------------------------
# 7. Prediction Result Card and SHAP Factor Explanation
# ---------------------------------------------------------------------------
if st.session_state["show_prediction"]:
    patient_df = build_patient_dataframe(MODEL_COLUMNS)

    # Find the probability for class 1 (Urgent)
    classes = list(model.classes_)
    urgent_idx = classes.index(1) if 1 in classes else 1
    prob_urgent = float(model.predict_proba(patient_df)[0][urgent_idx])
    prob_non_urgent = 1.0 - prob_urgent

    if prob_urgent >= 0.50:
        st.markdown(
            f"""
            <div class="result-card-urgent">
                <div class="result-label-urgent">Triage Assessment</div>
                <p class="result-title">URGENT CARE RECOMMENDED</p>
                <div class="result-metric-urgent">{prob_urgent * 100:.1f}% Urgent Probability</div>
                <p class="result-subtext">
                    The model estimates a high likelihood that this patient needs urgent clinical attention.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-card-non-urgent">
                <div class="result-label-non-urgent">Triage Assessment</div>
                <p class="result-title">NON-URGENT</p>
                <div class="result-metric-non-urgent">{prob_non_urgent * 100:.1f}% Non-Urgent Confidence</div>
                <p class="result-subtext">
                    Estimated probability of Urgent care: {prob_urgent * 100:.1f}%. Standard triage workflow recommended.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Explain the single-row prediction with SHAP values for class 1 (Urgent)
    shap_raw = explainer.shap_values(patient_df)
    shap_urgent = extract_urgent_shap_values(shap_raw)
    plot_shap_factors(MODEL_COLUMNS, shap_urgent, patient_df.iloc[0])


# ---------------------------------------------------------------------------
# 8. Footer Disclaimer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="footer-note">'
    "Early university prototype designed to assist hospital staff, not replace a doctor or nurse."
    "</div>",
    unsafe_allow_html=True,
)
