import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Personality Type Predictor",
    page_icon="🧠",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

FEATURE_GROUPS = {
    "Social & Communication": [
        ("social_energy", "Social Energy", 5.0),
        ("alone_time_preference", "Alone Time Preference", 5.0),
        ("talkativeness", "Talkativeness", 5.0),
        ("group_comfort", "Group Comfort", 5.0),
        ("party_liking", "Party Liking", 5.0),
        ("listening_skill", "Listening Skill", 5.0),
        ("friendliness", "Friendliness", 5.0),
        ("public_speaking_comfort", "Public Speaking Comfort", 5.0),
        ("online_social_usage", "Online Social Usage", 5.0),
    ],
    "Mindset, Creativity & Exploration": [
        ("deep_reflection", "Deep Reflection", 5.0),
        ("empathy", "Empathy", 5.0),
        ("creativity", "Creativity", 5.0),
        ("curiosity", "Curiosity", 5.0),
        ("risk_taking", "Risk Taking", 5.0),
        ("excitement_seeking", "Excitement Seeking", 5.0),
        ("spontaneity", "Spontaneity", 5.0),
        ("adventurousness", "Adventurousness", 5.0),
        ("travel_desire", "Travel Desire", 5.0),
    ],
    "Work, Habits & Coping": [
        ("organization", "Organization", 5.0),
        ("leadership", "Leadership", 5.0),
        ("routine_preference", "Routine Preference", 5.0),
        ("planning", "Planning", 5.0),
        ("reading_habit", "Reading Habit", 5.0),
        ("sports_interest", "Sports Interest", 5.0),
        ("gadget_usage", "Gadget Usage", 5.0),
        ("work_style_collaborative", "Collaborative Work Style", 5.0),
        ("decision_speed", "Decision Speed", 5.0),
        ("stress_handling", "Stress Handling", 5.0),
    ],
}

ALL_FEATURES = [col for group in FEATURE_GROUPS.values() for col, _, _ in group]

PRESETS = {
    "Balanced (5.0)": {col: 5.0 for col in ALL_FEATURES},
    "High Extrovert": {
        **{col: 5.0 for col in ALL_FEATURES},
        "social_energy": 9.0,
        "alone_time_preference": 1.5,
        "talkativeness": 9.0,
        "group_comfort": 9.0,
        "party_liking": 9.0,
        "public_speaking_comfort": 8.5,
        "excitement_seeking": 8.5,
        "adventurousness": 8.5,
        "work_style_collaborative": 8.5,
        "deep_reflection": 2.5,
        "reading_habit": 3.0,
    },
    "High Introvert": {
        **{col: 5.0 for col in ALL_FEATURES},
        "social_energy": 1.5,
        "alone_time_preference": 9.0,
        "talkativeness": 2.0,
        "group_comfort": 2.0,
        "party_liking": 1.0,
        "public_speaking_comfort": 2.0,
        "excitement_seeking": 2.0,
        "adventurousness": 2.5,
        "work_style_collaborative": 2.0,
        "deep_reflection": 9.0,
        "reading_habit": 8.5,
    },
}


@st.cache_resource
def load_artifacts():
    with open(MODELS_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODELS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return model, scaler, label_encoder


def apply_preset(preset_name: str):
    values = PRESETS[preset_name]
    for col, val in values.items():
        st.session_state[f"slider_{col}"] = float(val)


def run_prediction(feature_dict: dict, model, scaler, label_encoder, expected_features: list):
    row_dict = {col: float(feature_dict.get(col, 5.0)) for col in expected_features}
    input_df = pd.DataFrame([row_dict])[expected_features]
    scaled_array = scaler.transform(input_df)
    scaled_df = pd.DataFrame(scaled_array, columns=expected_features)

    pred_encoded = model.predict(scaled_array)
    pred_label = label_encoder.inverse_transform(pred_encoded)[0]

    probs = None
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(scaled_array)[0]
        class_names = label_encoder.inverse_transform(model.classes_)
        probs = (
            pd.DataFrame({"Personality Type": class_names, "Probability": raw_probs})
            .sort_values("Probability", ascending=False)
            .reset_index(drop=True)
        )

    return pred_label, probs, input_df, scaled_df


st.title("Personality Type Predictor")
st.caption(
    "Adjust trait scores (0–10) or load a preset/dataset row to test predictions."
)

try:
    model, scaler, label_encoder = load_artifacts()
except FileNotFoundError as exc:
    st.error(f"Missing artifact file: {exc}")
    st.stop()

expected_features = (
    list(scaler.feature_names_in_)
    if hasattr(scaler, "feature_names_in_")
    else ALL_FEATURES
)

for col in ALL_FEATURES:
    default_val = next(
        val
        for group in FEATURE_GROUPS.values()
        for c, _, val in group
        if c == col
    )
    if f"slider_{col}" not in st.session_state:
        st.session_state[f"slider_{col}"] = float(default_val)

st.write("**Quick Presets:**")
p_cols = st.columns(len(PRESETS))
for idx, preset_name in enumerate(PRESETS):
    with p_cols[idx]:
        st.button(
            preset_name,
            key=f"preset_{idx}",
            on_click=apply_preset,
            args=(preset_name,),
            use_container_width=True,
        )

with st.form("personality_form"):
    tabs = st.tabs(list(FEATURE_GROUPS.keys()))
    for tab, (_, fields) in zip(tabs, FEATURE_GROUPS.items()):
        with tab:
            cols = st.columns(3)
            for idx, (col_name, label, _) in enumerate(fields):
                with cols[idx % 3]:
                    st.slider(
                        label=label,
                        min_value=0.0,
                        max_value=10.0,
                        step=0.1,
                        key=f"slider_{col_name}",
                    )

    submitted = st.form_submit_button("Predict Personality", type="primary")

active_inputs = {col: st.session_state[f"slider_{col}"] for col in ALL_FEATURES}

if submitted or "last_result" not in st.session_state:
    st.session_state["last_result"] = run_prediction(
        active_inputs, model, scaler, label_encoder, expected_features
    )

pred_label, probs, input_df, scaled_df = st.session_state["last_result"]

st.divider()
st.subheader(f"Predicted Personality Type: **{pred_label}**")

if probs is not None:
    m_cols = st.columns(len(probs))
    for col, (_, row) in zip(m_cols, probs.iterrows()):
        col.metric(
            label=row["Personality Type"],
            value=f"{row['Probability'] * 100:.2f}%",
        )
    st.bar_chart(probs.set_index("Personality Type")["Probability"], height=220)

with st.expander("Diagnostics: Check Raw, Scaled & Dataset Row Predictions"):
    st.write(f"**Expected feature count:** {len(expected_features)}")
    st.write(
        "**Column order matches scaler:** "
        f"`{list(input_df.columns) == list(expected_features)}`"
    )
    st.write("**Raw feature values sent to scaler:**")
    st.dataframe(input_df, use_container_width=True)
    st.write("**StandardScaler output sent to model.predict:**")
    st.dataframe(scaled_df, use_container_width=True)

    csv_candidates = [
        DATA_DIR / "personality_synthetic_dataset.csv",
        DATA_DIR / "personality_dataset.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is not None:
        df_sample = pd.read_csv(csv_path)
        row_idx = st.number_input(
            f"Test a real row from `{csv_path.name}`",
            min_value=0,
            max_value=max(0, len(df_sample) - 1),
            value=0,
            step=1,
        )
        sample_row = df_sample.iloc[int(row_idx)]
        sample_features = {
            col: sample_row[col]
            for col in expected_features
            if col in sample_row.index
        }
        s_label, s_probs, _, _ = run_prediction(
            sample_features, model, scaler, label_encoder, expected_features
        )
        actual_label = sample_row.get("personality_type", "N/A")
        st.write(
            f"**Row {int(row_idx)}** — Actual: `{actual_label}` | "
            f"Model Prediction: `{s_label}`"
        )
        if s_probs is not None:
            st.dataframe(s_probs, use_container_width=True)
    else:
        st.info(
            "Place `personality_synthetic_dataset.csv` or `personality_dataset.csv` "
            "in `data/` to test real rows inside the UI."
        )