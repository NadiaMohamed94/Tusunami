
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Tsunami Prediction System",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F4F8FB;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #063B5C;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        color: #52758A;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #075985;
        font-size: 22px;
        font-weight: bold;
    }

    div.stButton > button {
        background-color: #087EAA;
        color: white;
        border-radius: 10px;
        height: 50px;
        font-size: 17px;
        font-weight: bold;
        border: none;
    }

    div.stButton > button:hover {
        background-color: #075985;
        color: white;
    }

    .footer {
        text-align: center;
        color: #78909C;
        padding: 25px;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================================
# 4. FEATURE ENGINEERING
# =====================================================

def season_from_month(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Spring"

    elif month in [6, 7, 8]:
        return "Summer"

    else:
        return "Autumn"


# IMPORTANT:
# This mapping assumes alphabetical category codes.
# Verify it against the training notebook.

SEASON_ENCODING = {
    "Autumn": 0,
    "Spring": 1,
    "Summer": 2,
    "Winter": 3
}


def create_features(
    magnitude,
    cdi,
    mmi,
    sig,
    nst,
    dmin,
    gap,
    depth,
    latitude,
    longitude,
    year,
    month,
    is_major_quake,
    is_great_quake
):

    season = season_from_month(month)

    # Pacific region
    pacific_region = int(
        longitude >= 120 or longitude <= -60
    )

    # Engineered features
    impact_index = (
        magnitude * mmi * sig
    ) / (depth + 1)

    network_coverage = nst / (gap + 1)

    detection_quality = 1 / (dmin + 0.01)

    log_nst = np.log1p(nst)

    features = {
        "magnitude": magnitude,
        "cdi": cdi,
        "mmi": mmi,
        "sig": sig,
        "nst": nst,
        "dmin": dmin,
        "gap": gap,
        "depth": depth,
        "latitude": latitude,
        "longitude": longitude,
        "Year": year,
        "Month": month,
        "Season": SEASON_ENCODING[season],
        "pacific_region": pacific_region,
        "is_major_quake": int(is_major_quake),
        "is_great_quake": int(is_great_quake),
        "Impact_Index": impact_index,
        "network_coverage": network_coverage,
        "detection_quality": detection_quality,
        "log_nst": log_nst
    }

    return pd.DataFrame([features])


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🌊 Tsunami AI")

    st.markdown("---")

    st.markdown("### About the Project")

    st.write(
        """
        An ML-based system that analyzes
        earthquake characteristics and
        predicts tsunami-related outcomes.
        """
    )

    st.markdown("---")

    st.markdown("### Model Information")

    st.info("Model: XGBoost")

    st.info("Framework: Streamlit")

    st.info("Task: Binary Classification")

    st.markdown("---")

    st.caption("Tsunami Prediction Project | ML Portfolio")


# =====================================================
# 6. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🌊 Tsunami Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Earthquake Analysis & Machine Learning Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.info(
    "Enter earthquake measurements below to obtain "
    "a prediction from the trained machine learning model."
)


# =====================================================
# 7. INPUT FORM
# =====================================================

with st.form("tsunami_prediction_form"):

    st.markdown(
        '<p class="section-title">🌍 Earthquake Information</p>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        magnitude = st.number_input(
            "Magnitude",
            min_value=0.0,
            max_value=10.0,
            value=6.5,
            step=0.1
        )

        latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=0.0
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=120.0
        )

    with col2:

        depth = st.number_input(
            "Depth (km)",
            min_value=0.0,
            value=25.0
        )

        cdi = st.number_input(
            "CDI",
            min_value=0.0,
            value=3.0
        )

        mmi = st.number_input(
            "MMI",
            min_value=0.0,
            value=4.0
        )

    with col3:

        sig = st.number_input(
            "Significance",
            min_value=0,
            value=500
        )

        nst = st.number_input(
            "Number of Stations",
            min_value=0,
            value=20
        )

        dmin = st.number_input(
            "Minimum Distance",
            min_value=0.0,
            value=1.0
        )

    gap = st.number_input(
        "Azimuthal Gap",
        min_value=0.0,
        max_value=360.0,
        value=100.0
    )

    st.divider()

    st.markdown(
        '<p class="section-title">📅 Time Information</p>',
        unsafe_allow_html=True
    )

    time_col1, time_col2 = st.columns(2)

    with time_col1:

        year = st.number_input(
            "Year",
            min_value=1900,
            max_value=2100,
            value=2026
        )

    with time_col2:

        month = st.selectbox(
            "Month",
            options=list(range(1, 13)),
            index=5
        )

    st.divider()

    st.markdown(
        '<p class="section-title">⚙️ Earthquake Classification</p>',
        unsafe_allow_html=True
    )

    st.warning(
        "Set these two flags according to the exact "
        "magnitude thresholds used during model training."
    )

    flag_col1, flag_col2 = st.columns(2)

    with flag_col1:

        is_major_quake = st.checkbox(
            "Major Earthquake"
        )

    with flag_col2:

        is_great_quake = st.checkbox(
            "Great Earthquake"
        )

    st.divider()

    submitted = st.form_submit_button(
        "🌊 Predict Tsunami",
        use_container_width=True
    )


# =====================================================
# 8. PREDICTION
# =====================================================

if submitted:

    if depth < 0 or dmin < 0 or gap < 0 or nst < 0:
        st.error("Please enter valid non-negative measurements.")

    elif is_great_quake and not is_major_quake:
        st.error(
            "A great earthquake should also satisfy "
            "the major earthquake condition."
        )

    else:

        try:

            input_data = create_features(
                magnitude=magnitude,
                cdi=cdi,
                mmi=mmi,
                sig=sig,
                nst=nst,
                dmin=dmin,
                gap=gap,
                depth=depth,
                latitude=latitude,
                longitude=longitude,
                year=year,
                month=month,
                is_major_quake=is_major_quake,
                is_great_quake=is_great_quake
            )

            # Match training feature names and order

            if hasattr(model, "feature_names_in_"):

                expected_features = list(
                    model.feature_names_in_
                )

                input_data = input_data[
                    expected_features
                ]

            st.markdown("---")

            st.markdown(
                '<p class="section-title">📊 Prediction Results</p>',
                unsafe_allow_html=True
            )

            prediction = model.predict(input_data)[0]

            # Binary classification:
            # 1 = Tsunami
            # 0 = No Tsunami

            if prediction == 1:

                st.error(
                    "⚠️ Model Prediction: Tsunami"
                )

            elif prediction == 0:

                st.success(
                    "✅ Model Prediction: No Tsunami"
                )

            else:

                st.warning(
                    f"Model predicted class: {prediction}"
                )

            # Prediction probabilities

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_data
                )[0]

                st.subheader("Prediction Probabilities")

                classes = model.classes_

                prob_col1, prob_col2 = st.columns(2)

                for i, class_value in enumerate(classes):

                    probability = probabilities[i] * 100

                    if class_value == 1:
                        label = "Tsunami"
                        target_col = prob_col1

                    elif class_value == 0:
                        label = "No Tsunami"
                        target_col = prob_col2

                    else:
                        label = f"Class {class_value}"
                        target_col = prob_col1

                    with target_col:

                        st.metric(
                            label,
                            f"{probability:.2f}%"
                        )

                        st.progress(
                            float(probabilities[i])
                        )

            # Feature summary

            st.markdown("---")

            st.subheader("Earthquake Data Summary")

            summary_col1, summary_col2, summary_col3 = st.columns(3)

            summary_col1.metric(
                "Magnitude",
                f"{magnitude:.1f}"
            )

            summary_col2.metric(
                "Depth",
                f"{depth:.1f} km"
            )

            summary_col3.metric(
                "Season",
                season_from_month(month)
            )

            with st.expander("View all model input features"):

                st.dataframe(
                    input_data,
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Prediction Error: {e}"
            )


# =====================================================
# 9. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Tsunami Prediction System |
        Machine Learning Portfolio Project
        <br>
        Built with Python, XGBoost & Streamlit
        <br><br>
        This is an experimental ML prediction tool,
        not an official tsunami warning system.
    </div>
    """,
    unsafe_allow_html=True
)
