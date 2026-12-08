
import streamlit as st
import pandas as pd
import joblib
import sys
import streamlit as st

st.write("Python version:", sys.version)
st.write("Joblib version:", joblib.__version__)
import os

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Online Shopping Purchase Prediction",
    page_icon="🛒",
    layout="wide"
)

# -----------------------------
# LOAD TRAINED MODELS
# -----------------------------

@st.cache_resource
def load_models():
    rf_model = joblib.load("rf_model.joblib")
    xgb_model = joblib.load("xgb_model.joblib")
    return rf_model, xgb_model

try:
    rf_model, xgb_model = load_models()
except Exception as e:
    st.error("Could not load the trained models.")
    st.error(str(e))
    st.info("Make sure both model files are in the same folder as app.py.")
    st.stop()

# -----------------------------
# WEBSITE TITLE
# -----------------------------

st.title("🛒 Online Shopping Purchase Prediction")

st.markdown(
    """
    ### Predict whether a website visitor will make a purchase.

    Enter the visitor's shopping session information below.
    Both machine learning models will analyze the information
    and predict the purchase intention.
    """
)

st.divider()

# -----------------------------
# INPUT FORM
# -----------------------------

st.subheader("1. Shopping Session Information")

with st.form("prediction_form"):

    st.markdown("#### Page Visit Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        administrative = st.number_input(
            "Administrative",
            min_value=0,
            value=2,
            step=1,
            help="Number of administrative pages visited."
        )

        informational = st.number_input(
            "Informational",
            min_value=0,
            value=1,
            step=1
        )

    with col2:
        administrative_duration = st.number_input(
            "Administrative Duration",
            min_value=0.0,
            value=30.0
        )

        informational_duration = st.number_input(
            "Informational Duration",
            min_value=0.0,
            value=15.0
        )

    with col3:
        product_related = st.number_input(
            "Product Related",
            min_value=0,
            value=15,
            step=1
        )

        product_related_duration = st.number_input(
            "Product Related Duration",
            min_value=0.0,
            value=500.0
        )

    st.markdown("#### Shopping Behavior")

    col4, col5, col6 = st.columns(3)

    with col4:
        bounce_rates = st.number_input(
            "Bounce Rates",
            min_value=0.0,
            max_value=1.0,
            value=0.02,
            format="%.4f"
        )

    with col5:
        exit_rates = st.number_input(
            "Exit Rates",
            min_value=0.0,
            max_value=1.0,
            value=0.04,
            format="%.4f"
        )

    with col6:
        page_values = st.number_input(
            "Page Values",
            min_value=0.0,
            value=20.0
        )

    special_day = st.slider(
        "Special Day",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1
    )

    st.markdown("#### Visitor Information")

    col7, col8, col9 = st.columns(3)

    with col7:
        month = st.selectbox(
            "Month",
            [
                "Jan", "Feb", "Mar", "Apr",
                "May", "June", "Jul", "Aug",
                "Sep", "Oct", "Nov", "Dec"
            ],
            index=10
        )

        operating_systems = st.selectbox(
            "Operating Systems",
            list(range(1, 9)),
            index=1
        )

    with col8:
        browser = st.selectbox(
            "Browser",
            list(range(1, 14)),
            index=1
        )

        region = st.selectbox(
            "Region",
            list(range(1, 10)),
            index=0
        )

    with col9:
        traffic_type = st.selectbox(
            "Traffic Type",
            list(range(1, 21)),
            index=1
        )

        visitor_type = st.selectbox(
            "Visitor Type",
            [
                "Returning_Visitor",
                "New_Visitor",
                "Other"
            ]
        )

    weekend = st.selectbox(
        "Is it a Weekend?",
        [False, True],
        format_func=lambda x: "Yes" if x else "No"
    )

    st.divider()

    predict_button = st.form_submit_button(
        "🔍 Predict Purchase",
        use_container_width=True
    )

# -----------------------------
# MAKE PREDICTIONS
# -----------------------------

if predict_button:

    # Prepare user input using the exact dataset column names
    input_data = pd.DataFrame([{
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_related_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": operating_systems,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "VisitorType": visitor_type,
        "Weekend": weekend
    }])

    # Predict using both models
    rf_prediction = int(rf_model.predict(input_data)[0])
    xgb_prediction = int(xgb_model.predict(input_data)[0])

    # Get probability of purchase (class 1)
    def get_purchase_probability(model, data):
        probabilities = model.predict_proba(data)[0]
        classes = list(model.named_steps["model"].classes_)
        purchase_index = classes.index(1)
        return float(probabilities[purchase_index])

    rf_probability = get_purchase_probability(
        rf_model, input_data
    )

    xgb_probability = get_purchase_probability(
        xgb_model, input_data
    )

    # -----------------------------
    # DISPLAY RESULTS
    # -----------------------------

    st.divider()
    st.subheader("2. Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🌳 Random Forest")

        if rf_prediction == 1:
            st.success("Purchase Predicted")
        else:
            st.warning("No Purchase Predicted")

        st.metric(
            "Purchase Probability",
            f"{rf_probability * 100:.2f}%"
        )

        st.progress(rf_probability)

    with col2:
        st.markdown("### ⚡ XGBoost")

        if xgb_prediction == 1:
            st.success("Purchase Predicted")
        else:
            st.warning("No Purchase Predicted")

        st.metric(
            "Purchase Probability",
            f"{xgb_probability * 100:.2f}%"
        )

        st.progress(xgb_probability)

    # -----------------------------
    # COMPARE RESULTS
    # -----------------------------

    st.divider()
    st.subheader("3. Model Comparison")

    comparison = pd.DataFrame({
        "Model": ["Random Forest", "XGBoost"],
        "Prediction": [
            "Purchase" if rf_prediction == 1 else "No Purchase",
            "Purchase" if xgb_prediction == 1 else "No Purchase"
        ],
        "Purchase Probability (%)": [
            round(rf_probability * 100, 2),
            round(xgb_probability * 100, 2)
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    if rf_prediction == xgb_prediction:
        if rf_prediction == 1:
            st.success(
                "Both models predict that the visitor is likely to purchase."
            )
        else:
            st.info(
                "Both models predict that the visitor is unlikely to purchase."
            )
    else:
        st.warning(
            "The two models disagree. Their predictions are different."
        )

    # -----------------------------
    # INPUT SUMMARY
    # -----------------------------

    with st.expander("View Submitted Information"):
        st.dataframe(input_data, use_container_width=True)

# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "Online Shopping Purchase Prediction | "
    "Powered by Random Forest and XGBoost"
)
