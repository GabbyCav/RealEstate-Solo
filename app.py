from pathlib import Path

import pandas as pd
import streamlit as st
from pycaret.regression import load_model, predict_model


# Files kept in the same folder as app.py
APP_DIR = Path(__file__).resolve().parent
MODEL_NAME = APP_DIR / "real_estate_price_model"
DATA_FILE = APP_DIR / "RealEstate_cleaned.csv"

FEATURES = ["beds", "baths", "size_sqft", "lot_size_sqft", "zip_code"]

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)


@st.cache_resource
def get_model():
    """Load the saved PyCaret model once."""
    return load_model(str(MODEL_NAME), verbose=False)


@st.cache_data
def get_zip_codes():
    """Get the ZIP codes that appeared in the training dataset."""
    data = pd.read_csv(DATA_FILE, usecols=["zip_code"])
    return sorted(data["zip_code"].dropna().astype(int).astype(str).unique())


def predict_price(input_df):
    """Return the price predicted for one house."""
    result = predict_model(get_model(), data=input_df)
    return float(result.iloc[0]["prediction_label"])


# Check that the required files are available.
if not MODEL_NAME.with_suffix(".pkl").exists():
    st.error("Could not find real_estate_price_model.pkl beside app.py.")
    st.stop()

if not DATA_FILE.exists():
    st.error("Could not find RealEstate_cleaned.csv beside app.py.")
    st.stop()

zip_codes = get_zip_codes()

# Sidebar: similar to the insurance demo
st.sidebar.title("🏠 House Price Predictor")
mode = st.sidebar.selectbox(
    "How would you like to predict?",
    ["Online", "Batch"]
)
st.sidebar.info(
    "Enter a home's details to estimate its price, or upload a CSV "
    "to predict prices for multiple homes."
)
st.sidebar.caption("Built with Streamlit and a PyCaret regression model.")

st.title("House Price Prediction App")
st.write(
    "Estimate a house price using bedrooms, bathrooms, living area, "
    "lot size, and ZIP code."
)

if mode == "Online":
    st.subheader("Enter house details")

    # Keep this outside the form so changing units updates the lot-size input.
    lot_unit = st.radio(
        "Lot size unit",
        ["Square feet", "Acres"],
        horizontal=True
    )

    with st.form("house_form"):
        left, right = st.columns(2)

        with left:
            beds = st.number_input(
                "Bedrooms", min_value=1, max_value=20, value=3
            )
            baths = st.number_input(
                "Bathrooms", min_value=0.5, max_value=10.0,
                value=2.0, step=0.5
            )
            size_sqft = st.number_input(
                "Living area (sqft)", min_value=1.0,
                value=1800.0, step=100.0
            )

        with right:
            if lot_unit == "Square feet":
                lot_size = st.number_input(
                    "Lot size (sqft)", min_value=0.0,
                    value=5000.0, step=100.0,
                    key="lot_sqft"
                )
            else:
                lot_size = st.number_input(
                    "Lot size (acres)", min_value=0.0,
                    value=0.15, step=0.01,
                    key="lot_acres"
                )

            lot_unknown = st.checkbox("I don't know the lot size")

            zip_code = st.selectbox(
                "ZIP code",
                zip_codes,
                index=zip_codes.index("98144")
                if "98144" in zip_codes else 0
            )

        submitted = st.form_submit_button("Predict price")

    if submitted:
        if lot_unknown:
            lot_size_sqft = float("nan")
        elif lot_unit == "Acres":
            lot_size_sqft = lot_size * 43560
        else:
            lot_size_sqft = lot_size

        house = pd.DataFrame([{
            "beds": beds,
            "baths": baths,
            "size_sqft": size_sqft,
            "lot_size_sqft": lot_size_sqft,
            "zip_code": str(zip_code)
        }])

        try:
            estimated_price = predict_price(house)
            st.metric("Estimated house price", f"${estimated_price:,.0f}")
            st.caption("This is a model estimate, not a property appraisal.")
        except Exception as error:
            st.error(f"Prediction failed: {error}")

else:
    st.subheader("Predict prices from a CSV")
    st.write(
        "Upload a CSV with these columns: `beds`, `baths`, `size_sqft`, "
        "`lot_size_sqft`, and `zip_code`. A `price` column is optional."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)
            missing_columns = [
                column for column in FEATURES
                if column not in uploaded_data.columns
            ]

            if missing_columns:
                st.error(
                    "Missing columns: " + ", ".join(missing_columns)
                )
            else:
                model_input = uploaded_data[FEATURES].copy()

                for column in [
                    "beds", "baths", "size_sqft", "lot_size_sqft"
                ]:
                    model_input[column] = pd.to_numeric(
                        model_input[column], errors="coerce"
                    )

                # Match the ZIP-code format used during training.
                model_input["zip_code"] = (
                    model_input["zip_code"]
                    .astype("string")
                    .str.replace(r"\.0$", "", regex=True)
                )

                required = ["beds", "baths", "size_sqft", "zip_code"]
                if model_input[required].isna().any().any():
                    st.error(
                        "Some rows have missing or invalid required values. "
                        "Only lot_size_sqft may be blank."
                    )
                elif not model_input["zip_code"].isin(zip_codes).all():
                    st.error(
                        "Some ZIP codes were not present in the training data."
                    )
                else:
                    predictions = predict_model(
                        get_model(), data=model_input
                    )

                    results = uploaded_data.copy()
                    results["predicted_price"] = (
                        predictions["prediction_label"].to_numpy()
                    )

                    st.success(f"Predicted {len(results)} house prices.")
                    st.dataframe(results, use_container_width=True)

                    st.download_button(
                        "Download predictions",
                        data=results.to_csv(index=False).encode("utf-8"),
                        file_name="house_price_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Could not process the CSV: {error}")