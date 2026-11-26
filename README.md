# House Price Prediction App

A Streamlit app that estimates house prices using a regression model trained with PyCaret.

## Features

- **Online prediction:** Enter details for one house.
- **Batch prediction:** Upload a CSV to predict prices for multiple houses and download the results.
- Enter lot size in square feet or acres. The app converts acres to square feet before prediction.

## Model inputs

| Column | Description |
| --- | --- |
| `beds` | Number of bedrooms |
| `baths` | Number of bathrooms |
| `size_sqft` | Living area in square feet |
| `lot_size_sqft` | Lot area in square feet; can be blank |
| `zip_code` | ZIP code from the training dataset |

The model predicts `price`. The saved PyCaret pipeline includes the preprocessing needed for missing lot sizes and ZIP codes.

## Run locally

1. Open this project folder in VS Code.
2. Select the Python environment with the packages listed in `requirements.txt`.
3. Install the dependencies if needed:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   python -m streamlit run app.py
   ```

5. Open the local URL shown in the terminal.

## Batch CSV format

Upload a CSV containing `beds`, `baths`, `size_sqft`, `lot_size_sqft`, and `zip_code`. A `price` column is optional. The app adds a `predicted_price` column to the downloadable results.

`RealEstate_cleaned.csv` is an example of the expected format.

## Project files

- `app.py` — Streamlit application
- `real_estate_price_model.pkl` — saved PyCaret model and preprocessing pipeline
- `RealEstate_cleaned.csv` — formatted dataset
- `requirements.txt` — Python dependencies

## Limitations

Predictions are estimates, not property appraisals. The model was trained on the supplied dataset and may be less reliable for unusual properties or properties outside the ZIP codes represented in that data.
