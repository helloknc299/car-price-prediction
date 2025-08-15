import streamlit as st
import pickle
import pandas as pd

# Load model and encoder
model = pickle.load(open("model.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

st.title("Car Price Prediction")

# Input fields
year = st.number_input("Year of Purchase", min_value=1990, max_value=2025, value=2015)
present_price = st.number_input("Present Price (in Lakhs)", min_value=0.0, format="%.2f")
kms_driven = st.number_input("KMs Driven", min_value=0)
fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
owner = st.number_input("Number of Owners", min_value=0, max_value=3)

if st.button("Predict Price"):
    # Create DataFrame from user input
    input_df = pd.DataFrame([[year, present_price, kms_driven, fuel_type, seller_type, transmission, owner]],
                            columns=['Year', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission',
                                     'Owner'])

    # Encode categorical variables
    encoded_cats = encoder.transform(input_df[['Fuel_Type', 'Seller_Type', 'Transmission']])
    encoded_df = pd.DataFrame(encoded_cats, columns=encoder.get_feature_names_out())

    # Drop original categorical columns and concat encoded ones
    input_df = pd.concat([input_df.drop(['Fuel_Type', 'Seller_Type', 'Transmission'], axis=1), encoded_df], axis=1)

    # Predict
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Selling Price: ₹ {prediction:.2f} Lakhs")
