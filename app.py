from flask import Flask, request, render_template_string
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load('car_price_model.pkl')
encoder = joblib.load('encoder.pkl')

cat_features = ['Fuel_Type', 'Seller_Type', 'Transmission']
num_features = ['Year', 'Present_Price', 'Kms_Driven', 'Owner']

html = """ ... """  # Copy your HTML form code here


@app.route('/')
def home():
    return render_template_string(html)


@app.route('/predict', methods=['POST'])
def predict():
    Year = int(request.form['Year'])
    Present_Price = float(request.form['Present_Price'])
    Kms_Driven = int(request.form['Kms_Driven'])
    Owner = int(request.form['Owner'])
    Fuel_Type = request.form['Fuel_Type']
    Seller_Type = request.form['Seller_Type']
    Transmission = request.form['Transmission']

    data = {'Year': Year, 'Present_Price': Present_Price, 'Kms_Driven': Kms_Driven,
            'Owner': Owner, 'Fuel_Type': Fuel_Type, 'Seller_Type': Seller_Type, 'Transmission': Transmission}

    df = pd.DataFrame([data])
    encoded = encoder.transform(df[cat_features])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_features))
    final_df = pd.concat([df[num_features], encoded_df], axis=1)
    prediction = model.predict(final_df)
    output = round(prediction[0], 2)

    return render_template_string(html, prediction_text=f"Predicted Price: ₹ {output} Lakh")


if __name__ == "__main__":
    app.run(debug=True)
