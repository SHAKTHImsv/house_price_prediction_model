from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('linear_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    features = [
        data['area'],
        data['bedrooms'],
        data['bathrooms'],
        data['stories'],
        data['mainroad'],
        data['guestroom'],
        data['basement'],
        data['hotwaterheating'],
        data['airconditioning'],
        data['parking'],
        data['prefarea'],
        data['furnishingstatus']
    ]

    # Scale 'area' feature only
    scaled_area = scaler.transform([[0, features[0]]])[0][1]
    features[0] = scaled_area

    # Predict scaled price
    scaled_price_pred = model.predict([features])[0]

    # Inverse transform the predicted price
    # scaler was fit on ['price', 'area'], so inverse transform requires two values
    # we give scaled_price_pred and 0 for 'area' (dummy), then take price (index 0)
    original_price = scaler.inverse_transform([[scaled_price_pred, 0]])[0][0]

    # Format price with commas and 2 decimals, for example
    formatted_price = f"{original_price:,.2f}"

    return jsonify({'predicted_price': formatted_price})

if __name__ == '__main__':
    app.run(debug=True)
