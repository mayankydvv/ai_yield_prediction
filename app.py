from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import numpy as np
from os import abort
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
CORS(app)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'  # Create this folder
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # Ensure the folder exists

# Load the model and the Yeo-Johnson transformer
model2 = joblib.load('agro_yield.pkl')
model = joblib.load('agros_yield.pkl')
transformer = joblib.load('yeo_johnson_transformer.pkl')

@app.route('/')
def index():
    try:
        return render_template('index2.html')
    except FileNotFoundError:
        abort(404)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' in request.files:  # Check if a file was uploaded
            file = request.files['file']
            if file.filename != '':
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)

                try:
                    df = pd.read_csv(file_path)
                    # Data Preprocessing for CSV upload (Crucial)
                    # 1. Ensure the CSV has the same columns as your training data
                    # 2. Handle any missing values (e.g., imputation) if needed.
                    # 3. One-hot encode categorical features (State, Season, Crop) if they weren't already.
                    # Example:
                    for col in ['State', 'Season', 'Crop']:
                        if col in df.columns:
                            df = pd.get_dummies(df, columns=[col], prefix=col)
                    # ... other preprocessing steps as needed ...
                    # transformed_data = transformer.transform(df)
                    prediction1 = model2.predict(df)
                    return jsonify({'predicted_yield': prediction1.tolist()}), 200
                except Exception as e:
                     return jsonify({'error': f"Error processing uploaded CSV: {str(e)}"}), 400
                finally:
                    os.remove(file_path)  # Clean up the uploaded file

        else: # if file is not uploaded, process individual form inputs
            data = request.get_json()
            input_data = {
              'Area': float(data.get('area', 0)),
              'Production': float(data.get('production', 0)),
              'Annual_Rainfall': float(data.get('annual_rainfall', 0)),
              'Fertilizer': float(data.get('fertilizer', 0)),
          }
            crops = [
              'Arhar/Tur', 'Bajra', 'Banana', 'Barley', 'Black pepper', 'Cardamom',
              'Cashewnut', 'Castor seed', 'Coconut ', 'Coriander', 'Cotton(lint)',
              'Cowpea(Lobia)', 'Dry chillies', 'Garlic', 'Ginger', 'Gram',
              'Groundnut', 'Guar seed', 'Horse-gram', 'Jowar', 'Jute', 'Khesari',
              'Linseed', 'Maize', 'Masoor', 'Mesta', 'Moong(Green Gram)',
              'Moth', 'Niger seed', 'Oilseeds total', 'Onion', 'Other  Rabi pulses',
              'Other Cereals', 'Other Kharif pulses', 'Other Summer Pulses',
              'Peas & beans (Pulses)', 'Potato', 'Ragi', 'Rapeseed &Mustard',
              'Rice', 'Safflower', 'Sannhamp', 'Sesamum', 'Small millets',
              'Soyabean', 'Sugarcane', 'Sunflower', 'Sweet potato', 'Tapioca',
              'Tobacco', 'Turmeric', 'Urad', 'Wheat', 'other oilseeds'
          ]
            for crop in crops:
              input_data[f"Crop_{crop}"] = 0
        
          # Set the correct crop feature to 1 based on input
            crop_feature = f"Crop_{data['crop_type']}"
            if crop_feature in input_data:
              input_data[crop_feature] = 1
        
          # Add season features
            seasons = ['Kharif     ', 'Rabi       ', 'Summer     ', 'Whole Year ', 'Winter     ']
            for season in seasons:
              input_data[f"Season_{season}"] = 0
                  # Set the correct season feature to 1 based on input
            season_feature = f"Season_{data['season']}"
            if season_feature in input_data:
              input_data[season_feature] = 1

            states = [
              'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh', 'Delhi', 'Goa',
              'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jammu and Kashmir',
              'Jharkhand', 'Karnataka', 'Kerala', 'Madhya Pradesh', 'Maharashtra',
              'Manipur', 'Meghalaya', 'Mizoram', 'Nagaland', 'Odisha',
              'Puducherry', 'Punjab', 'Sikkim', 'Tamil Nadu', 'Telangana',
              'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
          ]
            for state in states:
             input_data[f"State_{state}"] = 0
        
#         # Set the correct state feature to 1 based on input
            state_feature = f"State_{data['state']}"
            if state_feature in input_data:
              input_data[state_feature] = 1
        
          # Convert to DataFrame
            input_df = pd.DataFrame([input_data])
        
            print("Input DataFrame columns:", input_df.columns.tolist())
            transformed_data = transformer.transform(input_df)
            prediction = model.predict(transformed_data)
            return jsonify({'predicted_yield': prediction.tolist()}), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)