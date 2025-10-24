# app.py
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load model and preprocessing artifacts
model = joblib.load('best_xgb_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoders = joblib.load('label_encoders.pkl')

# Feature columns used in training
FEATURE_COLUMNS = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
                  'PhoneService', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                  'Contract', 'PaymentMethod', 'MonthlyCharges', 'TotalCharges']

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "message": "Churn Prediction API is running"})

@app.route('/predict_churn', methods=['POST'])
def predict_churn():
    try:
        # Get JSON data from request
        data = request.get_json()
        
        # Validate input
        if not data:
            return jsonify({"error": "No input data provided"}), 400
        
        # Create DataFrame from input
        input_df = pd.DataFrame([data])
        
        # Preprocess the input data
        processed_data = preprocess_input(input_df)
        
        # Make prediction
        prediction_proba = model.predict_proba(processed_data)[0]
        churn_probability = float(prediction_proba[1])
        prediction = int(churn_probability > 0.5)
        
        # Risk categorization
        if churn_probability < 0.3:
            risk_level = "Low"
        elif churn_probability < 0.7:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        response = {
            "churn_probability": churn_probability,
            "prediction": prediction,
            "risk_level": risk_level,
            "customer_id": data.get('customerID', 'Unknown')
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def preprocess_input(input_df):
    """Preprocess input data to match training format"""
    processed = input_df.copy()
    
    # Handle TotalCharges
    processed['TotalCharges'] = pd.to_numeric(processed['TotalCharges'], errors='coerce')
    processed['TotalCharges'].fillna(0, inplace=True)
    
    # Encode categorical variables
    categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                       'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                       'Contract', 'PaymentMethod']
    
    for col in categorical_cols:
        if col in processed.columns:
            # Handle unseen labels
            if processed[col].iloc[0] not in label_encoders[col].classes_:
                # Default to first category for unseen labels
                processed[col] = label_encoders[col].transform([label_encoders[col].classes_[0]])[0]
            else:
                processed[col] = label_encoders[col].transform([processed[col].iloc[0]])[0]
    
    # Create additional features
    processed['TenureGroup'] = pd.cut(processed['tenure'], 
                                    bins=[0, 12, 24, 36, 48, 60, 72], 
                                    labels=[1, 2, 3, 4, 5, 6]).astype(int)
    processed['MonthlyToTotalRatio'] = processed['MonthlyCharges'] / (processed['TotalCharges'] + 1)
    processed['AvgMonthlySpend'] = processed['TotalCharges'] / (processed['tenure'] + 1)
    
    # Select and order features
    feature_columns = FEATURE_COLUMNS + ['TenureGroup', 'MonthlyToTotalRatio', 'AvgMonthlySpend']
    processed = processed[feature_columns]
    
    return processed

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    try:
        data = request.get_json()
        
        if not data or 'customers' not in data:
            return jsonify({"error": "No customer data provided"}), 400
        
        predictions = []
        for customer in data['customers']:
            input_df = pd.DataFrame([customer])
            processed_data = preprocess_input(input_df)
            
            prediction_proba = model.predict_proba(processed_data)[0]
            churn_probability = float(prediction_proba[1])
            prediction = int(churn_probability > 0.5)
            
            if churn_probability < 0.3:
                risk_level = "Low"
            elif churn_probability < 0.7:
                risk_level = "Medium"
            else:
                risk_level = "High"
            
            predictions.append({
                "customer_id": customer.get('customerID', 'Unknown'),
                "churn_probability": churn_probability,
                "prediction": prediction,
                "risk_level": risk_level
            })
        
        return jsonify({"predictions": predictions})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)