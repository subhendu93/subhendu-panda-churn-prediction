# Customer Churn Prediction

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models
```bash
python churn_modeling.py
python business_insights.py
```

### 3. Start API
```bash
python app.py
```

### 4. Test API
```bash
curl -X POST http://localhost:5000/predict_churn \
  -H "Content-Type: application/json" \
  -d '{
    "customerID": "CUST00001",
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 72,
    "PhoneService": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "Contract": "One year",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 73.53,
    "TotalCharges": 5294.21
  }'
```

### 5. Docker (Optional)
```bash
docker build -t churn-prediction-api .
docker run -p 5000:5000 churn-prediction-api
```
