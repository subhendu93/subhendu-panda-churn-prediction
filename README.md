# subhendu-panda-churn-prediction

To run the complete solution:
1. Install dependencies:
bash
pip install -r requirements.txt
1. Train models and generate insights:
bash
python churn_modeling.py
python business_insights.py
1. Start the API service:
bash
python app.py
1. Test the API:
bash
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
1. Build and run with Docker:
bash
docker build -t churn-prediction-api .
docker run -p 5000:5000 churn-prediction-api









