# churn_modeling.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, roc_curve
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import mlflow
import mlflow.sklearn
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('customer_churn_dataset.csv')
print(f"Dataset shape: {df.shape}")
print(f"Churn distribution:\n{df['Churn'].value_counts(normalize=True)}")

# Data preprocessing
def preprocess_data(df):
    df_processed = df.copy()
    
    # Handle TotalCharges - convert to numeric, fill missing with 0
    df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')
    df_processed['TotalCharges'].fillna(0, inplace=True)
    
    # Encode categorical variables
    categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                      'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                      'Contract', 'PaymentMethod']
    
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
        label_encoders[col] = le
    
    # Create new features
    df_processed['TenureGroup'] = pd.cut(df_processed['tenure'], 
                                       bins=[0, 12, 24, 36, 48, 60, 72], 
                                       labels=[1, 2, 3, 4, 5, 6])
    df_processed['MonthlyToTotalRatio'] = df_processed['MonthlyCharges'] / (df_processed['TotalCharges'] + 1)
    df_processed['AvgMonthlySpend'] = df_processed['TotalCharges'] / (df_processed['tenure'] + 1)
    
    return df_processed, label_encoders

df_processed, label_encoders = preprocess_data(df)

# Feature selection
feature_columns = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
                  'PhoneService', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                  'Contract', 'PaymentMethod', 'MonthlyCharges', 'TotalCharges',
                  'TenureGroup', 'MonthlyToTotalRatio', 'AvgMonthlySpend']

X = df_processed[feature_columns]
y = df_processed['Churn']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# Initialize MLflow
mlflow.set_experiment("Customer_Churn_Prediction")

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n{model_name} Performance:")
    print(f"AUC-ROC: {auc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()
    
    return auc, f1

# Baseline Models
with mlflow.start_run(run_name="Logistic_Regression_Baseline"):
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    lr_auc, lr_f1 = evaluate_model(lr, X_test_scaled, y_test, "Logistic Regression")
    
    mlflow.log_metric("auc", lr_auc)
    mlflow.log_metric("f1_score", lr_f1)
    mlflow.sklearn.log_model(lr, "logistic_regression")

with mlflow.start_run(run_name="Random_Forest_Baseline"):
    rf = RandomForestClassifier(random_state=42, n_estimators=100)
    rf.fit(X_train, y_train)
    rf_auc, rf_f1 = evaluate_model(rf, X_test, y_test, "Random Forest")
    
    mlflow.log_metric("auc", rf_auc)
    mlflow.log_metric("f1_score", rf_f1)
    mlflow.sklearn.log_model(rf, "random_forest")

# XGBoost with Hyperparameter Tuning
with mlflow.start_run(run_name="XGBoost_Optimized"):
    xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1],
        'subsample': [0.8, 0.9]
    }
    
    grid_search = GridSearchCV(xgb_model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_xgb = grid_search.best_estimator_
    xgb_auc, xgb_f1 = evaluate_model(best_xgb, X_test, y_test, "XGBoost")
    
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_metric("auc", xgb_auc)
    mlflow.log_metric("f1_score", xgb_f1)
    mlflow.sklearn.log_model(best_xgb, "xgboost")

# Neural Network
with mlflow.start_run(run_name="Neural_Network"):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    history = model.fit(X_train_scaled, y_train, 
                      epochs=50, batch_size=32, 
                      validation_split=0.2, verbose=0)
    
    # Predict probabilities
    y_pred_proba_nn = model.predict(X_test_scaled).flatten()
    y_pred_nn = (y_pred_proba_nn > 0.5).astype(int)
    
    nn_auc = roc_auc_score(y_test, y_pred_proba_nn)
    nn_f1 = f1_score(y_test, y_pred_nn)
    
    print(f"\nNeural Network Performance:")
    print(f"AUC-ROC: {nn_auc:.4f}")
    print(f"F1-Score: {nn_f1:.4f}")
    
    mlflow.log_metric("auc", nn_auc)
    mlflow.log_metric("f1_score", nn_f1)
    mlflow.keras.log_model(model, "neural_network")

# Model Comparison
models_comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'Neural Network'],
    'AUC-ROC': [lr_auc, rf_auc, xgb_auc, nn_auc],
    'F1-Score': [lr_f1, rf_f1, xgb_f1, nn_f1]
})

print("\nModel Comparison:")
print(models_comparison)

# Feature Importance for best model
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': best_xgb.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Feature Importances:")
print(feature_importance.head(10))

# Save artifacts
import joblib
joblib.dump(best_xgb, 'best_xgb_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')

print("\nBest model and preprocessing artifacts saved!")