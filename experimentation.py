# experimentation.py
import mlflow
from sklearn.model_selection import cross_val_score
import numpy as np

def run_experiments():
    """Run systematic experiments comparing models"""
    
    # Load preprocessed data
    df_processed, _ = preprocess_data(pd.read_csv('customer_churn_dataset.csv'))
    feature_columns = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
                     'PhoneService', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                     'Contract', 'PaymentMethod', 'MonthlyCharges', 'TotalCharges',
                     'TenureGroup', 'MonthlyToTotalRatio', 'AvgMonthlySpend']
    
    X = df_processed[feature_columns]
    y = df_processed['Churn']
    
    # Experiment with different feature sets
    feature_sets = {
        'all_features': feature_columns,
        'top_10_features': ['tenure', 'Contract', 'MonthlyCharges', 'TotalCharges', 
                           'InternetService', 'OnlineSecurity', 'PaymentMethod',
                           'SeniorCitizen', 'Partner', 'AvgMonthlySpend'],
        'business_critical': ['tenure', 'Contract', 'MonthlyCharges', 'TotalCharges', 
                            'InternetService', 'OnlineSecurity']
    }
    
    models = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'xgboost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    }
    
    results = []
    
    for feature_set_name, features in feature_sets.items():
        X_subset = X[features]
        
        for model_name, model in models.items():
            with mlflow.start_run(run_name=f"{feature_set_name}_{model_name}"):
                # Cross-validation scores
                cv_auc = cross_val_score(model, X_subset, y, cv=5, scoring='roc_auc')
                cv_f1 = cross_val_score(model, X_subset, y, cv=5, scoring='f1')
                
                mean_auc = np.mean(cv_auc)
                mean_f1 = np.mean(cv_f1)
                
                # Log results
                mlflow.log_param("feature_set", feature_set_name)
                mlflow.log_param("model", model_name)
                mlflow.log_metric("mean_auc", mean_auc)
                mlflow.log_metric("mean_f1", mean_f1)
                mlflow.log_metric("auc_std", np.std(cv_auc))
                
                results.append({
                    'feature_set': feature_set_name,
                    'model': model_name,
                    'mean_auc': mean_auc,
                    'mean_f1': mean_f1
                })
    
    # Convert to DataFrame for analysis
    results_df = pd.DataFrame(results)
    print("\nExperiment Results:")
    print(results_df.sort_values('mean_auc', ascending=False))
    
    return results_df

# Run experiments
experiment_results = run_experiments()