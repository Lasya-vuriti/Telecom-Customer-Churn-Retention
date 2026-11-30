import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
from pathlib import Path

df = pd.read_csv(Path(__file__).parent / 'telecom_churn.csv')

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
categorical_cols.remove('customer_id')

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

X = df.drop(['customer_id', 'churn'], axis=1)
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)

lr_pred = lr_model.predict_proba(X_test_scaled)[:, 1]
rf_pred = rf_model.predict_proba(X_test)[:, 1]

print("Logistic Regression AUC:", roc_auc_score(y_test, lr_pred))
print("Random Forest AUC:", roc_auc_score(y_test, rf_pred))
print("\nLogistic Regression Report:")
print(classification_report(y_test, (lr_pred > 0.5).astype(int)))
print("\nRandom Forest Report:")
print(classification_report(y_test, (rf_pred > 0.5).astype(int)))

joblib.dump({
    'model': rf_model,
    'scaler': scaler,
    'label_encoders': label_encoders,
    'feature_names': X.columns.tolist(),
    'categorical_cols': categorical_cols
}, Path(__file__).parent / 'churn_model.pkl')

print("\nModel saved to churn_model.pkl")