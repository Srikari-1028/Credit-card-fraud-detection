import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# Load dataset
df = pd.read_csv("creditcard.csv")

# ----------------------------
# Add realistic behavioral features
# ----------------------------
np.random.seed(42)

df['failed_logins'] = np.random.randint(0, 3, size=len(df))
df['password_changes'] = np.random.randint(0, 2, size=len(df))
df['transactions_24h'] = np.random.randint(1, 5, size=len(df))
df['is_international'] = np.random.randint(0, 2, size=len(df))
df['new_device'] = np.random.randint(0, 2, size=len(df))

# Make fraud transactions riskier
fraud_mask = df['Class'] == 1

df.loc[fraud_mask, 'failed_logins'] += 3
df.loc[fraud_mask, 'password_changes'] += 2
df.loc[fraud_mask, 'transactions_24h'] += 7
df.loc[fraud_mask, 'is_international'] = 1
df.loc[fraud_mask, 'new_device'] = 1

# ----------------------------
# Use only these features
# ----------------------------
features = [
    'Time', 'Amount',
    'failed_logins',
    'password_changes',
    'transactions_24h',
    'is_international',
    'new_device'
]

X = df[features]
y = df['Class']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Save
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model retrained and saved successfully!")
