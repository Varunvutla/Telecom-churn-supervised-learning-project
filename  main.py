import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)



file_path = "/Users/varunvutla/Downloads/telecom-churn-supervised-learning/data/telecom_churn.csv"

df = pd.read_csv(file_path)

print("Dataset Loaded Successfully")
print(df.head())

if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')


imputer = SimpleImputer(strategy='most_frequent')
df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

for column in df.columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column].astype(str))

X = df.drop('Churn', axis=1)
y = df['Churn']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)


model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy : {accuracy}")
print(f"Precision: {precision}")
print(f"Recall   : {recall}")
print(f"F1 Score : {f1}")

joblib.dump(model, 'models/churn_model.pkl')

report = classification_report(y_test, y_pred)

with open('outputs/classification_report.txt', 'w') as f:
    f.write(report)

with open('outputs/accuracy_results.txt', 'w') as f:
    f.write("MODEL PERFORMANCE RESULTS\n")
    f.write("=========================\n")
    f.write(f"Accuracy : {accuracy}\n")
    f.write(f"Precision: {precision}\n")
    f.write(f"Recall   : {recall}\n")
    f.write(f"F1 Score : {f1}\n")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png')
plt.close()


importance = model.feature_importances_
feature_names = X.columns

feature_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
})

feature_df = feature_df.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10, 6))
plt.barh(feature_df['Feature'], feature_df['Importance'])
plt.title('Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig('outputs/feature_importance.png')
plt.close()

feature_df.to_csv(
    'outputs/feature_importance.csv',
    index=False
)


print("\n===================================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("===================================")
print("Outputs saved in outputs folder")
print("Model saved in models folder")

print("\nGenerated Files:")
print("1. outputs/accuracy_results.txt")
print("2. outputs/classification_report.txt")
print("3. outputs/confusion_matrix.png")
print("4. outputs/feature_importance.png")
print("5. outputs/feature_importance.csv")
print("6. models/churn_model.pkl")
import pickle

# Save trained model
pickle.dump(model, open('model.pkl', 'wb'))
print("Model saved successfully")