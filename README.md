This project predicts whether a telecom customer will leave the company or stay using supervised machine learning.

The model is trained using a Random Forest Classifier to analyze customer behavior and identify churn patterns.



## Project Objective

The goal of this project is to:

* Predict customer churn
* Identify customers likely to leave
* Improve customer retention strategies
* Build a real-world supervised learning model

---

## Dataset Information

Dataset Name:

**Telecom Customer Churn Dataset**

Dataset Path:

```text
data/telecom_churn.csv
```

Target Column:

```text
Churn
```

* Yes = Customer Leaves
* No = Customer Stays

---

## Project Structure

```text
telecom-churn-supervised-learning/
│
├── data/
│   └── telecom_churn.csv
│
├── notebooks/
│   └── analysis.ipynb
│
├── outputs/
│   ├── accuracy_results.txt
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── feature_importance.csv
│
├── models/
│   └── churn_model.pkl
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Joblib

---

## Machine Learning Algorithm

### Random Forest Classifier

Why used:

* Good accuracy
* Handles classification problems
* Reduces overfitting
* Works well for business datasets

---

## Project Workflow

### Step 1: Import Libraries

Import required Python libraries.

### Step 2: Load Dataset

Read telecom churn dataset.

### Step 3: Data Cleaning

* Remove customerID column
* Convert TotalCharges to numeric
* Handle missing values

### Step 4: Data Preprocessing

* Encode categorical columns
* Convert text data into numeric format

### Step 5: Feature Selection

* X = Features
* y = Target (Churn)

### Step 6: Train-Test Split

* 80% Training Data
* 20% Testing Data

### Step 7: Model Training

Train Random Forest model.

### Step 8: Prediction

Predict churn results.

### Step 9: Model Evaluation

Evaluate using:

* Accuracy
* Precision
* Recall
* F1 Score

### Step 10: Save Outputs

Save model reports and graphs.

---

## How to Run the Project

### 1. Activate Virtual Environment

```bash
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Project

```bash
python main.py
```

---

## Outputs Generated

Inside `outputs/` folder:

* accuracy_results.txt
* classification_report.txt
* confusion_matrix.png
* feature_importance.png
* feature_importance.csv

Inside `models/` folder:

* churn_model.pkl

---

## analysis.ipynb Purpose

Used for:

* Exploratory Data Analysis (EDA)
* Data Visualization
* Dataset Understanding
* Graph Analysis

---

## churn_model.pkl Purpose

Stores trained ML model.

Load model later using:

```python
import joblib

model = joblib.load('models/churn_model.pkl')
```

---

## Expected Accuracy

```text
80% to 90%
```

---

## GitHub Push Commands

```bash
git init
git add .
git commit -m "Telecom churn supervised learning project"
git branch -M main
git remote add origin YOUR_GITHUB_LINK
git push -u origin main
```

---

## Project Highlights

* Real-world business dataset
* Supervised Learning project
* Model saving
* Graph generation
* GitHub-ready structure
* Resume-ready project
* Interview-friendly project

---

## Future Improvements

* Hyperparameter tuning
* XGBoost model
* Cross-validation
* Dashboard integration
* Flask deployment

---

## Conclusion

This project predicts telecom customer churn using supervised learning.

It demonstrates:

* Data preprocessing
* Model training
* Performance evaluation
* Data visualization
* Model saving
* Real-world business use case
>>>>>>> f6b1582 (Telecom churn supervised learning project)
