# Credit Card Fraud Detection with SHAP

## Overview

An end-to-end machine learning project for detecting fraudulent credit card transactions using Apache Spark, SMOTE, Logistic Regression, Random Forest, XGBoost, SHAP, and FastAPI.

The system preprocesses transaction data, handles class imbalance, trains and compares multiple machine learning models, selects the best-performing model based on AUPRC, provides SHAP-based explanations, and serves predictions through a FastAPI backend and web dashboard.

## Key Highlights

- Implemented data preprocessing and feature engineering using PySpark
- Addressed severe class imbalance using SMOTE
- Trained and compared Logistic Regression, Random Forest, and XGBoost
- Used stratified 80/20 train-test splitting
- Selected the best-performing model using AUPRC
- Implemented SHAP for model explainability
- Generated SHAP summary, beeswarm, and waterfall plots
- Developed REST APIs using FastAPI
- Supported both single and batch transaction predictions
- Developed a web-based dashboard for interacting with the model

## Technologies Used

- Python
- Apache Spark (PySpark)
- Scikit-learn
- XGBoost
- Imbalanced-learn
- SHAP
- FastAPI
- Uvicorn
- Pandas
- NumPy
- Matplotlib
- HTML/CSS/JavaScript

## Machine Learning Workflow

```text
Credit Card Dataset
        |
        v
PySpark Preprocessing
        |
        v
Feature Engineering
        |
        v
Stratified Train-Test Split
        |
        v
SMOTE on Training Data
        |
        v
+-----------------------------+
| Model Training              |
|                             |
| Logistic Regression         |
| Random Forest               |
| XGBoost                     |
+-----------------------------+
        |
        v
Model Evaluation using AUPRC
        |
        v
Best Model Selection
        |
        v
SHAP Explainability
        |
        v
FastAPI Deployment
        |
        v
Web Dashboard

```

Machine Learning Models

- Logistic Regression : Used as a baseline classification model for detecting fraudulent transactions.

- Random Forest : An ensemble learning algorithm used to capture nonlinear relationships between transaction features.

- XGBoost : A gradient boosting algorithm used for high-performance classification of fraudulent transactions.

[The best-performing model is selected automatically based on AUPRC ]

Handling Class Imbalance

Credit card fraud datasets are highly imbalanced, with fraudulent transactions representing a small proportion of the total transactions.

SMOTE (Synthetic Minority Oversampling Technique) is used to address class imbalance.

SMOTE is applied only to the training data after the train-test split. The test dataset remains unchanged to avoid data leakage and maintain a realistic evaluation.

Model Evaluation

The primary evaluation metric used for model selection is:

- AUPRC (Area Under the Precision-Recall Curve) : AUPRC is suitable for highly imbalanced classification problems because it evaluates the relationship between precision and recall.

 - SHAP Explainability: SHAP (SHapley Additive exPlanations) is used to interpret model predictions and identify the contribution of individual features.

The project generates:

- SHAP Summary Plot
- SHAP Beeswarm Plot
- SHAP Waterfall Plot

These visualizations provide both global feature importance and transaction-level explanations.



FastAPI

The trained model is deployed using FastAPI.

API Endpoints
Method	Endpoint	Description
 - GET	/health	API health check
   
- POST	/predict	Predict a single transaction
  
- POST	/predict/batch	Predict multiple transactions
  
- POST	/explain	Generate SHAP explanation
  
- GET	/model/metrics	Retrieve model performance metrics
  
- GET	/model/features	Retrieve feature importance
  
API Documentation

After starting the server, the interactive API documentation is available at:

http://127.0.0.1:8000/docs

Dashboard

The project includes a web-based dashboard for interacting with the fraud detection system.

The dashboard provides:

- Single transaction prediction
  
- Batch prediction
  
- Model performance metrics
  
- Feature importance
  
- SHAP explanations
  
- Prediction results

Dashboard:

http://127.0.0.1:8000



Dataset: from kaggle

https://www.kaggle.com/mlg-ulb/creditcardfraud

Download the dataset and place it at: data/creditcard.csv


Project Structure
CREDIT-CARD-SHAP-DETECTION-2026-FINAL/
|
├── data/
|   └── creditcard.csv
|
├── models/
|   └── trained model files
|
├── outputs/
|   ├── model metrics
|   └── SHAP plots
|
├── dashboard.html
├── step1_spark_preprocess.py
├── step2_train_model.py
├── step3_api.py
├── test_api.py
├── requirements.txt


Installation

Clone the Repository
git clone https://github.com/Deepthi-1534/CREDIT-CARD-SHAP-DETECTION-2026-FINAL.git

Navigate to the Project
cd CREDIT-CARD-SHAP-DETECTION-2026-FINAL

Install Dependencies
pip install -r requirements.txt

Running the Project


Step 1: Data Preprocessing
python step1_spark_preprocess.py [This performs data preprocessing and feature engineering using Apache Spark.]

Step 2: Model Training
python step2_train_model.py [This trains Logistic Regression, Random Forest, and XGBoost models, compares their performance using AUPRC, selects the best model, and generates SHAP explanations.]

Step 3: Start the API
python step3_api.py

Open the dashboard: http://127.0.0.1:8000

Open the API documentation: http://127.0.0.1:8000/docs

Testing

Running the API tests using:

python test_api.py


RESULTS

Model performance is evaluated using AUPRC.

Add the actual results from your trained models below:

Model	:  AUPRC

Logistic Regression	 : 0.7190

Random Forest	: 0.8673

XGBoost	: 0.8603

Best Model : Random forest [AUPRC=0.8673]



This project demonstrates the implementation of an end-to-end machine learning solution covering:

- Data preprocessing
  
- Feature engineering
  
- Imbalanced data handling
  
- Machine learning model development
  
- Model evaluation
  
- Explainable AI
  
- REST API development
  
- Model deployment
  
- Dashboard integration
