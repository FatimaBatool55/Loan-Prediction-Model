# Loan Prediction

## Overview
This project builds a machine learning model to predict whether a loan application will be approved or not. It uses applicant information such as income, marital status, education, credit history, and property area to train classification models and compares their performance.

## Dataset
The dataset used is Loan_Prediction_Dataset.csv, which contains 614 records and 13 columns including Loan ID, Gender, Married, Dependents, Education, Self Employed, Applicant Income, Coapplicant Income, Loan Amount, Loan Amount Term, Credit History, Property Area, and Loan Status.

## Project Workflow

### 1. Data Loading
The dataset is loaded using pandas and initial exploration is done to understand its structure, shape, and sample records.

### 2. Handling Missing Values
Missing values are identified across several columns. Numeric columns such as LoanAmount, Loan_Amount_Term, and Credit_History are filled using the median value, while categorical columns such as Gender, Married, Dependents, and Self_Employed are filled using the mode value.

### 3. Feature Engineering
A new Total_Income feature is created by combining Applicant Income and Coapplicant Income. This is then transformed using a log transformation to create an Income_Log feature, which helps normalize the income distribution. The original income columns are then dropped.

### 4. Encoding Categorical Variables
Categorical columns including Gender, Married, Dependents, Education, Self_Employed, and Property_Area are converted into numerical form using Label Encoding so that the models can process them.

### 5. Feature Selection
The Loan_ID and Loan_Status columns are separated from the feature set, with Loan_Status used as the target variable and also label encoded.

### 6. Train Test Split
The dataset is split into training and testing sets with an 80 to 20 ratio to evaluate model performance on unseen data.

### 7. Feature Scaling
The feature set is standardized using StandardScaler to bring all numerical values onto a comparable scale before training the models.

### 8. Model Training
Two classification models are trained and compared, a Random Forest Classifier and a Decision Tree Classifier, both using the same training data.

### 9. Model Evaluation
Both models are evaluated using accuracy, precision, recall, and confusion matrix to compare their performance in predicting loan approval.

## Results

Random Forest Classifier
Accuracy 77.24 percent
Precision 75.49 percent
Recall 96.25 percent

Decision Tree Classifier
Accuracy 65.85 percent
Precision 73.75 percent
Recall 73.75 percent

The Random Forest model outperformed the Decision Tree model in overall accuracy and recall.

## Technologies Used
Python
Pandas
NumPy
Scikit learn

## How to Run
1. Clone this repository
2. Install the required libraries using pip install numpy pandas scikit learn
3. Place the Loan_Prediction_Dataset.csv file in the same directory as the notebook
4. Open the notebook file Loan_Predict.ipynb using Jupyter Notebook or any compatible environment
5. Run all cells sequentially to reproduce the results

## Future Improvements
Perform hyperparameter tuning to improve model performance
Add cross validation for more reliable performance evaluation
Try other models such as Gradient Boosting or XGBoost
Handle class imbalance if present in the target variable
Analyze feature importance to understand which factors most influence loan approval

## Author
This project was developed as part of a machine learning learning exercise focused on classification and financial risk prediction.
