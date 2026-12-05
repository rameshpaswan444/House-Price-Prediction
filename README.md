The goal of this project is to estimate house prices using important property features. It explores and compares two machine learning algorithms:

Linear Regression

Random Forest Regressor

The models are trained using housing data from three Nepalese locations: Butwal, Pokhara, and Kathmandu.

✨ Features

House price prediction based on property details

Data preprocessing and feature encoding

Location handling using One-Hot Encoding

Linear Regression model training

Random Forest model training and hyperparameter tuning

Model evaluation using MAE, RMSE, and R²

Saved trained model for future predictions

🛠️ Technologies Used

Python

Pandas

NumPy

Scikit-learn

Joblib

📂 Dataset Information

Dataset file: data/house_data.csv

The dataset contains 20 records with the following columns:

Column

Description

Area

House area

Bedrooms

Number of bedrooms

Bathrooms

Number of bathrooms

Age

Age of the house

Location

Property location

Price

House price (target variable)

Locations included:

Butwal

Pokhara

Kathmandu

⚙️ Machine Learning Workflow

Load the housing dataset.

Explore and inspect the data.

Separate input features and target variable.

Encode the categorical Location feature using OneHotEncoder.

Use ColumnTransformer to preprocess the features.

Split the dataset into training and testing sets using an 80/20 split with random_state=42.

Train Linear Regression and Random Forest models.

Tune Random Forest hyperparameters.

Evaluate model performance.

Save the selected trained model.

📊 Model Performance

Linear Regression

Evaluation Metric

Result

MAE

285,748.27

RMSE

323,814.35

R² Score

0.9972

Model Comparison

The Linear Regression model achieved a cross-validation MAE of approximately 320,199, compared with approximately 490,602 for the tuned Random Forest model.

Based on the evaluation results, Linear Regression was selected as the final model.

Note: The dataset contains only 20 records. These results are based on a very small dataset and should not be interpreted as evidence of reliable real-world pricing performance. More representative housing data is needed for stronger validation.

🔍 Sample Prediction

Example input:

Feature

Value

Area

1,700

Bedrooms

4

Bathrooms

2

Age

5

Location

Pokhara

Predicted house price: Rs. 10,130

💾 Saved Model

The trained model is saved at:

models/house_price_model.joblib

The saved model can be loaded using Joblib for future predictions.
