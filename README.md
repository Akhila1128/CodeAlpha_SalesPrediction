# Sales Prediction using Python

## Project Overview

This project predicts product sales using advertising expenditure data. The objective is to understand how advertising investments across different media platforms influence sales performance and to build a machine learning model capable of forecasting future sales.

---

## Objectives

* Analyze advertising and sales data
* Perform data preprocessing and cleaning
* Train a machine learning regression model
* Predict future sales based on advertising spend
* Evaluate model performance
* Generate actionable business insights

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

---

## Dataset Features

The dataset contains:

* TV Advertising Budget
* Radio Advertising Budget
* Newspaper Advertising Budget
* Sales

---

## Machine Learning Model

### Random Forest Regressor

Random Forest Regressor was used because it:

* Handles nonlinear relationships effectively
* Provides strong predictive performance
* Reduces overfitting through ensemble learning

---

## Data Preprocessing

* Checked for missing values
* Removed unnecessary columns
* Selected relevant advertising features
* Split dataset into training and testing sets

---

## Model Performance

| Metric   | Value  |
| -------- | ------ |
| MAE      | 0.62   |
| MSE      | 0.59   |
| R² Score | 0.9813 |

---

## Actual vs Predicted Sales

![Actual vs Predicted](actual_vs_predicted.png)

This graph compares actual sales values with model predictions.

---

## Feature Importance

![Feature Importance](feature_importance.png)

This graph shows the relative impact of TV, Radio, and Newspaper advertising on sales predictions.

---

## Project Structure

CodeAlpha_SalesPrediction/

├── Advertising.csv
├── sales_prediction.py
├── README.md
├── requirements.txt
├── actual_vs_predicted.png
└── feature_importance.png

---

## Installation

```bash id="u8qowd"
pip install pandas numpy matplotlib scikit-learn
```

---

## Run Project

```bash id="jg3gwu"
python sales_prediction.py
```

---

## Key Insights

* TV advertising has the strongest impact on sales.
* Radio advertising contributes significantly to sales growth.
* Newspaper advertising has a comparatively smaller influence.
* Increased advertising investment generally results in higher sales.

---

## Conclusion

The model achieved an R² Score of 98.13%, demonstrating excellent predictive capability. This project highlights how machine learning can help businesses optimize advertising budgets and improve marketing decision-making.

---

## Author

Akhila