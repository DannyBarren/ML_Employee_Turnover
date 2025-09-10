# ML_Employee_Turnover
This model predicts future employee turnover and is a powerful tool for HR departments as they develop staffing and personnel strategies.
## Overview:
This project predicts employee turnover using machine learning, leveraging a dataset of HR metrics to identify at-risk employees and suggest retention strategies. Built with Python, it employs exploratory data analysis (EDA), K-means clustering, and supervised learning models (Logistic Regression, Random Forest, Gradient Boosting) to deliver actionable insights. The project handles class imbalance with SMOTE, evaluates models with ROC/AUC and confusion matrices, and categorizes employees into risk zones for targeted interventions. This is a powerful tool for HR departments to reduce turnover costs and retain talent.
## The Value this Provides to Businesses and HR Departments:
- Proactive Retention Efforts: 98% recall identifies most at-risk employees, reducing turnover costs
- Data-Driven Insights: Highlights drivers like low satisfaction or extreme project counts
- Risk Segmentation: Prioritizes resources for high-risk employees
- Cost Efficiency: Minimizes missed leavers, preventing costly replacements
- Scalability: Adaptable for real-time HR systems
Example: this model can inform HR to reduce the workloads of employees falling into Cluster 3 (overworked performers) or offer promotions to Cluster 2 (high performers) in order to support company retention efforts.
## How This Demonstrates the ML Process:
This project showcases the ML workflow pipeline:
- Data Preprocessing: Handles encoding, imbalance (SMOTE), and stratified splits
- EDA: Uncovers insights via visualizations
- Unsupervised Learning: K-means reveals employee segments
- Supervised Learning: Compares models, achieving AUC of 1.00
- Evaluation: Uses cross-validation, ROC/AUC, and recall-focused metrics
- Practicality: Translates predictions into HR strategies
- Reproducibility: This model can be customized to any company's employee dataset for use in their HR departments
### Features:
- Data Quality Checks: Ensures dataset integrity by checking for missing values.
- Exploratory Data Analysis (EDA): Visualizes correlations, feature distributions, and turnover patterns using heatmaps, histograms, and bar plots.
- Clustering: Applies K-means to segment employees who left based on satisfaction and evaluation scores, revealing distinct turnover profiles.
- Class Imbalance Handling: Uses SMOTE to balance the dataset, improving model performance on minority classes.
- Model Training: Implements three models (Logistic Regression, Random Forest, Gradient Boosting) with 5-fold cross-validation and F1-weighted scoring.
- Evaluation: Compares models using ROC curves, AUC scores, and confusion matrices, prioritizing recall to minimize missed at-risk employees.
- Retention Strategies: Predicts turnover probabilities and assigns risk zones (Green, Yellow, Orange, Red) with tailored HR interventions.
### Dataset Details: (HR_comma_sep.csv)
The HR_comma_sep.csv dataset includes 14,999 employee records with features:
- *satisfaction_level*: Score from 0 to 1.
- *last_evaluation*: Performance score from 0 to 1.
- *number_project*: Number of assigned projects.
- *average_monthly_hours*: Average monthly hours worked.
- *time_spend_company*: Years at the company.
- *Work_accident, promotion_last_5years*: Binary indicators (0 or 1).
- *sales*: Department (categorical, e.g., sales, IT).
- *salary*: Level (low, medium, high).
- *left*: Target variable (1 = left, 0 = stayed).
### Exploratory Data Analysis:
- Correlation Heatmap: Shows *satisfaction_level* has a negative correlation (-0.39) with *left*, indicating low satisfaction drives turnover.
- Distribution Plots: *satisfaction_level* and *last_evaluation* are roughly uniform; *average_monthly_hours* is bimodal, suggesting workload extremes.
- Project Count Bar Plot: Employees with 2 or 6-7 projects are more likely to leave, pointing to under-engagement or overwork as turnover factors (console output).
### Clustering:
K-means clustering (3 clusters) on employees who left, based on *satisfaction_level* and *last_evaluation*:
- Cluster 1: Low satisfaction, moderate evaluation—disengaged employees, likely unmotivated.
- Cluster 2: High satisfaction, high evaluation—high performers, possibly left due to lack of career growth.
- Cluster 3: Low satisfaction, high evaluation—overworked high performers with low morale (console output).
### Preprocessing:
- Encodes categorical variables (*sales*, *salary*) using one-hot encoding.
- Applies SMOTE to balance the dataset (original: ~24% turnover; balanced: 50-50).
- Splits data 80-20 (stratified) into training (12,000 samples) and test (3,000 samples) sets.
### Model Training and Evaluation:
Three models are trained with 5-fold cross-validation (F1-weighted scoring):
- Logistic Regression: Baseline model with fast training but limited flexibility.
- Random Forest: Captures non-linear patterns, robust to overfitting.
- Gradient Boosting: Boosts weak learners for complex relationships.
#### Classification Results:
- Test set: 3,000 samples; 2,286 stayers, 714 leavers
  
<img width="1292" height="265" alt="image" src="https://github.com/user-attachments/assets/01e0bfeb-2fd0-4db2-9347-d1bdb93549c4" />

Best Model: Random Forest; near perfect class separation.

#### Prediction and Risk Zones:
Random Forest model predicts turnover probabilities and assigns risk zones. These probabilities are exported to turnover_predictions.csv for visualization.
- Green (<20%): Low risk, maintain engagement
- Yellow (20-60%): Moderate risk
- Orange (60-90%): High risk, engage in one-on-one meetings
- Red (>90%): Critical risk, engage in urgent interventions
### My contact information:
- *Danny Barren*
- barren.danny@gmail.com
- https://www.linkedin.com/in/danny-barren/
- https://www.redballoon.work/public-profile/86c26e24e9332e6d74f0f3bb34abd38b?profile=5b46543239f9bcc1ce3e9cb2dbed2c0c
### License
MIT License -- See LICENSE
