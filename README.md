# Ethical AI: Fairness and Explainability in Income Prediction

## Project Overview

This project explores ethical artificial intelligence by developing a machine learning model for income prediction, with an emphasis on fairness, transparency, and explainability.

A Logistic Regression model is trained using the UCI Adult Income dataset to predict whether an individual's annual income exceeds $50,000. Fairlearn is used to evaluate demographic fairness, while SHAP and LIME are used to interpret model predictions.

## Objectives

- Prepare and preprocess a publicly available dataset.
- Train and evaluate a Logistic Regression classification model.
- Evaluate fairness across demographic groups using Fairlearn.
- Apply SHAP for global and local model explainability.
- Apply LIME to interpret individual predictions.
- Identify potential ethical concerns and recommend improvements.

## Dataset

**Dataset:** UCI Adult Income Dataset

**Source:** https://archive.ics.uci.edu/dataset/2/adult

- Total observations: 32,561
- Original columns: 15
- Selected predictive features: 11
- Target variable: Income
- Sensitive attribute: Sex
- Training observations: 26,048
- Testing observations: 6,513

### Target Classes

- 0: Income less than or equal to $50,000.
- 1: Income greater than $50,000.

## Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Fairlearn
- SHAP
- LIME
- Matplotlib
- Seaborn

## Methodology

### 1. Data Preparation and Preprocessing

- Dataset loading and exploratory data analysis.
- Missing value identification and imputation.
- Binary target encoding.
- Sensitive attribute identification and exclusion from predictive features.
- Stratified 80:20 training and testing split.
- Numerical feature standardization.
- Categorical feature encoding using One-Hot Encoding.
- Training-only fitting of preprocessing transformations to prevent data leakage.

### 2. Model Training and Evaluation

A Logistic Regression model is trained using the preprocessed training dataset.

Model performance is evaluated using:

- Accuracy
- Confusion matrix
- Precision
- Recall
- F1-score

### 3. Fairness Analysis

Fairlearn's MetricFrame is used to evaluate model performance across male and female demographic groups.

The following metrics are calculated:

- Sample count
- Accuracy
- Selection rate
- False positive rate
- True positive rate
- Between-group metric differences

Grouped bar charts are used to visualize potential disparities.

### 4. Model Explainability

**SHAP**

- Global feature importance.
- SHAP summary plot.
- SHAP feature importance bar plot.
- Individual prediction waterfall plot.
- Verification of individual prediction probability.

**LIME**

- Individual prediction explanation.
- Feature contribution visualization.
- Local feature contribution analysis.

Both techniques explain the same individual observation for consistent interpretation.

## Model Results

The Logistic Regression model achieved an overall testing accuracy of **85.66%**.

| Income Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| <=50K | 0.88 | 0.93 | 0.91 |
| >50K | 0.75 | 0.61 | 0.67 |

The model demonstrated stronger classification performance for the lower-income category.

Fairness analysis identified differences in prediction outcomes across demographic groups, demonstrating that excluding a sensitive attribute does not necessarily eliminate potential demographic bias.

SHAP and LIME provided complementary explanations of model behavior and individual predictions.

## Setup Instructions

### Option 1: Google Colab

1. Open the project notebook in Google Colab.
2. Install the required libraries by running the installation cell.
3. Select Runtime > Run all.
4. Review the generated evaluation metrics, fairness analysis, and explainability visualizations.

Google Colab notebook:

https://colab.research.google.com/drive/1WLUUIpjlQ1F1Ff05KP0BQBl3Uc-urt_O?usp=sharing

### Option 2: Local Environment

Ensure Python and Jupyter Notebook are installed.

Install the required dependencies:

```bash
pip install pandas numpy scikit-learn fairlearn shap lime matplotlib seaborn notebook
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the project notebook and execute all cells sequentially.

The dataset is loaded automatically from the UCI Machine Learning Repository. An internet connection is required to retrieve the dataset.

## Ethical Considerations and Limitations

- Historical socioeconomic inequalities may influence model predictions.
- Excluding sensitive attributes does not eliminate indirect demographic bias.
- Other predictive features may act as proxies for sensitive attributes.
- The dataset may not represent current economic conditions.
- SHAP and LIME improve transparency but do not establish causality or guarantee fairness.

The model is intended for educational purposes and should not be deployed in high-impact decision-making systems without further validation and fairness assessment.

## Conclusion

This project demonstrates the importance of combining predictive performance, fairness evaluation, and model explainability when developing responsible machine learning systems.

Fairlearn, SHAP, and LIME provide complementary techniques for identifying potential disparities and improving model transparency.
