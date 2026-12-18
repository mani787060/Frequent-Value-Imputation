# Frequent Value Imputation Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-purple)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Imputation-orange)
![Domain](https://img.shields.io/badge/Domain-Machine%20Learning-green)

## Project Overview

Missing values are a common challenge in real-world datasets. They can affect data analysis, reduce the quality of machine learning models, and create problems during preprocessing.

For numerical features, mean and median imputation are commonly used. However, these methods are not suitable for categorical variables because categorical values do not have meaningful numerical averages or medians.

**Frequent Value Imputation**, also known as **Mode Imputation**, addresses this problem by replacing missing values with the most frequently occurring category in a feature.

This project demonstrates how to handle missing categorical values using two approaches:

- Manual imputation with Pandas.
- Automated imputation with Scikit-learn's `SimpleImputer`.

Using the Housing Dataset (`housing_dataset.csv`), the project explores category frequency analysis, missing-value handling, and distribution comparisons before and after imputation.

The main objective is to understand how mode-based imputation works, when it is useful, and what limitations should be considered before applying it to a machine learning workflow.

## Project Objectives

The primary objectives are:

1. Identify missing values in categorical features.
2. Analyze category frequencies and identify the mode.
3. Understand the concept of frequent value imputation.
4. Implement mode imputation using Pandas.
5. Apply automated imputation using Scikit-learn.
6. Compare categorical distributions before and after imputation.
7. Understand frequency inflation and potential bias.
8. Learn how categorical imputation fits into machine learning preprocessing pipelines.

## Dataset

This project uses the Housing Dataset:

`housing_dataset.csv`

The dataset provides categorical features suitable for demonstrating how missing category values can be replaced using their most frequent observations.

The analysis focuses on:

- Identifying missing categorical observations.
- Calculating the frequency of individual categories.
- Finding the most frequently occurring category.
- Comparing category distributions before and after imputation.

*Note: Refer to the dataset itself for the exact feature names and available categories.*

---

## 1. Understanding Frequent Value Imputation

Frequent Value Imputation replaces missing observations with the most commonly occurring value (mode) of a feature.

The mode is mathematically represented as:

\[
\operatorname{Mode}(X)=\arg\max_x f(x)
\]

Where:

- \(X\) represents a categorical feature.
- \(f(x)\) represents the frequency of category \(x\).
- The mode is the category with the highest frequency.

### Example

Consider the following categorical feature:

| Property Type |
|---|
| Apartment |
| Apartment |
| House |
| Missing |
| Apartment |
| House |
| Missing |

The category frequencies are:

| Category | Frequency |
|---|---:|
| Apartment | 3 |
| House | 2 |

The most frequent category is **Apartment**.

After mode imputation:

| Property Type |
|---|
| Apartment |
| Apartment |
| House |
| Apartment |
| Apartment |
| House |
| Apartment |

Both missing observations are replaced with the most frequently occurring category.

This preserves the number of records, but it also increases the frequency of the dominant category.

---

## 2. Why Use Frequent Value Imputation?

Mode imputation is particularly useful when:

- A categorical feature contains missing values.
- The proportion of missing observations is relatively small.
- The most frequent category is a reasonable baseline replacement.
- A simple and computationally efficient preprocessing method is required.
- A machine learning algorithm requires complete categorical inputs.

It is easy to implement and integrates naturally with Scikit-learn preprocessing workflows.

However, the most frequent category is not necessarily the correct value for every missing observation.

---

## 3. Statistical Considerations

### A. Category Frequency Inflation

Replacing missing values with the mode increases the frequency of the dominant category.

This can change the original distribution and make the most common category appear more prevalent than it actually is.

### B. Information Loss

Mode imputation does not recover the original missing categories.

It simply assigns the same replacement category to every missing observation, potentially hiding useful information about the original data.

### C. Potential Bias

If missingness is related to other variables or to the missing category itself, mode imputation may introduce systematic bias.

The missingness mechanism should therefore be considered before selecting an imputation strategy.

### D. Reduced Category Diversity

When many observations are missing, replacing all of them with one category can reduce the apparent diversity of a feature.

This may affect how a machine learning model learns relationships between categorical variables and the target.

---

## 4. Understanding Missing Data Mechanisms

Missing values can occur for different reasons.

### MCAR — Missing Completely At Random

Missingness is unrelated to observed or unobserved data.

### MAR — Missing At Random

Missingness depends on other observed variables, but not on the missing value itself after accounting for those variables.

### MNAR — Missing Not At Random

Missingness depends on the missing value itself or other unobserved information.

Mode imputation can serve as a simple baseline under different missingness mechanisms, but it does not correct the underlying missingness mechanism or guarantee unbiased estimates.

---

## 5. Implementation Workflow

The project explores two approaches to frequent value imputation.

### Step 1: Dataset Loading

Load the Housing Dataset using Pandas.

```python
import pandas as pd
import numpy as np

df = pd.read_csv("housing_dataset.csv")

print(df.head())
print(df.info())
```

### Step 2: Missing Value Detection

Identify missing observations in the dataset.

```python
print(df.isnull().sum())
```

Calculate the percentage of missing values in each feature.

```python
missing_percentage = df.isnull().mean() * 100

print(missing_percentage)
```

This helps identify which categorical features require preprocessing.

### Step 3: Category Frequency Analysis

Examine the frequency distribution of a categorical feature.

```python
print(df["column"].value_counts())
```

Calculate its most frequent category.

```python
mode_value = df["column"].mode()[0]

print("Most frequent value:", mode_value)
```

Replace `"column"` with the actual categorical feature name from the dataset.

### Step 4: Manual Imputation Using Pandas

Pandas provides the `mode()` and `fillna()` methods for manual mode imputation.

```python
mode_value = df["column"].mode()[0]

df["column"] = df["column"].fillna(mode_value)
```

This approach provides direct control over the replacement value and the feature being processed.

### Step 5: Automated Imputation Using Scikit-Learn

Scikit-Learn provides the `SimpleImputer` class to automate missing-value replacement.

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="most_frequent")
```

Apply it to the selected categorical features:

```python
categorical_columns = ["column"]

df[categorical_columns] = imputer.fit_transform(
    df[categorical_columns]
)
```

For a proper machine learning workflow, fit the imputer on the training data and use the learned statistics to transform validation and test data.

### Step 6: Distribution Comparison

Compare category frequencies before and after imputation.

```python
print("Before Imputation:")
print(df["column"].value_counts(dropna=False))

print("\nAfter Imputation:")
print(df["column"].value_counts(dropna=False))
```

This comparison helps identify how the frequency distribution changes after replacing missing observations.

*For a meaningful before-and-after comparison, preserve a copy of the original feature before performing imputation.*

---

## 6. Preprocessing Architecture

The following diagram illustrates the general workflow:

```text
             Raw Housing Dataset
                     |
                     v
             Missing Value Detection
                     |
                     v
             Categorical Feature Analysis
                     |
                     v
              Frequency Calculation
                     |
                     v
             Identify Most Frequent Value
                     |
          +----------+----------+
          |                     |
          v                     v
     Pandas Method        Scikit-Learn Method
       fillna()             SimpleImputer
          |                     |
          v                     v
     Manual Imputation    Automated Imputation
          |                     |
          +----------+----------+
                     |
                     v
             Completed Feature Matrix
                     |
                     v
             Distribution Comparison
                     |
                     v
              Statistical Evaluation
```

---

## 7. Comparison of Imputation Techniques

Different imputation techniques are suitable for different feature types and data characteristics.

| Imputation Method | Suitable Data | Main Advantage | Main Limitation |
|---|---|---|---|
| Mean Imputation | Numerical | Simple and fast | Sensitive to outliers |
| Median Imputation | Numerical | Robust to outliers | Can distort distributions |
| Frequent Value Imputation | Numerical or categorical | Simple and efficient | Can inflate dominant values |
| KNN Imputation | Numerical | Uses similarities between observations | Computationally more expensive |
| Iterative Imputation | Numerical | Models relationships between features | More complex and assumption-dependent |

**Important:** Although `SimpleImputer(strategy="most_frequent")` can also operate on numerical features, mode imputation is especially useful for categorical variables.

---

## 8. Pandas vs Scikit-Learn Implementation

| Comparison | Pandas `fillna()` | Scikit-Learn `SimpleImputer` |
|---|---|---|
| Implementation | Manual | Automated |
| Replacement | Explicitly calculated mode | Learns most frequent value |
| Feature selection | Direct column selection | Supports selected feature matrices |
| Reusability | Requires manual management | Reusable fitted transformer |
| Train-test consistency | Must be managed manually | Supports `fit()` and `transform()` |
| Pipeline integration | Requires additional handling | Integrates with ML pipelines |

Both approaches are useful, but Scikit-Learn is generally more convenient for repeatable machine learning preprocessing workflows.

---

## 9. Limitations of Frequent Value Imputation

Despite its simplicity, mode imputation has several limitations:

- **Frequency Inflation:** The dominant category becomes more frequent after imputation.
- **Potential Bias:** The replacement may not represent the actual missing categories.
- **Information Loss:** Original category information cannot be recovered.
- **Reduced Diversity:** Missing observations are assigned to a single category.
- **Missingness Information:** The fact that a value was missing may itself carry useful information.

### An Alternative: Missingness Indicator

Sometimes, it is useful to create an additional binary feature that records whether the original value was missing.

For example:

```python
df["column_was_missing"] = df["column"].isnull().astype(int)
```

This preserves information about the original missingness pattern while allowing the categorical feature to be imputed.

---

## 10. Best Practices

When applying frequent value imputation:

1. Understand the feature and its category distribution before selecting the mode.
2. Check the percentage of missing observations.
3. Avoid assuming that the dominant category represents all missing values.
4. Fit the imputer using training data only.
5. Apply the same learned imputation values to validation and test data.
6. Compare distributions before and after imputation.
7. Consider adding missingness indicators when missingness may carry information.
8. Evaluate the impact of preprocessing on downstream model performance.

---

## 11. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-Learn | Automated missing-value imputation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Interactive development environment |

### Libraries Used

```python
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer

import matplotlib.pyplot as plt
import seaborn as sns
```

---

## 12. Getting Started

### Step 1: Clone the Repository

```bash
git clone https://github.com/mani787060/Frequent-Value-Imputation.git

cd Frequent-Value-Imputation
```

### Step 2: Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### Step 3: Run the Project

If the repository contains a Python script:

```bash
python Frequent-Value-Imputation.py
```

If you are using a Jupyter Notebook version:

```bash
jupyter notebook
```

Open the project source file and follow the implementation workflow.

---

## 13. Key Learning Outcomes

After completing this project, you will understand:

- What frequent value or mode imputation means.
- Why mode imputation is useful for categorical features.
- How to identify missing values using Pandas.
- How to calculate category frequencies and modes.
- How to perform manual imputation using `fillna()`.
- How to implement automated imputation using `SimpleImputer`.
- How imputation affects categorical distributions.
- Why frequency inflation and information loss matter.
- How to avoid data leakage during preprocessing.

---

## Conclusion

Frequent Value Imputation is a simple and efficient technique for handling missing categorical observations in machine learning datasets.

By replacing missing values with the most frequently occurring category, it helps preserve dataset size and prepares categorical features for subsequent preprocessing and modeling.

However, mode imputation does not reconstruct the original missing values. It can increase the dominance of one category, reduce apparent diversity, and introduce bias depending on the missingness mechanism.

The key takeaway is that **choosing an imputation strategy requires understanding the data, its missingness pattern, and the potential impact of preprocessing on the final machine learning model.**

---

## Future Improvements

Possible extensions of this project include:

- Comparing mode imputation with a separate missing-value category.
- Exploring missingness indicators.
- Comparing different categorical imputation strategies.
- Implementing KNN and iterative imputation where appropriate.
- Building complete preprocessing pipelines using `ColumnTransformer`.
- Evaluating downstream model performance with different imputation strategies.
- Studying the effect of imputation under MCAR, MAR, and MNAR scenarios.

---

**Author:** [Mani Ratan](https://github.com/mani787060)

**GitHub Repository:** [Frequent-Value-Imputation](https://github.com/mani787060/Frequent-Value-Imputation)
