# Telco Customer Churn

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

An analysis and predictive model for Telco customer churn.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         telco_customer_churn and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── telco_customer_churn   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes telco_customer_churn a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```


## Project Status

Data Acquisition: A clean, publicly available dataset on Telco Customer Churn from Kaggle has been downloaded and is stored in data/raw/.

Exploratory Data Analysis (EDA): Initial data exploration was performed in the 01-data-understanding.ipynb notebook. Key findings include:

The dataset is imbalanced, with a significant majority of customers not churning.

The TotalCharges column contained empty strings for new customers (tenure = 0), which were successfully cleaned and converted to numerical values.

The Contract and InternetService columns appear to be strong predictors of churn.

Data Preprocessing: The data has been successfully prepared for machine learning. All categorical columns have been one-hot encoded, features and the target variable have been separated, and the data has been scaled and split into training and testing sets.

Modeling and Evaluation: A Logistic Regression model was trained and evaluated. Initially, it struggled with the imbalanced data. However, by using the SMOTE oversampling technique, the model's ability to identify actual churners (Recall) was significantly improved, from 57% to 80%. This demonstrates that the model is now better at solving the core business problem, despite a drop in overall Accuracy.

## How to Run the Project

This project is fully reproducible using the provided Python scripts. From your Conda terminal, with the telco-customer-churn environment activated, run the following commands:

Prepare the data:

python data/make_dataset.py

This script will generate cleaned and split data files in the data/processed directory.

Train the final model:

python models/train_model.py

This script will load the processed data, train the final model, evaluate its performance, and save the trained model file to the models directory.

