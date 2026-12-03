# CMP6202 – Thyroid Disease Prediction

## Project Overview
This project investigates the effectiveness of supervised machine learning algorithms in predicting hypothyroidism using clinical and biochemical patient data.

## Dataset
The Thyroid Disease dataset is sourced from the UCI Machine Learning Repository and contains 3,772 original records.

Source: https://archive.ics.uci.edu/dataset/102/thyroid+disease

## Machine Learning Models
- Dummy Classifier (baseline)
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)

## Methodology
- Exploratory data analysis
- Data cleaning and preprocessing
- Class imbalance handling
- Hyperparameter optimisation
- Five-fold cross-validation
- Model performance evaluation

## Installation and Execution

Install the required libraries:

`pip install -r requirements.txt`

Run the analysis:

`python analysis.py`

## Results
Random Forest achieved the strongest predictive performance, with an accuracy of 99.58% and an F1-score of 97.22%.

## Repository Structure
- `data/` – Original dataset
- `results/` – Visualisations and evaluation results
- `analysis.py` – Python implementation
- `requirements.txt` – Required libraries

## Acknowledgement
ChatGPT assisted with implementation and documentation; experimental results were reproduced using Google Colab.

## Disclaimer
This project is intended for academic research and educational purposes, not clinical diagnosis.
