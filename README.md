This project is builds an ANN machine leaning model to predict treatment success, using the NUDSH (National Survey on Drug Use and Health) dataset.

The goal of this analysis is to predict whether an individual achieves **successful mental health treatment outcomes**, defined as:

> Having received mental health treatment (`IRMHTERED = 1`) **and** not having serious suicidal thoughts (`SUICTHNK = 2`).

This model helps identify social, behavioral, and health factors that may contribute to treatment success.

## Features used:
| Feature | Description |
|----------|--------------|
| `AGE3` | Age group |
| `IRSEX` | Gender |
| `NEWRACE2` | Race/ethnicity |
| `IREDUHIGHST2` | Education level |
| `IRFAMIN3` | Family income |
| `IRALCFY` | Alcohol use in past year |
| `IRMJRC` | Marijuana use |
| `IRCOCRC` | Cocaine use |
| `ANYHLTI2` | Self-reported health status |
| `IRMHTSUPPGRP` | Participation in mental health support groups |

## Data Processing:
1. Replaced invalid codes (`85, 94, 97, 98, 99`) with `NaN`.  
2. Created the binary target variable `TREAT_SUCCESS`.  
3. Standardized continuous features using `StandardScaler`.  
4. Split dataset (80% train / 20% test).  
5. Applied `class_weight` to handle class imbalance (only ~0.6% success cases).

## Model Achitecture:
Loss function: Binary  
Epochs: 30  
Batch size: 128

## Result
| Metric | Value | Description |
|--------|--------|-------------|
|Accuracy| 0.75 | Overall correct predictions |
|Recall (Class 1) | 0.74 | Model’s ability to identify successful cases |
|Precision (Class 1)| 0.02 | Rate of correct success predictions |
|F1-score (Class 1)| 0.03 | Balance between precision & recall |
