# Breast Cancer Classification using Perceptron

## Overview
This project implements the **Perceptron algorithm from scratch** using **NumPy** to classify breast cancer tumors as **Malignant** or **Benign**. The Breast Cancer Wisconsin dataset is loaded from Scikit-learn, and the model is trained and evaluated using a train-test split.

## Features
- Load Breast Cancer dataset
- Implement Perceptron from scratch
- Train and test the model
- Predict tumor classes
- Evaluate accuracy

## Technologies Used
- Python
- NumPy
- Scikit-learn

## Dataset
- **Source:** Scikit-learn Breast Cancer Wisconsin Dataset
- **Samples:** 569
- **Features:** 30
- **Classes:** Malignant, Benign

## Installation

```bash
pip install numpy scikit-learn
```

## Run

```bash
python perceptron.py
```

## Output

```
Classes: ['malignant' 'benign']
Accuracy: 0.93
```

*Accuracy may vary slightly depending on the train-test split.*
