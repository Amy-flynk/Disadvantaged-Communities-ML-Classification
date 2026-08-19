# Disadvantaged Communities Machine Learning Classification

## Project Overview

This project uses machine learning to classify disadvantaged communities based on socioeconomic and environmental data.

Two machine learning classification algorithms are implemented and compared:

- Support Vector Machine (SVM)
- Random Forest (RF)

The project demonstrates a complete machine learning workflow including data loading, preprocessing, train/test splitting, model training, evaluation, and model persistence.

## Dataset

The project uses a disadvantaged communities dataset containing socioeconomic and environmental indicators.

The target variable used for classification is:

`CES 4.0 Percentile Range`

The dataset is divided into training and testing sets using an 80/20 stratified split with a fixed random state for reproducibility.

Dataset file:

`disadvantaged_communities.csv`

## Machine Learning Models

### Support Vector Machine (SVM)

The SVM model uses an RBF kernel. Numerical features are standardized before training, while missing numerical and categorical values are handled through preprocessing pipelines.

### Random Forest

The Random Forest classifier uses an ensemble of decision trees to classify the disadvantaged community categories.

Both models use preprocessing pipelines so that the same transformations can be applied consistently during training and evaluation.

## Data Preprocessing

The project performs several preprocessing steps:

- Loads the dataset using pandas
- Removes columns with more than 20% missing values
- Removes records with missing target values
- Separates numerical and categorical features
- Replaces missing numerical values using the mean
- Replaces missing categorical values using the most frequent value
- Encodes categorical variables
- Standardizes numerical features for the SVM model
- Performs a stratified 80/20 train-test split

## Model Evaluation

The models are evaluated using:

- Accuracy
- Weighted Precision
- Weighted Recall
- Macro Specificity
- Confusion Matrix

The evaluation allows the performance of the SVM and Random Forest classifiers to be compared on the held-out test dataset.

## Technologies Used

- Python
- pandas
- NumPy
- scikit-learn
- Support Vector Machine (SVM)
- Random Forest
- Machine Learning Pipelines
- Git/GitHub

## Project Files

- `DACs_classification.py` — Loads and preprocesses the dataset, trains the SVM and Random Forest models, evaluates performance, and saves the trained models.
- `evaluation.py` — Loads the saved models and evaluates them using the held-out test dataset.
- `disadvantaged_communities.csv` — Dataset used for training and evaluation.
- `SvmClassifier.sav` — Saved Support Vector Machine model.
- `RfClassifier.sav` — Saved Random Forest model.
- `requirements.txt` — Python package requirements.
- `Makefile` — Commands for running project tasks.
- `CSE_5120 Assignment_1 DACs Classification.docx` — Project documentation.

## Installation

Clone the repository and install the required Python packages:

```bash
pip install -r requirements.txt
```

The main dependencies are:

- NumPy
- pandas
- scikit-learn

## Running the Project

Train and evaluate both machine learning models:

```bash
python DACs_classification.py
```

The program will train the SVM and Random Forest classifiers and save the trained models.

To evaluate the saved models:

```bash
python evaluation.py
```

You can also evaluate an individual model.

SVM:

```bash
python evaluation.py --model svm
```

Random Forest:

```bash
python evaluation.py --model rf
```

## Skills Demonstrated

This project demonstrates experience with:

- Machine learning classification
- Data preprocessing and cleaning
- Feature preparation
- Train/test splitting
- Support Vector Machines
- Random Forest classification
- Model evaluation
- Confusion matrices
- Model serialization
- Python programming
- pandas and NumPy
- scikit-learn
- Reproducible machine learning workflows

## Purpose

The purpose of this project is to demonstrate how supervised machine learning techniques can be applied to socioeconomic and environmental data to classify disadvantaged communities and compare the performance of different classification algorithms.