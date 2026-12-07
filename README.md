
# Machine Learning Model Deployment using FastAPI

## About the Project

This project trains a Machine Learning model using
the Banknote Authentication dataset and deploys it
as a REST API using FastAPI.

The project uses an SVM classifier with an RBF kernel
to predict whether a banknote belongs to class 0 or class 1.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Pydantic
- Joblib
- Matplotlib

## Machine Learning Workflow

1. Load the dataset
2. Separate features and target
3. Split training and testing data
4. Apply StandardScaler
5. Train SVM using Pipeline
6. Evaluate the model
7. Save the model using Joblib
8. Load the model in FastAPI
9. Predict using POST /predict

## Input Features

- variance
- skewness
- curtosis
- entropy

## Model Details

Algorithm: Support Vector Machine

Kernel: RBF

Preprocessing: StandardScaler

Model Version: 1.0.0

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Home |
| GET | /health | Health check |
| POST | /predict | Predict banknote class |

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Project

First train the model:

```bash
python train_model.py
```

Then start the FastAPI server:

```bash
uvicorn main:app --reload
```

## Swagger UI

Open the following link:

http://127.0.0.1:8000/docs

Use POST /predict to test the model.

## Optional K-Means Clustering

Run:

```bash
python kmeans_elbow.py
```

This generates the Elbow Method graph.

## Conclusion

This project demonstrates how to train a Machine
Learning model, create a preprocessing Pipeline,
save the trained model and deploy it using FastAPI.

It also demonstrates input validation, prediction
probabilities and basic model versioning.
