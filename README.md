# 🌊 Tsunami Prediction Using Machine Learning
## Project Overview
This project focuses on predicting tsunami occurrence using earthquake-related data and Machine Learning classification algorithms.
It combines data analysis, model training, experiment tracking, model management, and prediction interfaces.
The project includes three independent components:
- **Machine Learning & MLflow:** Model training, experiment tracking, evaluation, and model registration.
- **FastAPI:** REST API for serving predictions.
- **Streamlit:** Interactive web application for making predictions.
## Project Structure
```text
Tsunami/
│
├── Tsunami.ipynb
├── tsunami_mlflow.py
├── tsunami_fastapi.py
├── tsunami_streamlit.py
├── tsunami.csv
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- MLflow
- FastAPI
- Streamlit

## Machine Learning Workflow
1. Data loading and exploration.
2. Data preprocessing and cleaning.
3. Feature engineering.
4. Training classification models.
5. Model evaluation using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
6. Comparing model performance.
7. Saving the best-performing model.
## MLflow Experiment Tracking
MLflow is used independently to:
- Track machine learning experiments.
- Log model parameters and evaluation metrics.
- Store model artifacts.
- Register trained models using the Model Registry.
- Manage model versions.
### Run MLflow Training
```bash
python tsunami_mlflow.py
```
### Open MLflow UI
```bash
python -m mlflow ui
```
Open your browser:
```text
http://127.0.0.1:5000
```
## FastAPI – Prediction API
FastAPI provides an independent REST API for making tsunami predictions using a saved trained model.
### Run FastAPI
```bash
python -m uvicorn tsunami_fastapi:app --reload
```
Open Swagger documentation:
```text
http://127.0.0.1:8000/docs
```
## Streamlit – Interactive Application
Streamlit provides a user-friendly interface for entering earthquake information and viewing model predictions.
### Run Streamlit
```bash
streamlit run tsunami_streamlit.py
```
## Model Evaluation
The project evaluates classification performance using Accuracy, Precision, Recall, and F1-score.
These metrics help assess the model's ability to identify positive tsunami cases and distinguish them from negative cases.
## Important Note
This project is developed for educational and portfolio purposes only. It is not an official tsunami early-warning system and must not be used for real-world emergency decisions.

Machine Learning Enthusiast

GitHub: [NadiaMohamed94](https://github.com/NadiaMohamed94
