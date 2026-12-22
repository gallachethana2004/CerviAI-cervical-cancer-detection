# CerviAI – Cervical Cancer Detection System

## Project Overview
CerviAI is a Flask-based web application that uses Machine Learning techniques to predict cervical cancer risk based on patient clinical data. The system provides an interactive interface for data analysis, model comparison, and prediction.

## Key Features
- User Registration and Login
- Secure User Authentication
- Patient Dataset Management
- Machine Learning Model Comparison
- Cervical Cancer Prediction
- Data Visualization
- Interactive Web Interface

## Machine Learning Algorithms
The project includes the following algorithms:
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Artificial Neural Network (ANN)
- AdaBoost
- XGBoost
- Stacking Classifier

## Technologies Used
- Python
- Flask
- Machine Learning
- Scikit-learn
- XGBoost
- Pandas
- NumPy
- SQLite
- HTML
- CSS
- JavaScript
- Bootstrap

## Project Structure

```text
CerviAI/
│
├── app.py
├── requirements.txt
├── cervical-cancer_csv.csv
├── db.sql
├── code.ipynb
├── static/
├── templates/
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/gallachethana2004/CerviAI-cervical-cancer-detection.git
```

### 2. Navigate to the Project Folder

```bash
cd CerviAI-cervical-cancer-detection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

### 5. Open in Browser

```text
http://127.0.0.1:5000
```

## Application Workflow
1. Register a new account.
2. Login to the application.
3. Explore the cervical cancer dataset.
4. Compare different Machine Learning algorithms.
5. Perform predictions using patient clinical data.
6. View the results and data visualizations.

## Dataset Information
The project uses a cervical cancer dataset containing patient clinical information and multiple features for prediction.

- Target Variable: Biopsy
- Data Preprocessing
- Feature Selection
- Handling Imbalanced Data using SMOTE

## Database
SQLite is used for storing user-related information. The application manages database operations through its backend.

**Note:** Database files containing personal user information or credentials should not be uploaded to a public repository.

## Disclaimer
This project is developed for educational and academic purposes. It is not intended to replace professional medical diagnosis or clinical advice.

## Project Information
**Project Name:** CerviAI – Cervical Cancer Detection System  
**Domain:** Artificial Intelligence and Machine Learning  
**Framework:** Flask  
**Language:** Python
