# Cervical Cancer Detection System - Web Application

A Flask-based web framework for cervical cancer detection using machine learning algorithms.

## System Requirements

- Python 3.8+
- Conda (Anaconda/Miniconda)
- SQLite3 (included with Python)

## Installation & Setup

### 1. Clone/Navigate to Project
```bash
cd "CODE/FRONTEND"
```

### 2. Activate Conda Environment
```bash
conda activate ml_env
```

If `ml_env` doesn't exist, create it with:
```bash
conda create -n ml_env python=3.10
conda activate ml_env
pip install -r requirements.txt
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python app.py
```

The app will start on **http://127.0.0.1:5000**

## Features

✅ **User Authentication** - Registration & login with password hashing  
✅ **SQLite Database** - No MySQL server required  
✅ **Data Visualization** - View dataset statistics  
✅ **ML Algorithms** - Compare 8+ classification models:
   - AdaBoost Classifier
   - Logistic Regression
   - XGBoost Classifier
   - Stacking Classifier
   - Decision Tree Classifier
   - Random Forest Classifier
   - K-Neighbors Classifier
   - Support Vector Machine
   - Artificial Neural Network

✅ **Cancer Prediction** - Predict biopsy results with pre-trained models  
✅ **Random Data Fill** - Auto-fill prediction form with sample patient data  

## Project Structure

```
CODE/
├── FRONTEND/
│   ├── app.py                 # Flask application
│   ├── requirements.txt        # Python dependencies
│   ├── cancer.db              # SQLite database (auto-created)
│   ├── static/                # CSS, JS, images
│   │   ├── css/
│   │   ├── js/
│   │   ├── img/
│   │   └── vendor/            # Bootstrap, jQuery, etc.
│   ├── templates/             # HTML templates
│   │   ├── index.html
│   │   ├── login.html
│   │   ├── register.html
│   │   ├── prediction.html
│   │   ├── view_data.html
│   │   ├── algorithm.html
│   │   └── home.html
│   └── cervical-cancer_csv.csv
└── BACKEND/
    └── cervical-cancer_csv.csv
```

## Usage Guide

### 1. **Register (First Time)**
- Click "Register" on the homepage
- Enter name, email, password
- Password is securely hashed before storage

### 2. **Login**
- Enter your email and password
- Redirects to home page after successful authentication

### 3. **View Dataset**
- Click "View Data" to see first 100 rows of patient data
- Data has been preprocessed (null values filled, features selected)

### 4. **Test ML Algorithms**
- Click "Algorithm" 
- Select an algorithm from dropdown
- System trains model and displays accuracy

### 5. **Make Predictions**
- Click "Prediction"
- **Option A**: Manually enter patient data (15 fields)
- **Option B**: Click "Fill Random Data" button to auto-populate with sample patient data
- Click "Submit Prediction"
- View result: "Person has Cancer" or "Person doesn't have Cancer"

### 6. **Graph**
- Click "Graph" to visualize model performance metrics

## Database

The SQLite database (`cancer.db`) is automatically created on first run:

```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    email TEXT UNIQUE,
    password TEXT
);
```

Query saved users:
```bash
sqlite3 cancer.db "SELECT id,name,email FROM users;"
```

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'xgboost'`
**Solution**: Install ML packages in conda environment
```bash
conda activate ml_env
pip install xgboost tensorflow scikit-learn imbalanced-learn
```

### Issue: `NameError: name 'x_train' is not defined`
**Solution**: Data loads automatically at startup. Make sure the CSV file exists at:
```
CODE/FRONTEND/cervical-cancer_csv.csv
```

### Issue: Can't connect to database
**Solution**: Delete `cancer.db` and restart the app. Database will be recreated.

### Issue: Port 5000 already in use
**Solution**: Change debug mode in `app.py`:
```python
app.run(debug=True, port=5001)  # Use different port
```

## Configuration

### Change Debug Mode
Edit `app.py`:
```python
# Production
app.run(debug=False)

# Development
app.run(debug=True)
```

### Change Database Location
Edit `app.py`:
```python
DB_PATH = os.path.join(os.path.dirname(__file__), 'custom_path/cancer.db')
```

## Dataset Information

The dataset contains 858 patient records with 36 features including:
- Age, sexual habits, contraceptive use
- STD history (various types)
- Diagnostic results (Hinselmann, Schiller, Cytology, Biopsy)

**Target Variable**: Biopsy (0 = No cancer, 1 = Cancer detected)

## Technologies Used

- **Backend**: Flask 2.3.3
- **Database**: SQLite3
- **ML Libraries**: 
  - scikit-learn (classifiers)
  - XGBoost (gradient boosting)
  - TensorFlow/Keras (neural networks)
  - Imbalanced-learn (SMOTE)
- **Frontend**: Bootstrap 5, HTML5, CSS3, JavaScript
- **Authentication**: werkzeug (password hashing)

## License

Academic Project - Final Year

## Support

For issues or questions, check the logs:
```bash
# Flask debug logs appear in terminal while app.py is running
python app.py
```


user creds : anirudh.mamilla1@gmail.com
pass : Hibro123
---

**Last Updated**: March 2026  
**Version**: 1.0



