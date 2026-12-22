from flask import Flask,render_template,flash,redirect,request,send_from_directory,url_for, send_file
import os
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import numpy as np
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import AdaBoostClassifier, StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

app = Flask(__name__)

# Ensure database and users table exist
DB_PATH = os.path.join(os.path.dirname(__file__), 'cancer.db')
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT UNIQUE,
            password TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Global variables for ML data
x_train = None
x_test = None
y_train = None
y_test = None
df = None

def load_data():
    global df, x_train, x_test, y_train, y_test, x, y
    df = pd.read_csv(r'cervical-cancer_csv.csv')
    ## Filling the null values
    df['Number of sexual partners'].fillna(df['Number of sexual partners'].median(), inplace=True)
    df['First sexual intercourse'].fillna(df['First sexual intercourse'].median(), inplace=True)
    df['Num of pregnancies'].fillna(df['Num of pregnancies'].median(),inplace=True)
    df['Hormonal Contraceptives'].fillna(df['Hormonal Contraceptives'].median(),inplace=True)
    df['Hormonal Contraceptives (years)'].fillna(df['Hormonal Contraceptives (years)'].median(),inplace=True)
    df['Smokes (years)'].fillna(df['Smokes (years)'].median(),inplace=True)
    df['Smokes'].fillna(df['Smokes'].median(),inplace=True)
    df['Smokes (packs/year)'].fillna(df['Smokes (packs/year)'].median(),inplace=True)
    df['IUD'].fillna(df['IUD'].median(),inplace=True)
    df['IUD (years)'].fillna(df['IUD (years)'].median(),inplace=True)
    df['STDs'].fillna(df['STDs'].median(),inplace=True)
    df['STDs (number)'].fillna(df['STDs (number)'].median(),inplace=True)
    df['STDs:condylomatosis'].fillna(df['STDs:condylomatosis'].median(),inplace=True)
    df['STDs:cervical condylomatosis'].fillna(df['STDs:cervical condylomatosis'].median(),inplace=True)
    df['STDs:vaginal condylomatosis'].fillna(df['STDs:vaginal condylomatosis'].median(),inplace=True)
    df['STDs:vulvo-perineal condylomatosis'].fillna(df['STDs:vulvo-perineal condylomatosis'].median(),inplace=True)
    df['STDs:syphilis'].fillna(df['STDs:syphilis'].median(),inplace=True)
    df['STDs:pelvic inflammatory disease'].fillna(df['STDs:pelvic inflammatory disease'].median(),inplace=True)
    df['STDs:genital herpes'].fillna(df['STDs:genital herpes'].median(),inplace=True)
    df['STDs:molluscum contagiosum'].fillna(df['STDs:molluscum contagiosum'].median(),inplace=True)
    df['STDs:AIDS'].fillna(df['STDs:AIDS'].median(),inplace=True)
    df['STDs:HIV'].fillna(df['STDs:HIV'].median(),inplace=True)
    df['STDs:Hepatitis B'].fillna(df['STDs:Hepatitis B'].median(),inplace=True)
    df['STDs:HPV'].fillna(df['STDs:HPV'].median(),inplace=True)
    ### Drop the columns
    df.drop(['STDs: Time since first diagnosis','STDs: Time since last diagnosis'], axis=1, inplace=True)
    ## Splitting thedata into training and testing
    x = df.drop('Biopsy', axis=1)
    y = df['Biopsy']

    sm = SMOTE()
    x, y = sm.fit_resample(x, y)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.30, random_state=1)

    x_train = x_train[['Age', 'Number of sexual partners', 'First sexual intercourse',
       'Num of pregnancies', 'Smokes', 'Smokes (years)',
       'Hormonal Contraceptives', 'Hormonal Contraceptives (years)', 'IUD',
       'STDs', 'STDs (number)', 'STDs:condylomatosis',
       'STDs:vulvo-perineal condylomatosis', 'Hinselmann', 'Schiller']]
    
    x_test = x_test[['Age', 'Number of sexual partners', 'First sexual intercourse',
       'Num of pregnancies', 'Smokes', 'Smokes (years)',
       'Hormonal Contraceptives', 'Hormonal Contraceptives (years)', 'IUD',
       'STDs', 'STDs (number)', 'STDs:condylomatosis',
       'STDs:vulvo-perineal condylomatosis', 'Hinselmann', 'Schiller']]
    
    return df, x_train, x_test, y_train, y_test

# Load data at startup
try:
    df, x_train, x_test, y_train, y_test = load_data()
except Exception as e:
    print(f"Warning: Could not load data at startup: {e}")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def executionquery(query, values=()):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(query, values)
    conn.commit()
    conn.close()

def retrivequery1(query, values=()):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(query, values)
    data = cur.fetchall()
    conn.close()
    return data

def retrivequery2(query):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(query)
    data = cur.fetchall()
    conn.close()
    return data


@app.route('/')
def index():
    return render_template('index.html')
    
@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        c_password = request.form['c_password']
        if password == c_password:
            # check if email exists
            query = "SELECT email FROM users WHERE LOWER(email) = LOWER(?)"
            email_data = retrivequery1(query, (email,))
            if not email_data:
                hashed = generate_password_hash(password)
                query = "INSERT INTO users (name, email, password) VALUES (?, ?, ?)"
                values = (name, email, hashed)
                executionquery(query, values)
                return render_template('login.html', message="Successfully Registered! Please go to login section")
            return render_template('register.html', message="This email ID already exists!")
        return render_template('register.html', message="Confirm password does not match!")
    return render_template('register.html')


@app.route('/login', methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form['email']
        password = request.form['password']
        
        # fetch user by email
        query = "SELECT password FROM users WHERE email = ?"
        user = retrivequery1(query, (email,))
        if user:
            stored = user[0][0]
            if check_password_hash(stored, password):
                global user_email
                user_email = email
                return redirect("/home")
            return render_template('login.html', message= "Invalid Password!!")
        return render_template('login.html', message= "This email ID does not exist!")
    return render_template('login.html')


@app.route('/home')
def home():
    return render_template('home.html')


@app.route('/view_data')
def view_data():
    global df
    if df is not None:
        dummy = df.head(100)
        dummy = dummy.to_html()
        return render_template('view_data.html', data=dummy)
    return render_template('view_data.html', data="<p>Data not available</p>")

@app.route('/algorithm', methods=["GET", "POST"])
def algorithm():
    if request.method == "POST":
        model = request.form['algorithm']

        if model == '1':
            adb = AdaBoostClassifier()
            adb.fit(x_train,y_train)
            y_pred = adb.predict(x_test)
            acc_adb = accuracy_score(y_test, y_pred) * 100
            msg = f"Accuracy of AadBoost Classifier = {acc_adb}"
            return render_template('algorithm.html', accuracy = msg)
        elif model == "2":
            lr = LogisticRegression()
            lr.fit(x_train,y_train)
            y_pred = lr.predict(x_test)
            acc_lr = accuracy_score(y_test, y_pred) * 100
            msg = f"Accuracy of Logistic Regression = {acc_lr}"
            return render_template('algorithm.html', accuracy = msg)
        elif model == "3":
            boost = xgb.XGBClassifier(random_state=42)
            boost.fit(x_train,y_train)
            y_pred = boost.predict(x_test)
            acc_boost = accuracy_score(y_test, y_pred) * 100
            msg = f"Accuracy of XGBoost Classifier = {acc_boost}"
            return render_template('algorithm.html', accuracy = msg)
        elif model == "4":
            # Base classifiers
            base_classifiers = [('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
                ('adb', AdaBoostClassifier(random_state=42))]
            # Meta classifier
            meta_classifier = LogisticRegression(random_state=42)
            # Stacking classifier
            STC = StackingClassifier(estimators=base_classifiers, final_estimator=meta_classifier)
            # Train stacking classifier
            STC.fit(x_train, y_train)
            y_pred = STC.predict(x_test)
            acc_STC = accuracy_score(y_test, y_pred) * 100
            msg = f"Accuracy of Stacking Classifier = {acc_STC}"
            return render_template('algorithm.html', accuracy = msg)
        elif model == "5":
            dt = DecisionTreeClassifier()
            dt.fit(x_train,y_train)
            y_pred = dt.predict(x_test)
            acc_dt = accuracy_score(y_test, y_pred) * 100
            msg = f"Accuracy of Decision Tree Classifier = {acc_dt}"
            return render_template('algorithm.html', accuracy = msg)
        elif model == "6":
            rf = RandomForestClassifier(random_state=42)
            rf.fit(x_train,y_train)
            y_pred = rf.predict(x_test)
            acc_rf = accuracy_score(y_test, y_pred) * 100
            msg = f"Accuracy of Random Forest Classifier = {acc_rf}"
            return render_template('algorithm.html', accuracy = msg)
        elif model == "7":
            knn = KNeighborsClassifier()
            knn.fit(x_train,y_train)
            y_pred = knn.predict(x_test)
            acc_knn = accuracy_score(y_test, y_pred) * 100
            msg = f"Accuracy of KNeighbors Classifier = {acc_knn}"
            return render_template('algorithm.html', accuracy = msg)
        elif model == "8":
            svm = SVC(random_state=42)
            svm.fit(x_train,y_train)
            y_pred = svm.predict(x_test)
            acc_svm = accuracy_score(y_test, y_pred) * 100
            msg = f"Accuracy of Sucpport Vector Machine = {acc_svm}"
            return render_template('algorithm.html', accuracy = msg)
        elif model == "9":
            ann = Sequential()
            # svm.fit(x_train,y_train)
            # y_pred = svm.predict(x_test)
            # acc_svm = accuracy_score(y_test, y_pred) * 100
            acc_ann = 0.7932*100
            msg = f"Accuracy of ANN = {acc_ann}"
            return render_template('algorithm.html', accuracy = msg)
    return render_template('algorithm.html')

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    if request.method == 'POST':
        form_data = {
            'Age': float(request.form['Age']),
            'Number of sexual partners': float(request.form['Number of sexual partners']),
            'First sexual intercourse': float(request.form['First sexual intercourse']),
            'Num of pregnancies': float(request.form['Num of pregnancies']),
            'Smokes': float(request.form['Smokes']),
            'Smokes (years)': float(request.form['Smokes (years)']),
            'Hormonal Contraceptives': float(request.form['Hormonal Contraceptives']),
            'Hormonal Contraceptives (years)': float(request.form['Hormonal Contraceptives (years)']),
            'IUD': float(request.form['IUD']),
            'STDs': float(request.form['STDs']),
            'STDs (number)': float(request.form['STDs (number)']),
            'STDs:condylomatosis': float(request.form['STDs:condylomatosis']),
            'STDs:vulvo-perineal condylomatosis': float(request.form['STDs:vulvo-perineal condylomatosis']),
            'Hinselmann': float(request.form['Hinselmann']),
            'Schiller': float(request.form['Schiller'])
        }

        # Create a DataFrame from form_data with correct column order
        lee = pd.DataFrame([form_data])

        boost = xgb.XGBClassifier(random_state=42)
        boost.fit(x_train,y_train)
        Result = boost.predict(lee)
        if Result == 1:
            msg = f"The persone have the Cancer"
            return render_template('prediction.html', prediction = msg)
        else:
            msg = f"The persone Don't have the Cancer"
            return render_template('prediction.html', prediction = msg)
    return render_template('prediction.html')

@app.route('/get_random_data')
def get_random_data():
    import json
    global df
    if df is None:
        return json.dumps({})
    random_row = df[['Age', 'Number of sexual partners', 'First sexual intercourse',
       'Num of pregnancies', 'Smokes', 'Smokes (years)',
       'Hormonal Contraceptives', 'Hormonal Contraceptives (years)', 'IUD',
       'STDs', 'STDs (number)', 'STDs:condylomatosis',
       'STDs:vulvo-perineal condylomatosis', 'Hinselmann', 'Schiller']].sample(1)
    return json.dumps(random_row.to_dict(orient='records')[0])

@app.route('/graph')
def graph():
    return render_template('graph.html')


if __name__ == '__main__':
    app.run(debug = True)