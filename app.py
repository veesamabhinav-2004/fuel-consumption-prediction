from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
import matplotlib
matplotlib.use('Agg')   # ✅ FIX: disables GUI (Tkinter)
import matplotlib.pyplot as plt
import joblib
import numpy as np
import sqlite3
import os
import pandas as pd

app = Flask(__name__)
app.secret_key = 'fuel_prediction_secret_key_2026'

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin):
    def __init__(self, id, username, password):
        self.id = id
        self.username = username
        self.password = password

@login_manager.user_loader
def load_user(user_id):
    try:
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        user = cursor.fetchone()
        conn.close()
        if user:
            return User(id=user[0], username=user[1], password=user[2])
        return None
    except:
        return None

def init_db():
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Upload Configuration
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'csv'

# ====================== ROUTES ======================

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if not username or not password:
            flash('Please fill all fields', 'danger')
            return render_template('signup.html')
        
        hashed = generate_password_hash(password)
        try:
            conn = sqlite3.connect('users.db')
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed))
            conn.commit()
            conn.close()
            flash('✅ Account created! Please login.', 'success')
            return redirect(url_for('login'))
        except:
            flash('❌ Username already exists!', 'danger')
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if not username or not password:
            flash('Please enter username and password', 'danger')
            return render_template('login.html')
        
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = cursor.fetchone()
        conn.close()
        
        if user and check_password_hash(user[2], password):
            user_obj = User(id=user[0], username=user[1], password=user[2])
            login_user(user_obj)
            session['username'] = username
            flash('✅ Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('❌ Invalid username or password!', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('login'))

@app.route('/index')
@login_required
def index():
    return render_template('index.html')

# ====================== UPLOAD (Show Original Data) ======================
@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected', 'danger')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            try:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                df = pd.read_csv(filepath)   # ← Original data, no changes
                
                preview = df.to_html(classes='table table-striped table-hover', index=False)
                
                flash('✅ File uploaded successfully!', 'success')
                return render_template('upload.html', 
                                     preview=preview, 
                                     filename=filename,
                                     total_rows=len(df),
                                     total_cols=len(df.columns))
            except Exception as e:
                flash(f'Error: {str(e)}', 'danger')
    
    return render_template('upload.html')


# ====================== LOAD DEFAULT (Show Original Data) ======================
@app.route('/load_default')
@login_required
def load_default():
    try:
        filepath = os.path.join('data', 'vehicle_fuel_data.csv')
        df = pd.read_csv(filepath)   # ← Original data, no changes
        
        preview = df.to_html(classes='table table-striped table-hover', index=False)
        
        flash('✅ Default dataset loaded successfully!', 'success')
        
        return render_template('upload.html', 
                             preview=preview, 
                             filename='vehicle_fuel_data.csv',
                             total_rows=len(df),
                             total_cols=len(df.columns))
    except Exception as e:
        flash(f'Error: {str(e)}', 'danger')
        return redirect(url_for('upload'))
    

    
# ====================== SIMPLE DATA PREPROCESSING (No Change) ======================
@app.route('/preprocess')
@login_required
def preprocess():
    try:
        # Load the dataset without modifying it
        import glob
        
        uploaded_files = glob.glob(os.path.join(app.config['UPLOAD_FOLDER'], '*.csv'))
        
        if uploaded_files:
            filepath = uploaded_files[-1]
            filename = os.path.basename(filepath)
        else:
            filepath = os.path.join('data', 'vehicle_fuel_data.csv')
            filename = 'vehicle_fuel_data.csv'
        
        df = pd.read_csv(filepath)   # Original data - no changes
        
        # Just collect information
        shape = df.shape
        missing_values = df.isnull().sum().to_dict()
        data_types = {col: str(dtype) for col, dtype in df.dtypes.items()}
        describe = df.describe().round(2).to_html(classes='table table-striped table-hover')
        
        has_missing = df.isnull().values.any()
        
        flash('✅ Dataset loaded successfully for preprocessing!', 'success')
        
        return render_template('preprocess.html',
                             filename=filename,
                             shape=shape,
                             missing_values=missing_values,
                             data_types=data_types,
                             describe=describe,
                             has_missing=has_missing,
                             columns=list(df.columns))
    
    except Exception as e:
        flash(f'Error loading data: {str(e)}', 'danger')
        return redirect(url_for('upload'))
    
# ====================== PREDICTION PAGE ======================
# ====================== PREDICTION WITH REAL ML MODEL ======================
@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    if request.method == 'POST':
        try:
            car_name = request.form['car_name']
            car_model = request.form['car_model']
            fuel_type = request.form['fuel_type']
            rpm = float(request.form['rpm'])
            speed = float(request.form['speed'])
            throttle = float(request.form['throttle'])
            engine_load = float(request.form['engine_load'])

            # Load dataset with proper path
            try:
                df = pd.read_csv('vehicle_fuel_data.csv')
            except FileNotFoundError:
                # Try looking in 'data' folder if you have one
                df = pd.read_csv('data/vehicle_fuel_data.csv')

            # Prepare input
            input_data = pd.DataFrame({
                'rpm': [rpm],
                'speed': [speed],
                'throttle': [throttle],
                'engine_load': [engine_load]
            })

            # Train or load model
            try:
                model = joblib.load('models/fuel_model.pkl')
            except:
                X = df[['rpm', 'speed', 'throttle', 'engine_load']]
                y = df['fuel_consumption']
                
                model = Ridge(alpha=1.0)
                model.fit(X, y)
                
                os.makedirs('models', exist_ok=True)
                joblib.dump(model, 'models/fuel_model.pkl')

            fuel_consumption = round(model.predict(input_data)[0], 2)

            # Save to session
            session['fuel_consumption'] = fuel_consumption
            session['speed'] = speed
            session['rpm'] = rpm
            session['throttle'] = throttle
            session['engine_load'] = engine_load
            session['car_name'] = car_name
            session['car_model'] = car_model
            session['fuel_type'] = fuel_type

            return render_template('prediction.html',
                                 car_name=car_name,
                                 car_model=car_model,
                                 fuel_type=fuel_type,
                                 rpm=rpm,
                                 speed=speed,
                                 throttle=throttle,
                                 engine_load=engine_load,
                                 fuel_consumption=fuel_consumption,
                                 predicted=True)

        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')
            return redirect(url_for('prediction'))

    return render_template('prediction.html', predicted=False)


# ====================== DRIVER CLASSIFICATION WITH REAL ML ======================
@app.route('/driver_classification', methods=['GET', 'POST'])
@login_required
def driver_classification():
    if request.method == 'POST':
        try:
            speed = float(request.form['speed'])
            rpm = float(request.form['rpm'])
            throttle = float(request.form['throttle'])
            engine_load = float(request.form['engine_load'])
            fuel_consumption = float(request.form['fuel_consumption'])

            input_data = pd.DataFrame({
                'speed': [speed],
                'rpm': [rpm],
                'throttle': [throttle],
                'engine_load': [engine_load],
                'fuel_consumption': [fuel_consumption]
            })

            # ===== LOAD OR TRAIN MODEL =====
            try:
                clf = joblib.load('models/driver_model.pkl')
            except:
                try:
                    df = pd.read_csv('vehicle_fuel_data.csv')
                except FileNotFoundError:
                    df = pd.read_csv('data/vehicle_fuel_data.csv')

                # Create labels
                df['driver_type'] = np.where(
                    (df['speed'] > 100) | (df['rpm'] > 3500) | (df['throttle'] > 60),
                    'Aggressive',
                    np.where((df['speed'] < 70) & (df['throttle'] < 40), 'Eco', 'Normal')
                )

                X = df[['speed', 'rpm', 'throttle', 'engine_load', 'fuel_consumption']]
                y = df['driver_type']

                clf = RandomForestClassifier(n_estimators=100, random_state=42)
                clf.fit(X, y)

                os.makedirs('models', exist_ok=True)
                joblib.dump(clf, 'models/driver_model.pkl')

            # ===== PREDICTION =====
            driver_type = clf.predict(input_data)[0]

            # ===== RESULT MESSAGE =====
            if driver_type == 'Aggressive':
                color = "danger"
                message = "High risk driving pattern detected. Please drive more smoothly."
            elif driver_type == 'Normal':
                color = "warning"
                message = "Average driving pattern. Room for improvement."
            else:
                color = "success"
                message = "Excellent! You are driving efficiently."

            # ===== SAVE TO SESSION =====
            session['driver_type'] = driver_type
            session['fuel_consumption'] = fuel_consumption
            session['speed'] = speed
            session['rpm'] = rpm
            session['throttle'] = throttle
            session['engine_load'] = engine_load

            # ===== SAVE TO DATABASE (FIXED PROPERLY) =====
            conn = sqlite3.connect('users.db')
            cursor = conn.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT,
                    fuel REAL,
                    driver TEXT,
                    speed REAL,
                    rpm REAL,
                    throttle REAL,
                    engine_load REAL
                )
            """)

            cursor.execute("""
                INSERT INTO reports (username, fuel, driver, speed, rpm, throttle, engine_load)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                session['username'],
                fuel_consumption,
                driver_type,
                speed, rpm, throttle, engine_load
            ))

            conn.commit()
            conn.close()

            # ===== RETURN RESULT =====
            return render_template('driver_classification.html',
                                   speed=speed, rpm=rpm, throttle=throttle,
                                   engine_load=engine_load,
                                   fuel_consumption=fuel_consumption,
                                   driver_type=driver_type,
                                   color=color, message=message,
                                   classified=True)

        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')

    return render_template('driver_classification.html', classified=False)



# ====================== PRECAUTIONS ======================
@app.route('/precautions', methods=['GET', 'POST'])
@login_required
def precautions():
    if request.method == 'POST':
        try:
            driver_type = request.form.get('driver_type', 'Normal Driver')
            fuel_consumption = float(request.form.get('fuel_consumption', 8.0))

            # Generate precautions based on inputs
            if driver_type == "Aggressive Driver":
                driver_precautions = [
                    "Avoid sudden acceleration and hard braking",
                    "Maintain steady speed instead of frequent speeding",
                    "Reduce high RPM driving - shift gears earlier",
                    "Avoid aggressive overtaking"
                ]
            elif driver_type == "Normal Driver":
                driver_precautions = [
                    "Try to maintain consistent speed",
                    "Use cruise control on highways when possible",
                    "Avoid unnecessary idling",
                    "Plan routes to reduce traffic stops"
                ]
            else:  # Eco Driver
                driver_precautions = [
                    "Excellent driving! Continue smooth acceleration",
                    "Maintain your current efficient style",
                    "Consider carpooling or public transport occasionally",
                    "Keep tyre pressure optimal for even better efficiency"
                ]

            # Fuel consumption based precautions
            if fuel_consumption > 10:
                fuel_precautions = [
                    "High fuel consumption detected - urgent improvement needed",
                    "Check for engine tuning or maintenance issues",
                    "Reduce load on vehicle (remove unnecessary weight)",
                    "Avoid driving during peak traffic hours"
                ]
            elif fuel_consumption > 7:
                fuel_precautions = [
                    "Fuel consumption is above average",
                    "Try maintaining 50-60 km/h in city for better mileage",
                    "Use AC sparingly or at moderate temperature",
                    "Keep windows closed at high speeds"
                ]
            else:
                fuel_precautions = [
                    "Good fuel efficiency!",
                    "Maintain regular vehicle servicing",
                    "Keep tyres properly inflated",
                    "Use recommended engine oil"
                ]

            return render_template('precautions.html',
                                 driver_type=driver_type,
                                 fuel_consumption=fuel_consumption,
                                 driver_precautions=driver_precautions,
                                 fuel_precautions=fuel_precautions,
                                 show_result=True)

        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')

    # GET request - show form (with sample data for easy testing)
    return render_template('precautions.html', show_result=False)

# ====================== VISUAL REPRESENTATION ======================
@app.route('/visual_representation')
@login_required
def visual_representation():
    # Get data from session (we will set this from Prediction and Driver Classification)
    fuel_consumption = session.get('fuel_consumption', 7.8)
    driver_type = session.get('driver_type', 'Normal Driver')
    speed = session.get('speed', 85)
    rpm = session.get('rpm', 2200)
    throttle = session.get('throttle', 35)
    engine_load = session.get('engine_load', 45)

    return render_template('visual_representation.html',
                         fuel_consumption=fuel_consumption,
                         driver_type=driver_type,
                         speed=speed,
                         rpm=rpm,
                         throttle=throttle,
                         engine_load=engine_load)

# ====================== STATE-WISE FUEL CONSUMPTION ======================
@app.route('/state_wise_analysis')
@login_required
def state_wise_analysis():
    # Sample data for Indian states (you can expand this later)
    states_data = [
        {"state": "Maharashtra", "consumption": "18.5%", "rank": 1, "imports": "High (Mumbai Port)", "reason": "Industrial hub + High vehicle density"},
        {"state": "Tamil Nadu", "consumption": "12.8%", "rank": 2, "imports": "Moderate (Chennai Port)", "reason": "Auto manufacturing + Commercial transport"},
        {"state": "Gujarat", "consumption": "11.2%", "rank": 3, "imports": "Very High (Kandla Port)", "reason": "Petrochemical industries"},
        {"state": "Karnataka", "consumption": "9.7%", "rank": 4, "imports": "Moderate", "reason": "IT + Growing urban fleet"},
        {"state": "Uttar Pradesh", "consumption": "8.9%", "rank": 5, "imports": "Low", "reason": "Large population + Agricultural vehicles"}
    ]
    return render_template('state_wise_analysis.html', states_data=states_data)

@app.route('/download_report')
@login_required
def download_report():
    try:
        # ===== GET DATA FROM SESSION =====
        fuel = session.get('fuel_consumption')
        driver = session.get('driver_type')
        speed = session.get('speed')
        rpm = session.get('rpm')
        throttle = session.get('throttle')
        engine_load = session.get('engine_load')

        # ===== VALIDATION =====
        if None in [fuel, driver, speed, rpm, throttle, engine_load]:
            flash("⚠️ Please complete prediction first!", "warning")
            return redirect(url_for('prediction'))

        # ===== GENERATE CHARTS =====
        import matplotlib.pyplot as plt

        # Chart 1: Fuel comparison
        plt.figure()
        plt.bar(['Your Vehicle', 'Eco', 'Normal', 'High'],
                [fuel, 5.5, 8.2, 12])
        fuel_chart = 'static/fuel_chart.png'
        plt.savefig(fuel_chart)
        plt.close()


        # ===== PIE CHART (Driver Classification) =====
        plt.figure()

        # Default distribution
        eco = 25
        normal = 35
        aggressive = 20

# Highlight user's driver type
        if driver == "Eco":
            eco = 65
        elif driver == "Normal":
            normal = 65
        else:
            aggressive = 65

        labels = ['Eco Driver', 'Normal Driver', 'Aggressive Driver']
        sizes = [eco, normal, aggressive]

        plt.pie(sizes, labels=labels, autopct='%1.1f%%')
        plt.title("Driver Classification Distribution")

        pie_chart = 'static/pie_chart.png'
        plt.savefig(pie_chart)
        plt.close()

        # Chart 2: Driving parameters
        plt.figure()
        plt.plot([speed, rpm/40, throttle, engine_load])
        plt.xticks([0,1,2,3], ['Speed','RPM','Throttle','Load'])
        param_chart = 'static/param_chart.png'
        plt.savefig(param_chart)
        plt.close()

        # ===== PRECAUTIONS LOGIC =====
        if driver == "Aggressive":
            precautions = [
                "Avoid sudden acceleration",
                "Reduce high RPM driving",
                "Drive smoothly"
            ]
        elif driver == "Normal":
            precautions = [
                "Maintain consistent speed",
                "Avoid unnecessary braking"
            ]
        else:
            precautions = [
                "Excellent driving",
                "Maintain current efficiency"
            ]

        # ===== CREATE PDF =====
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
        from reportlab.lib.styles import getSampleStyleSheet

        pdf_path = 'static/report.pdf'
        doc = SimpleDocTemplate(pdf_path)
        styles = getSampleStyleSheet()

        content = []

        # ===== TITLE =====
        content.append(Paragraph("🚗 Fuel Consumption Intelligent Report", styles['Title']))
        content.append(Spacer(1, 20))

        # ===== INPUT VALUES =====
        content.append(Paragraph("🔹 Input Parameters", styles['Heading2']))
        content.append(Paragraph(f"Speed: {speed} km/h", styles['Normal']))
        content.append(Paragraph(f"RPM: {rpm}", styles['Normal']))
        content.append(Paragraph(f"Throttle: {throttle}%", styles['Normal']))
        content.append(Paragraph(f"Engine Load: {engine_load}%", styles['Normal']))
        content.append(Spacer(1, 15))

        # ===== PREDICTION =====
        content.append(Paragraph("🔹 Fuel Prediction", styles['Heading2']))
        content.append(Paragraph(f"Fuel Consumption: {fuel} L/100km", styles['Normal']))
        content.append(Spacer(1, 15))

        # ===== DRIVER CLASSIFICATION =====
        content.append(Paragraph("🔹 Driver Classification", styles['Heading2']))
        content.append(Paragraph(f"Driver Type: {driver}", styles['Normal']))
        content.append(Spacer(1, 15))

        # ===== PRECAUTIONS =====
        content.append(Paragraph("🔹 Precautions & Recommendations", styles['Heading2']))
        for p in precautions:
            content.append(Paragraph(f"• {p}", styles['Normal']))
        content.append(Spacer(1, 20))

        # ===== VISUAL REPRESENTATION =====
        content.append(Paragraph("🔹 Visual Analysis", styles['Heading2']))
        content.append(Image(fuel_chart, width=400, height=200))
        content.append(Spacer(1, 10))
        content.append(Image(param_chart, width=400, height=200))

        # ===== VISUAL REPRESENTATION =====

        content.append(Image(pie_chart, width=400, height=200))

        # BUILD PDF
        doc.build(content)

        return redirect('/static/report.pdf')

    except Exception as e:
        return str(e)

@app.route('/history')
@login_required
def history():
    try:
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT,
                fuel REAL,
                driver TEXT,
                speed REAL,
                rpm REAL,
                throttle REAL,
                engine_load REAL
            )
        """)

        cursor.execute("SELECT * FROM reports WHERE username = ?", (session['username'],))
        data = cursor.fetchall()
        conn.close()

        return render_template('history.html', reports=data)

    except Exception as e:
        return str(e)

@app.route('/download_report/<int:report_id>')
@login_required
def download_report_history(report_id):
    try:
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM reports WHERE id = ?", (report_id,))
        data = cursor.fetchone()
        conn.close()

        if not data:
            return "Report not found"

        # Extract values
        _, username, fuel, driver, speed, rpm, throttle, engine_load = data

        # ===== CREATE PDF =====
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet

        pdf_path = f'static/report_{report_id}.pdf'
        doc = SimpleDocTemplate(pdf_path)
        styles = getSampleStyleSheet()

        content = []

        content.append(Paragraph("Fuel Consumption Report", styles['Title']))
        content.append(Spacer(1, 20))

        content.append(Paragraph(f"Username: {username}", styles['Normal']))
        content.append(Paragraph(f"Fuel Consumption: {fuel} L/100km", styles['Normal']))
        content.append(Paragraph(f"Driver Type: {driver}", styles['Normal']))
        content.append(Spacer(1, 10))

        content.append(Paragraph(f"Speed: {speed}", styles['Normal']))
        content.append(Paragraph(f"RPM: {rpm}", styles['Normal']))
        content.append(Paragraph(f"Throttle: {throttle}", styles['Normal']))
        content.append(Paragraph(f"Engine Load: {engine_load}", styles['Normal']))

        doc.build(content)

        return redirect(f'/static/report_{report_id}.pdf')

    except Exception as e:
        return str(e)
    
if __name__ == '__main__':
    app.run(debug=True)