from flask import Flask, render_template, request, redirect, url_for, jsonify
import sqlite3
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import requests
import logging
from datetime import datetime
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 🔐 API setup
API_KEY = "1aa96f10-213f-4e95-aa45-69fd07fe4a48"
CHAT_API_URL = "https://api.sambanova.ai/v1/chat/completions"
EMOTION_API_URL = "https://api.sambanova.ai/v1/emotion"  
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

# Email configuration
SMTP_SERVER = "smtp.gmail.com"  
SMTP_PORT = 587
EMAIL_ADDRESS = "phpteam2.fabhost@gmail.com"  
EMAIL_PASSWORD = "jtcoozfgjtrdcobl"  

# 🧱 DB setup
def init_db():
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    
    # Create user table if not exists
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            family_email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    
    # Create user_emotions table if not exists
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_emotions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            emotion TEXT NOT NULL,
            count INTEGER DEFAULT 1,
            date TEXT NOT NULL,
            email_sent INTEGER DEFAULT 0,
            FOREIGN KEY (user_id) REFERENCES user (id)
        )
    ''')
    
    conn.commit()
    conn.close()

init_db()

# � Set device for models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# � Load your custom trained BERT model
try:
    custom_model = BertForSequenceClassification.from_pretrained("saved_bert_emotion_model").to(device)
    custom_tokenizer = BertTokenizer.from_pretrained("saved_bert_emotion_model")
    custom_model.eval()
    logger.info("Custom BERT model loaded successfully")
except Exception as e:
    logger.error(f"Error loading custom BERT model: {e}")
    custom_model = None
    custom_tokenizer = None

# Labels for your custom model
custom_model_labels = ['sad', 'joy', 'love', 'anger', 'fear']

# 🧠 Emotion Prediction
def predict_emotion(text):
    """Combine predictions from custom model and Sambanova API"""
    all_predictions = []
    
    # 1. Get prediction from custom BERT model if available
    if custom_model and custom_tokenizer:
        try:
            custom_model_pred = get_custom_model_prediction(text)
            custom_emotion = custom_model_labels[custom_model_pred]
            all_predictions.append((custom_emotion, 1.0))  # Full confidence for primary prediction
            logger.info(f"Custom BERT prediction: {custom_emotion}")
        except Exception as e:
            logger.error(f"Custom BERT prediction failed: {e}")
    
    # 2. Get prediction from Sambanova AI emotion API
    try:
        sambanova_emotions = get_sambanova_emotion_prediction(text)
        if sambanova_emotions:
            all_predictions.extend(sambanova_emotions)
            logger.info(f"Sambanova predictions: {sambanova_emotions}")
    except Exception as e:
        logger.error(f"Sambanova emotion prediction failed: {e}")
    
    # If we have no predictions, default to neutral
    if not all_predictions:
        all_predictions.append(('neutral', 1.0))
    
    # Combine predictions (simple approach - take the highest confidence)
    combined = {}
    for emotion, score in all_predictions:
        if emotion in combined:
            if score > combined[emotion]:
                combined[emotion] = score
        else:
            combined[emotion] = score
    
    # Get top emotion
    top_emotion = max(combined.items(), key=lambda x: x[1], default=('neutral', 1.0))
    
    return [top_emotion]  # Return as list of tuples for consistency

def get_custom_model_prediction(text):
    """Get prediction from your custom BERT model"""
    inputs = custom_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = custom_model(**inputs)
        return torch.argmax(outputs.logits, dim=1).item()

def get_sambanova_emotion_prediction(text):
    """Get emotion predictions from Sambanova API"""
    payload = {
        "text": text,
        "detailed": True,
        "max_emotions": 3
    }
    
    try:
        response = requests.post(EMOTION_API_URL, json=payload, headers=HEADERS, timeout=3)
        if response.status_code == 200:
            data = response.json()
            # Assuming API returns format: {"emotions": [{"label": "joy", "score": 0.85}, ...]}
            return [(e['label'], e['score']) for e in data.get('emotions', [])]
    except requests.exceptions.RequestException as e:
        logger.error(f"Sambanova emotion API request failed: {e}")
    return []

def get_caring_message(user_text, predicted_emotions):
    """Generate empathetic response using Sambanova API"""
    # Format emotion information
    primary_emotion, primary_score = predicted_emotions[0] if predicted_emotions else ("neutral", 1.0)
    
    # Create context-aware prompt
    prompt = f"""
You are a warm, empathetic friend - not a robot or AI assistant. Respond naturally like a close friend would.

The user said: "{user_text}"
Primary emotion detected: {primary_emotion} (confidence: {primary_score*100:.0f}%)

Guidelines:
1. Use casual language ("buddy", "pal", "hey there")
2. Include 1-2 relevant emojis
3. Show understanding of their emotion
4. Ask a follow-up question
5. Keep it concise (1-2 sentences)

Examples:
- Sad: "Hey buddy 💛 That sounds tough. Want to talk about it?"
- Joy: "Woohoo! 🎉 That's awesome! What's making you so happy?"
- Anger: "Ugh, that's frustrating 😤 Need to vent some more?"

Now respond naturally to:
"{user_text}"
Friend:"""
    
    payload = {
        "model": "Llama-4-Maverick-17B-128E-Instruct",
        "messages": [
            {"role": "system", "content": "You are a warm, empathetic friend."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7 + (primary_score * 0.3),  # More creative for strong emotions
        "max_tokens": 120,
        "top_p": 0.9
    }

    try:
        response = requests.post(CHAT_API_URL, json=payload, headers=HEADERS, timeout=5)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"].strip()
        logger.error(f"API error: {response.status_code} - {response.text}")
    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {e}")
    
    # Fallback responses
    fallbacks = {
        'sad': "Hey there 💛 I'm sorry you're feeling this way. Want to talk about it?",
        'joy': "That's awesome! 😊 What's bringing you joy today?",
        'anger': "I hear you, that sounds frustrating. Need to vent?",
        'fear': "That sounds scary 😟 What's worrying you most?",
        'love': "Aww that's sweet! ❤️ Tell me more!",
        'neutral': "Hey there! What's on your mind today?"
    }
    return fallbacks.get(primary_emotion, fallbacks['neutral'])

def track_user_emotion(user_id, emotion):
    """Track user emotion in database and check if we need to send alert"""
    today = datetime.now().strftime("%Y-%m-%d")
    
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    
    try:
        # Check if we already have this emotion for this user today
        cursor.execute(
            '''SELECT id, count FROM user_emotions 
               WHERE user_id = ? AND emotion = ? AND date = ?''',
            (user_id, emotion, today))
        existing = cursor.fetchone()
        
        if existing:
            # Update count
            new_count = existing[1] + 1
            cursor.execute(
                '''UPDATE user_emotions SET count = ? 
                   WHERE id = ?''',
                (new_count, existing[0]))
            
            # Check if we need to send email (only for negative emotions)
            if emotion in ['sad', 'anger', 'fear'] and new_count >= 5:
                check_and_send_alert(user_id, emotion, new_count, today)
        else:
            # Insert new record
            cursor.execute(
                '''INSERT INTO user_emotions (user_id, emotion, date) 
                   VALUES (?, ?, ?)''',
                (user_id, emotion, today))
            
        conn.commit()
    except Exception as e:
        logger.error(f"Error tracking user emotion: {e}")
    finally:
        conn.close()

def check_and_send_alert(user_id, emotion, count, date):
    """Check if we need to send alert email and send if needed"""
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    
    try:
        # Check if we already sent an email today for this user
        cursor.execute(
            '''SELECT 1 FROM user_emotions 
               WHERE user_id = ? AND date = ? AND email_sent = 1''',
            (user_id, date))
        already_sent = cursor.fetchone()
        
        if not already_sent:
            # Get user details
            cursor.execute(
                '''SELECT name, family_email FROM users WHERE id = ?''',
                (user_id,))
            user = cursor.fetchone()
            
            if user:
                name, family_email = user
                send_alert_email(name, family_email, emotion, count)
                
                # Mark as sent
                cursor.execute(
                    '''UPDATE user_emotions SET email_sent = 1 
                       WHERE user_id = ? AND date = ?''',
                    (user_id, date))
                conn.commit()
                
    except Exception as e:
        logger.error(f"Error checking/sending alert: {e}")
    finally:
        conn.close()

def send_alert_email(user_name, family_email, emotion, count):
    """Send alert email to family member"""
    try:
        # Create message
        msg = MIMEMultipart()
        msg['From'] = EMAIL_ADDRESS
        msg['To'] = family_email
        msg['Subject'] = f"EmotionCare Alert: {user_name} needs support"
        
        # Email body
        emotion_descriptions = {
            'sad': 'sadness',
            'anger': 'anger',
            'fear': 'fear'
        }
        
        body = f"""Hi there,
        
We wanted to let you know that your friend/family member {user_name} has shown signs of {emotion_descriptions.get(emotion, emotion)} {count} times today on EmotionCare.
        
They might appreciate your support right now. Maybe reach out and check in on them?
        
With care,
The EmotionCare Team
"""
        msg.attach(MIMEText(body, 'plain'))
        
        # Send email
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            server.send_message(msg)
            
        logger.info(f"Alert email sent to {family_email}")
    except Exception as e:
        logger.error(f"Failed to send alert email: {e}")

# 🏠 Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        user_message = data['human']
        
        if not user_message.strip():
            return jsonify({'error': 'Empty message'}), 400
            
        predicted_emotions = predict_emotion(user_message)
        logger.info(f"Predicted emotions: {predicted_emotions}")
        
        # Get the primary emotion
        primary_emotion = predicted_emotions[0][0] if predicted_emotions else 'neutral'
        
        # Track the emotion if user is logged in
        if 'user_id' in request.cookies:
            user_id = request.cookies['user_id']
            track_user_emotion(user_id, primary_emotion)
        
        ai_reply = get_caring_message(user_message, predicted_emotions)
        return jsonify({
            'human': user_message, 
            'bot': ai_reply, 
            'emotion': primary_emotion
        })
    
    except Exception as e:
        logger.error(f"Error in analyze endpoint: {e}")
        return jsonify({'error': 'Something went wrong'}), 500

@app.route('/register', methods=['POST'])
def register():
    name = request.form['name']
    email = request.form['email']
    family_email = request.form['family_email']
    password = request.form['password']

    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()

    try:
        cursor.execute(
            'INSERT INTO users (name, email, family_email, password) VALUES (?, ?, ?, ?)',
            (name, email, family_email, password)
        )
        conn.commit()
        return redirect(url_for('index'))
    except sqlite3.IntegrityError:
        return "⚠️ Email already exists!", 400
    finally:
        conn.close()

@app.route('/login', methods=['POST'])
def login():
    email = request.form['email']
    password = request.form['password']

    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    print("hi")
    try:
        cursor.execute('SELECT * FROM users WHERE email = ? and password = ?', (email, password))
        result = cursor.fetchone()
        if result:
            response = redirect(url_for('profile'))
            response.set_cookie('user_id', str(result[0]))  # Store user ID in cookie
            return response
        return "⚠️ Invalid credentials", 401
    finally:
        conn.close()

@app.route('/profile')
def profile():
    user_id = request.cookies.get('user_id')
    if not user_id:
        return redirect(url_for('index'))
    
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    
    try:
        # Get user info
        cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))
        user = cursor.fetchone()
        
        if not user:
            return redirect(url_for('index'))
            
        # Get recent emotions
        cursor.execute('''
            SELECT emotion, SUM(count) as total 
            FROM user_emotions 
            WHERE user_id = ? 
            GROUP BY emotion 
            ORDER BY total DESC
        ''', (user_id,))
        emotions = cursor.fetchall()
        
        return render_template('profile.html', prof_user=user[1], emotions=emotions)
    finally:
        conn.close()
from datetime import datetime, timedelta
@app.route('/user_charts')
def user_charts():
    user_id = request.cookies.get('user_id')
    if not user_id:
        return redirect(url_for('index'))
    
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    
    try:
        # Get user info
        cursor.execute('SELECT name FROM user WHERE id = ?', (user_id,))
        user = cursor.fetchone()
        
        if not user:
            return redirect(url_for('index'))
            
        # Get emotion data for charts
        # Weekly summary
        cursor.execute('''
            SELECT emotion, SUM(count) as total 
            FROM user_emotions 
            WHERE user_id = ? AND date >= date('now', '-7 days')
            GROUP BY emotion 
            ORDER BY total DESC
        ''', (user_id,))
        weekly_emotions = cursor.fetchall()
        
        # Daily breakdown for the last 7 days
        cursor.execute('''
            SELECT date, emotion, SUM(count) as total 
            FROM user_emotions 
            WHERE user_id = ? AND date >= date('now', '-7 days')
            GROUP BY date, emotion
            ORDER BY date
        ''', (user_id,))
        daily_emotions = cursor.fetchall()
        
        # Format data for Chart.js
        emotion_labels = [e[0] for e in weekly_emotions]
        emotion_counts = [e[1] for e in weekly_emotions]
        
        # Get dates for the last 7 days
        dates = []
        for i in range(7):
            date = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
            dates.append(date)
        dates.reverse()
        
        # Prepare daily data for each emotion
        daily_data = {}
        for date, emotion, count in daily_emotions:
            if emotion not in daily_data:
                daily_data[emotion] = {d: 0 for d in dates}
            daily_data[emotion][date] = count
        
        return render_template('user_charts.html', 
                            username=user[0],
                            emotion_labels=emotion_labels,
                            emotion_counts=emotion_counts,
                            dates=dates,
                            daily_data=daily_data)
    finally:
        conn.close()
        
if __name__ == '__main__':
    app.run(debug=True)