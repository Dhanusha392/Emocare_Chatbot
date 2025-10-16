# EmotionCare 🧠💬

EmotionCare is a Flask-based web application designed to detect user emotions through text input, respond empathetically using a large language model, and alert loved ones if negative emotional patterns are detected. It combines a custom-trained BERT model with Sambanova's AI API to deliver accurate emotion detection and meaningful interaction.

---

## 💡 Features

- 🧠 **Emotion Detection** via:
  - Custom-trained BERT model
  - Sambanova Emotion API
- 🤗 **Empathetic Responses** powered by LLMs
- 📊 **Emotion Tracking** with user analytics
- 📧 **Alert System** that emails family if a user experiences repeated negative emotions
- 👥 **User Accounts** (register/login)
- 📈 **Emotion Charts** using Chart.js

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/emotioncare.git
cd emotioncare
````

### 2. Create a virtual environment and activate it

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up the model

Make sure the directory `saved_bert_emotion_model/` exists in the project root and contains the custom-trained BERT model files:

```
pytorch_model.bin
config.json
tokenizer_config.json
vocab.txt
```

---

## 🔐 Configuration

1. **Email credentials**: Update your SMTP email credentials in `app.py`:

```python
EMAIL_ADDRESS = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"
```

2. **API Key**: Replace `API_KEY` with your valid Sambanova key in `app.py`:

```python
API_KEY = "your-sambanova-api-key"
```

---

## ▶️ Run the App

```
python app.py
```

Visit [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

---

## 📂 Project Structure

```
emotioncare/
│
├── templates/
│   ├── index.html
│   ├── profile.html
│   └── user_charts.html
│
├── saved_bert_emotion_model/
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer_config.json
│   └── vocab.txt
│
├── users.db                 # SQLite database
├── app.py                   # Main Flask application
├── requirements.txt
└── README.md
```

---

## 📊 Emotion Chart Sample

The `/user_charts` route shows:

* A weekly emotion summary (bar chart)
* A 7-day daily breakdown of emotions (line chart)

---

## ⚠️ Notes

* If you deploy publicly, never hardcode API keys or credentials. Use `.env` files and environment variables.
* Make sure SMTP settings allow third-party access (Gmail may require "App Passwords").
* Use HTTPS and secure cookie flags (`Secure`, `HttpOnly`) in production.

---

## 📄 License

MIT License – feel free to modify and use for your projects.

````

---

## 📦 `requirements.txt`

```txt
Flask==2.3.3
torch==2.2.2
transformers==4.38.2
requests==2.31.0
email-validator==2.1.0.post1
````
