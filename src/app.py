from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
from data_prep import preprocess_text
from scipy.sparse import hstack, csr_matrix
import os

app = Flask(__name__)

# Load model and vectorizer (assume trained)
try:
    model = joblib.load('spam_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    print("Model and vectorizer loaded successfully.")
except FileNotFoundError:
    print("Error: Run models.py first to train and save model/vectorizer.")
    exit(1)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for real-time spam prediction.
    Expects JSON: {'body': str, 'subject': str, 'sender_ip': str, 'domain_age_days': int}
    Returns: {'prediction': 'spam' or 'ham', 'spam_probability': float}
    """
    if not request.is_json:
        return jsonify({'error': 'Request must be JSON'}), 400
    
    data = request.get_json()
    
    # Validate required fields
    required = ['body', 'subject']
    if not all(field in data for field in required):
        return jsonify({'error': f'Missing required fields: {required}'}), 400
    
    # Extract and preprocess
    body = data.get('body', '')
    subject = data.get('subject', '')
    sender_ip = data.get('sender_ip', 'unknown')
    domain_age_days = data.get('domain_age_days', 0)
    
    clean_body = preprocess_text(body)
    clean_subject = preprocess_text(subject)
    combined_text = clean_body + ' ' + clean_subject
    
    # Text features
    X_text = vectorizer.transform([combined_text])
    
    # Network features (match training logic)
    ip_blacklisted = 1 if 'blacklist' in str(sender_ip).lower() else 0
    domain_new = 1 if domain_age_days < 30 else 0
    X_network = csr_matrix([[ip_blacklisted, domain_new]])  # Sparse for consistency
    
    # Combine
    X = hstack([X_text, X_network])
    
    # Predict
    prediction = model.predict(X)[0]
    spam_prob = model.predict_proba(X)[0][1] if hasattr(model, 'predict_proba') else 0.5
    
    result = {
        'prediction': 'spam' if prediction == 1 else 'ham',
        'spam_probability': float(spam_prob)
    }
    
    return jsonify(result)

@app.route('/', methods=['GET'])
def health_check():
    """Simple health check."""
    return jsonify({'status': 'Email Spam Filter API is running!', 'models_loaded': True})

if __name__ == '__main__':
    print("Starting Flask app on http://127.0.0.1:5000")
    print("Test with: curl -X POST http://127.0.0.1:5000/predict -H 'Content-Type: application/json' -d '{\"body\":\"free money offer\",\"subject\":\"urgent\"}'")
    app.run(debug=True, host='127.0.0.1', port=5000)