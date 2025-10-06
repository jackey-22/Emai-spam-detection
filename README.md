# 📧 Email Spam Detection System

A complete machine learning-powered email spam detection system with Flask API and Streamlit web interface. This project uses Natural Language Processing (NLP) and machine learning techniques to classify emails as spam or legitimate (ham) with high accuracy.

## 🚀 Features

- **Machine Learning Models**: Naive Bayes and SVM classifiers with automatic model selection
- **Text Processing**: Advanced NLP preprocessing using NLTK
- **Feature Engineering**: TF-IDF vectorization combined with network metadata features
- **REST API**: Flask-based API for real-time spam detection
- **Web Interface**: Interactive Streamlit dashboard for single and batch email analysis
- **Visualization**: Rich analytics with charts and performance metrics
- **Batch Processing**: Upload CSV files for bulk email analysis

## 📁 Project Structure

```
e:\projects\mail_spam\
├── data/                           # Data directory
│   ├── synthetic_emails.csv       # Generated training data
│   └── synthetic_emails_processed.csv  # Preprocessed training data
├── src/                           # Source code
│   ├── app.py                     # Flask API server
│   ├── data_prep.py              # Data preprocessing utilities
│   ├── features.py               # Feature extraction pipeline
│   ├── models.py                 # Model training and evaluation
│   ├── spam_model.pkl            # Trained ML model (generated)
│   └── vectorizer.pkl            # TF-IDF vectorizer (generated)
├── streamlit_app.py              # Streamlit web interface
├── test_api.py                   # API testing script
├── sample_emails.csv             # Sample data for testing
└── README.md                     # This file
```

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.13+ (tested with Python 3.13.3)
- Windows PowerShell (for Windows users)

### Step 1: Clone or Download Project

```bash
# If using git
git clone <repository-url>
cd mail_spam

# Or download and extract the project files
```

### Step 2: Install Dependencies

```bash
# Install required Python packages
pip install flask joblib pandas numpy scikit-learn nltk scipy streamlit plotly matplotlib seaborn requests
```

### Step 3: Download NLTK Data

```bash
# Download required NLTK datasets
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### Step 4: Train the Model

```bash
# Navigate to src directory and train the model
cd src
python models.py
```

This will:
- Generate synthetic training data (2000 samples)
- Preprocess the text data
- Extract TF-IDF and network features
- Train Naive Bayes and SVM models
- Save the best performing model as `spam_model.pkl`
- Save the vectorizer as `vectorizer.pkl`

## 🔧 Usage Guide

### Option 1: Flask API (Programmatic Access)

#### Start the API Server

```bash
cd src
python app.py
```

The API will be available at `http://127.0.0.1:5000`

#### API Endpoints

**Health Check:**
```http
GET http://127.0.0.1:5000/
```

**Spam Detection:**
```http
POST http://127.0.0.1:5000/predict
Content-Type: application/json

{
  "body": "Free money offer! Click now!",
  "subject": "Amazing Deal",
  "sender_ip": "blacklist_ip",
  "domain_age_days": 5
}
```

**Response:**
```json
{
  "prediction": "spam",
  "spam_probability": 0.95
}
```

#### Test the API

```bash
# Run the test script
python test_api.py
```

### Option 2: Streamlit Web Interface (User-Friendly)

#### Start the Streamlit App

```bash
# From project root directory
streamlit run streamlit_app.py
```

Open your browser to `http://localhost:8501`

#### Using the Web Interface

1. **Single Email Analysis:**
   - Go to "🔍 Spam Detection" tab
   - Enter email body and subject
   - Optionally add sender IP and domain age
   - Click "🔍 Analyze Email"
   - View results with confidence scores and visualizations

2. **Analytics Dashboard:**
   - Go to "📊 Analytics" tab
   - View email distribution charts
   - Analyze feature importance
   - Monitor email volume trends

3. **Batch Processing:**
   - Go to "📝 Batch Processing" tab
   - Upload CSV file with columns: `body`, `subject`, `sender_ip`, `domain_age_days`
   - Click "🔄 Process All Emails"
   - Download results as CSV

## 🧠 How It Works

### 1. Data Preprocessing (`data_prep.py`)

The system preprocesses email text through several steps:

```python
def preprocess_text(text):
    # Convert to lowercase and remove non-alphabetic characters
    text = re.sub(r'[^a-zA-Z\s]', '', str(text).lower())
    
    # Tokenize into words
    tokens = word_tokenize(text)
    
    # Remove stopwords and short words, apply lemmatization
    tokens = [lemmatizer.lemmatize(w) for w in tokens 
              if w not in stop_words and len(w) > 2]
    
    return ' '.join(tokens)
```

**Features:**
- Text normalization (lowercase, remove punctuation)
- Tokenization using NLTK
- Stopword removal
- Lemmatization for word normalization
- Network metadata processing (IP blacklist, domain age)

### 2. Feature Extraction (`features.py`)

The system extracts two types of features:

#### Text Features (TF-IDF)
- **Vocabulary Size**: 5,000 most important terms
- **N-grams**: Unigrams and bigrams (1-2 word combinations)
- **Filtering**: Removes rare (min_df=2) and too common (max_df=0.95) terms
- **Output**: Sparse matrix with TF-IDF scores

#### Network Features
- **IP Blacklisted**: Binary feature (1 if 'blacklist' in IP, 0 otherwise)
- **Domain New**: Binary feature (1 if domain age < 30 days, 0 otherwise)

#### Feature Combination
```python
# Combine sparse text features with dense network features
X = hstack([X_text, X_network], format='csr')
```

### 3. Model Training (`models.py`)

The system trains and compares two models:

#### Models Used
1. **Naive Bayes (MultinomialNB)**
   - Fast training and prediction
   - Works well with text data
   - Probabilistic output

2. **Support Vector Machine (SVM)**
   - Linear kernel for text classification
   - Robust to overfitting
   - Good with mixed feature types

#### Model Selection
- 5-fold cross-validation for robust evaluation
- F1-score as primary metric (handles class imbalance)
- Automatic selection of best performing model
- Model persistence using joblib

#### Training Process
```python
# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

# Train both models
nb = MultinomialNB(alpha=1.0)
svm = SVC(kernel='linear', probability=True)

# Evaluate and save best model
best_model = svm if svm_f1 > nb_f1 else nb
joblib.dump(best_model, 'spam_model.pkl')
```

### 4. Prediction Pipeline

#### Single Email Prediction
1. **Text Preprocessing**: Clean body and subject
2. **Feature Extraction**: Apply TF-IDF vectorizer
3. **Network Features**: Calculate IP and domain features
4. **Feature Combination**: Combine all features
5. **Prediction**: Get class and probability from model
6. **Response**: Return formatted result

#### API Integration
```python
def predict_spam(body, subject, sender_ip, domain_age_days):
    # Preprocess text
    clean_text = preprocess_text(body + ' ' + subject)
    
    # Extract features
    X_text = vectorizer.transform([clean_text])
    X_network = [[ip_blacklisted, domain_new]]
    X = hstack([X_text, X_network])
    
    # Predict
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]
    
    return prediction, probability
```

## 📊 Model Performance

### Training Results
- **Dataset Size**: 2,000 emails (1,000 spam, 1,000 ham)
- **Feature Count**: 5,002 total (5,000 text + 2 network)
- **Training Accuracy**: 100% (on synthetic data)
- **Cross-validation**: 5-fold CV with F1-score evaluation

### Performance Metrics
```
Naive Bayes Performance:
- Accuracy: 100%
- F1-score: 100%
- Cross-validation F1: 100% (±0.000)

SVM Performance:
- Accuracy: 100%
- F1-score: 100%
- Cross-validation F1: 100% (±0.000)
```

*Note: Perfect accuracy is achieved on synthetic data. Real-world performance may vary.*

## 🔍 Testing

### Automated Testing

```bash
# Test Flask API
python test_api.py

# Test with sample data
# Upload sample_emails.csv to Streamlit batch processing
```

### Manual Testing Examples

#### Spam Examples
```json
{
  "body": "Free money offer! Click now to claim your prize!",
  "subject": "URGENT: Limited Time Offer",
  "sender_ip": "blacklist_ip",
  "domain_age_days": 5
}
```

#### Ham Examples
```json
{
  "body": "Meeting scheduled for tomorrow at 2 PM in conference room",
  "subject": "Team Meeting Reminder",
  "sender_ip": "192.168.1.100",
  "domain_age_days": 365
}
```

## 🚨 Troubleshooting

### Common Issues

#### 1. Model Files Not Found
```
Error: Model files not found! Please run models.py first.
```
**Solution:**
```bash
cd src
python models.py
```

#### 2. NLTK Data Missing
```
LookupError: Resource punkt_tab not found.
```
**Solution:**
```bash
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

#### 3. Port Already in Use
```
OSError: [WinError 10048] Only one usage of each socket address
```
**Solution:**
- Change port in `app.py`: `app.run(port=5001)`
- Or kill existing process using the port

#### 4. Import Errors in Streamlit
```
ModuleNotFoundError: No module named 'data_prep'
```
**Solution:**
- Ensure you're running from project root directory
- Check that `src/` directory contains all required files

### Performance Optimization

#### For Large Datasets
1. **Reduce TF-IDF features**: Lower `max_features` in `features.py`
2. **Use sparse matrices**: Already implemented for memory efficiency
3. **Batch processing**: Use Streamlit batch feature for multiple emails

#### For Production Use
1. **Model Retraining**: Use real email data instead of synthetic
2. **Feature Selection**: Apply feature selection techniques
3. **Model Ensemble**: Combine multiple models for better performance
4. **Caching**: Implement prediction caching for repeated requests

## 🔄 Extending the Project

### Adding New Features

#### 1. Email Header Analysis
```python
# In features.py, add header features
def extract_header_features(headers):
    return {
        'return_path_exists': 'Return-Path' in headers,
        'spf_pass': check_spf_record(headers),
        'dkim_valid': verify_dkim(headers)
    }
```

#### 2. Advanced Text Features
```python
# Add sentiment analysis
from textblob import TextBlob

def get_sentiment_features(text):
    blob = TextBlob(text)
    return {
        'polarity': blob.sentiment.polarity,
        'subjectivity': blob.sentiment.subjectivity
    }
```

#### 3. Real-time Model Updates
```python
# Implement online learning
def update_model_online(X_new, y_new):
    # Use SGD classifier for online updates
    model.partial_fit(X_new, y_new)
    joblib.dump(model, 'spam_model.pkl')
```

### Integration Options

#### 1. Email Client Integration
- Outlook add-in
- Gmail extension
- Thunderbird plugin

#### 2. Enterprise Integration
- SMTP server integration
- Microsoft Exchange integration
- Corporate email gateway

#### 3. Cloud Deployment
- AWS Lambda functions
- Azure Functions
- Google Cloud Run

## 📈 Future Improvements

### Model Enhancements
1. **Deep Learning**: Implement LSTM/BERT models for better text understanding
2. **Ensemble Methods**: Combine multiple algorithms
3. **Active Learning**: Continuously improve with user feedback
4. **Transfer Learning**: Use pre-trained language models

### Feature Engineering
1. **URL Analysis**: Extract and analyze embedded links
2. **Image Processing**: Analyze embedded images for spam content
3. **Temporal Features**: Time-based patterns
4. **Social Network Features**: Sender reputation analysis

### System Improvements
1. **Database Integration**: Store emails and predictions
2. **User Management**: Multi-user support with personalization
3. **Audit Logging**: Track all predictions and decisions
4. **A/B Testing**: Compare different model versions

## 📝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Create a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👥 Support

For questions, issues, or contributions:
- Create an issue in the repository
- Contact the development team
- Check the troubleshooting section above

## 🙏 Acknowledgments

- **NLTK**: Natural Language Toolkit for text processing
- **scikit-learn**: Machine learning library
- **Flask**: Web framework for API
- **Streamlit**: Interactive web application framework
- **Plotly**: Interactive visualization library

---

*Built with ❤️ for effective email spam detection*