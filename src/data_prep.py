import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import os

# Download NLTK resources if not already (quiet mode)
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """Clean and preprocess email text (body or subject)."""
    if pd.isna(text) or text == '':
        return ''
    text = re.sub(r'[^a-zA-Z\s]', '', str(text).lower())  # Remove non-alphabetic chars
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

def load_and_preprocess_data(file_path):
    """
    Load CSV data and preprocess.
    Expected columns: 'body', 'subject', 'sender_ip', 'domain_age_days', 'label' (spam/ham as strings).
    Outputs processed DF with 'clean_body', 'clean_subject', 'ip_blacklisted', 'domain_new', 'label' (0/1).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}. Generate synthetic data first.")
    
    df = pd.read_csv(file_path)
    
    # Preprocess text columns
    df['clean_body'] = df['body'].apply(preprocess_text)
    df['clean_subject'] = df['subject'].apply(preprocess_text)
    
    # Handle network metadata (simple feature engineering)
    if 'sender_ip' in df.columns:
        df['ip_blacklisted'] = df['sender_ip'].apply(lambda x: 1 if 'blacklist' in str(x).lower() else 0)
    else:
        df['ip_blacklisted'] = 0  # Default if missing
    
    if 'domain_age_days' in df.columns:
        df['domain_new'] = df['domain_age_days'].apply(lambda x: 1 if x < 30 else 0)
    else:
        df['domain_new'] = 0  # Default if missing
    
    # Encode labels (ham=0, spam=1)
    df['label'] = df['label'].map({'ham': 0, 'spam': 1}).fillna(0)
    
    # Drop rows with empty text (optional cleanup)
    df = df[(df['clean_body'] != '') | (df['clean_subject'] != '')].reset_index(drop=True)
    
    # Save processed data
    processed_path = file_path.replace('.csv', '_processed.csv')
    df.to_csv(processed_path, index=False)
    print(f"Processed data saved to {processed_path}")
    
    return df

# Example usage (for standalone testing)
if __name__ == "__main__":
    # Point to your data file (create data/ dir if needed)
    file_path = '../data/synthetic_emails.csv'  # Or 'emails.csv'
    df = load_and_preprocess_data(file_path)
    print(df.head())
    print(f"Dataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")