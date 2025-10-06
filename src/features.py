import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
import joblib
import os

def extract_features(df):
    """
    Extract TF-IDF features from text and combine with network metadata.
    Returns: X (sparse matrix), y (array), vectorizer (fitted object).
    Assumes DF has 'clean_body', 'clean_subject', 'ip_blacklisted', 'domain_new', 'label'.
    """
    # Combine text fields
    df['combined_text'] = df['clean_body'] + ' ' + df['clean_subject']
    
    # TF-IDF for text (limit features for efficiency)
    vectorizer = TfidfVectorizer(
        max_features=5000, 
        ngram_range=(1, 2),  # Unigrams + bigrams
        min_df=2,  # Ignore rare terms
        max_df=0.95  # Ignore too common
    )
    X_text = vectorizer.fit_transform(df['combined_text'].fillna(''))
    
    # Network features (ensure they exist and are numerical)
    network_cols = ['ip_blacklisted', 'domain_new']
    for col in network_cols:
        if col not in df.columns:
            df[col] = 0
    X_network = df[network_cols].values.astype(np.float64)
    
    # Combine sparse text with dense network
    X = hstack([X_text, X_network], format='csr')
    
    y = df['label'].values.astype(np.int64)
    
    # Save vectorizer for inference
    joblib.dump(vectorizer, 'vectorizer.pkl')
    print(f"Vectorizer saved. Feature shape: {X.shape}")
    
    return X, y, vectorizer

# Example usage (for standalone testing)
if __name__ == "__main__":
    from data_prep import load_and_preprocess_data
    
    # Load preprocessed data
    try:
        file_path = '../data/synthetic_emails_processed.csv'  # Or 'emails_processed.csv'
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print("Processed data not found. Running preprocessing...")
        raw_path = '../data/synthetic_emails.csv'  # Fallback
        df = load_and_preprocess_data(raw_path)
    
    X, y, vectorizer = extract_features(df)
    print(f"Extracted features: X shape {X.shape}, y shape {y.shape}")
    print(f"Sample X (first 5 rows, first 5 cols):\n{X[:5, :5].toarray()}")