import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from features import extract_features
from data_prep import load_and_preprocess_data
import joblib
import os

def train_models(X, y):
    """Train Naive Bayes and SVM, evaluate, and save the best model."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training models...")
    
    # Naive Bayes (fast for text)
    nb = MultinomialNB(alpha=1.0)
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)
    nb_acc = accuracy_score(y_test, y_pred_nb)
    nb_f1 = f1_score(y_test, y_pred_nb)
    print(f"Naive Bayes - Accuracy: {nb_acc:.3f}, F1: {nb_f1:.3f}")
    print("Naive Bayes Report:\n", classification_report(y_test, y_pred_nb))
    
    # SVM (robust for mixed features)
    svm = SVC(kernel='linear', probability=True, random_state=42)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    svm_acc = accuracy_score(y_test, y_pred_svm)
    svm_f1 = f1_score(y_test, y_pred_svm)
    print(f"SVM - Accuracy: {svm_acc:.3f}, F1: {svm_f1:.3f}")
    print("SVM Report:\n", classification_report(y_test, y_pred_svm))
    
    # Cross-validation for robustness
    cv_scores_nb = cross_val_score(nb, X_train, y_train, cv=5, scoring='f1')
    cv_scores_svm = cross_val_score(svm, X_train, y_train, cv=5, scoring='f1')
    print(f"NB CV F1: {cv_scores_nb.mean():.3f} (+/- {cv_scores_nb.std() * 2:.3f})")
    print(f"SVM CV F1: {cv_scores_svm.mean():.3f} (+/- {cv_scores_svm.std() * 2:.3f})")
    
    # Save best model (SVM if better F1, else NB)
    if svm_f1 > nb_f1:
        joblib.dump(svm, 'spam_model.pkl')
        print("Saved SVM as best model.")
    else:
        joblib.dump(nb, 'spam_model.pkl')
        print("Saved Naive Bayes as best model.")
    
    return nb, svm, {'nb': (nb_acc, nb_f1), 'svm': (svm_acc, svm_f1)}

# Synthetic data generator (for testing without external data)
def generate_synthetic_data(n_samples=2000):
    """Generate balanced synthetic dataset."""
    np.random.seed(42)
    n_spam = n_samples // 2
    n_ham = n_samples - n_spam
    
    # Spam-like text
    spam_bodies = np.random.choice([
        'free money offer click now urgent', 'win lottery prize scam alert', 'viagra cheap buy online'
    ], n_spam)
    spam_subjects = np.random.choice(['amazing deal', 'limited time'], n_spam)
    
    # Ham-like text
    ham_bodies = np.random.choice([
        'meeting tomorrow office', 'hello how are you', 'family dinner plans'
    ], n_ham)
    ham_subjects = np.random.choice(['schedule update', 'personal note'], n_ham)
    
    # Combine
    data = {
        'body': np.concatenate([spam_bodies, ham_bodies]),
        'subject': np.concatenate([spam_subjects, ham_subjects]),
        'sender_ip': np.random.choice(['192.168.1.1', '10.0.0.1', 'blacklist_ip'], n_samples),
        'domain_age_days': np.concatenate([
            np.random.randint(1, 30, n_spam),  # Young domains for spam
            np.random.randint(100, 365, n_ham)  # Older for ham
        ]),
        'label': np.concatenate([['spam'] * n_spam, ['ham'] * n_ham])
    }
    df = pd.DataFrame(data)
    # Shuffle the data to mix spam and ham
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    os.makedirs('../data', exist_ok=True)
    df.to_csv('../data/synthetic_emails.csv', index=False)
    print(f"Generated {n_samples} synthetic samples to ../data/synthetic_emails.csv")
    return df

if __name__ == "__main__":
    # Load or generate data
    try:
        df = load_and_preprocess_data('../data/emails.csv')
    except FileNotFoundError:
        print("No real data found. Generating synthetic...")
        generate_synthetic_data()
        df = load_and_preprocess_data('../data/synthetic_emails.csv')
    
    # Extract features
    X, y, _ = extract_features(df)
    
    # Train and evaluate
    nb, svm, metrics = train_models(X, y)
    
    print("\nTraining complete! Check 'spam_model.pkl' and 'vectorizer.pkl' for inference.")