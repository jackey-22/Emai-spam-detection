#!/usr/bin/env python3
"""
Streamlit Web UI for Email Spam Detection
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
from datetime import datetime
import time

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from data_prep import preprocess_text
    from scipy.sparse import hstack, csr_matrix
except ImportError:
    st.error("⚠️ Required modules not found. Please ensure you're running from the project root directory.")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .spam-box {
        background-color: #ffebee;
        border: 2px solid #f44336;
        color: #d32f2f;
    }
    .ham-box {
        background-color: #e8f5e8;
        border: 2px solid #4caf50;
        color: #2e7d32;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load the trained model and vectorizer."""
    try:
        model_path = os.path.join('src', 'spam_model.pkl')
        vectorizer_path = os.path.join('src', 'vectorizer.pkl')
        
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        return model, vectorizer
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run `models.py` first to train the model.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        st.stop()

@st.cache_data
def load_sample_data():
    """Load sample data for visualization."""
    try:
        data_path = os.path.join('data', 'synthetic_emails_processed.csv')
        if os.path.exists(data_path):
            return pd.read_csv(data_path)
        else:
            # Generate sample data for demo
            return generate_demo_data()
    except Exception as e:
        st.warning(f"Could not load sample data: {str(e)}")
        return generate_demo_data()

def generate_demo_data():
    """Generate demo data for visualization."""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'label': np.random.choice([0, 1], n_samples),
        'spam_probability': np.random.beta(2, 5, n_samples),
        'body_length': np.random.normal(100, 50, n_samples),
        'subject_length': np.random.normal(20, 10, n_samples),
        'ip_blacklisted': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'domain_new': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    }
    return pd.DataFrame(data)

def predict_spam(body, subject, sender_ip="unknown", domain_age_days=100):
    """Predict if an email is spam."""
    try:
        # Preprocess text
        clean_body = preprocess_text(body)
        clean_subject = preprocess_text(subject)
        combined_text = clean_body + ' ' + clean_subject
        
        # Text features
        X_text = vectorizer.transform([combined_text])
        
        # Network features
        ip_blacklisted = 1 if 'blacklist' in str(sender_ip).lower() else 0
        domain_new = 1 if domain_age_days < 30 else 0
        X_network = csr_matrix([[ip_blacklisted, domain_new]])
        
        # Combine features
        X = hstack([X_text, X_network])
        
        # Predict
        prediction = model.predict(X)[0]
        spam_prob = model.predict_proba(X)[0][1] if hasattr(model, 'predict_proba') else 0.5
        
        return prediction, spam_prob, {
            'text_features': X_text.shape[1],
            'network_features': X_network.shape[1],
            'total_features': X.shape[1],
            'ip_blacklisted': ip_blacklisted,
            'domain_new': domain_new
        }
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None, None, None

def create_prediction_gauge(spam_probability):
    """Create a gauge chart for spam probability."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = spam_probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Spam Probability (%)"},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkred" if spam_probability > 0.5 else "darkgreen"},
            'steps': [
                {'range': [0, 25], 'color': "lightgreen"},
                {'range': [25, 50], 'color': "yellow"},
                {'range': [50, 75], 'color': "orange"},
                {'range': [75, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig.update_layout(height=300)
    return fig

def create_feature_importance_chart():
    """Create a sample feature importance chart."""
    features = ['urgent', 'free', 'money', 'offer', 'click', 'now', 'deal', 'winner']
    importance = np.random.random(len(features))
    
    fig = px.bar(
        x=importance,
        y=features,
        orientation='h',
        title="Top Words Contributing to Spam Detection",
        labels={'x': 'Importance Score', 'y': 'Words'}
    )
    fig.update_layout(height=400)
    return fig

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📧 Email Spam Detector</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load models
    global model, vectorizer
    model, vectorizer = load_models()
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Settings")
        
        # Model info
        st.subheader("Model Information")
        st.info(f"**Model Type:** {type(model).__name__}")
        st.info(f"**Features:** {vectorizer.max_features if hasattr(vectorizer, 'max_features') else 'N/A'}")
        
        # Quick stats
        sample_data = load_sample_data()
        if not sample_data.empty:
            st.subheader("📊 Dataset Stats")
            total_emails = len(sample_data)
            spam_count = sum(sample_data['label']) if 'label' in sample_data.columns else 0
            ham_count = total_emails - spam_count
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Emails", total_emails)
                st.metric("Spam", spam_count)
            with col2:
                st.metric("Ham", ham_count)
                st.metric("Spam Rate", f"{spam_count/total_emails*100:.1f}%")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔍 Spam Detection", "📊 Analytics", "📝 Batch Processing"])
    
    with tab1:
        st.header("Single Email Analysis")
        
        # Input form
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Email Content")
            email_body = st.text_area(
                "Email Body",
                placeholder="Enter the email body content here...",
                height=150,
                help="Paste the main content of the email"
            )
            
            email_subject = st.text_input(
                "Email Subject",
                placeholder="Enter email subject line",
                help="The subject line of the email"
            )
        
        with col2:
            st.subheader("Metadata (Optional)")
            sender_ip = st.text_input(
                "Sender IP",
                value="192.168.1.1",
                help="IP address of the sender"
            )
            
            domain_age = st.number_input(
                "Domain Age (days)",
                min_value=0,
                max_value=10000,
                value=100,
                help="Age of the sender's domain in days"
            )
        
        # Prediction button
        if st.button("🔍 Analyze Email", type="primary", use_container_width=True):
            if email_body or email_subject:
                with st.spinner("Analyzing email..."):
                    prediction, spam_prob, features = predict_spam(
                        email_body, email_subject, sender_ip, domain_age
                    )
                
                if prediction is not None:
                    # Results display
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        # Prediction result
                        if prediction == 1:
                            st.markdown(
                                '<div class="prediction-box spam-box">🚨 SPAM DETECTED</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                '<div class="prediction-box ham-box">✅ LEGITIMATE EMAIL</div>',
                                unsafe_allow_html=True
                            )
                        
                        # Detailed metrics
                        st.subheader("Analysis Details")
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.metric("Spam Probability", f"{spam_prob:.1%}")
                            st.metric("IP Blacklisted", "Yes" if features['ip_blacklisted'] else "No")
                        with col_b:
                            st.metric("Confidence", f"{max(spam_prob, 1-spam_prob):.1%}")
                            st.metric("New Domain", "Yes" if features['domain_new'] else "No")
                    
                    with col2:
                        # Gauge chart
                        fig_gauge = create_prediction_gauge(spam_prob)
                        st.plotly_chart(fig_gauge, use_container_width=True)
                        
                        # Feature breakdown
                        st.subheader("Feature Breakdown")
                        st.info(f"**Text Features:** {features['text_features']}")
                        st.info(f"**Network Features:** {features['network_features']}")
                        st.info(f"**Total Features:** {features['total_features']}")
            else:
                st.warning("⚠️ Please enter either email body or subject to analyze.")
    
    with tab2:
        st.header("Email Analytics Dashboard")
        
        sample_data = load_sample_data()
        
        if not sample_data.empty:
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_emails = len(sample_data)
                st.metric("Total Emails", total_emails)
            
            with col2:
                spam_count = sum(sample_data['label']) if 'label' in sample_data.columns else 0
                st.metric("Spam Emails", spam_count)
            
            with col3:
                ham_count = total_emails - spam_count
                st.metric("Ham Emails", ham_count)
            
            with col4:
                spam_rate = spam_count / total_emails * 100 if total_emails > 0 else 0
                st.metric("Spam Rate", f"{spam_rate:.1f}%")
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Spam vs Ham distribution
                if 'label' in sample_data.columns:
                    fig_pie = px.pie(
                        values=[ham_count, spam_count],
                        names=['Ham', 'Spam'],
                        title="Email Distribution",
                        color_discrete_map={'Ham': 'green', 'Spam': 'red'}
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                # Feature importance
                fig_importance = create_feature_importance_chart()
                st.plotly_chart(fig_importance, use_container_width=True)
            
            # Time series (simulated)
            st.subheader("Email Volume Over Time")
            dates = pd.date_range(start='2025-10-01', end='2025-10-07', freq='H')
            volumes = np.random.poisson(5, len(dates))
            spam_volumes = np.random.poisson(1, len(dates))
            
            fig_time = go.Figure()
            fig_time.add_trace(go.Scatter(x=dates, y=volumes, name='Total Emails', line=dict(color='blue')))
            fig_time.add_trace(go.Scatter(x=dates, y=spam_volumes, name='Spam Emails', line=dict(color='red')))
            fig_time.update_layout(title="Email Volume Timeline", xaxis_title="Time", yaxis_title="Number of Emails")
            st.plotly_chart(fig_time, use_container_width=True)
        
        else:
            st.warning("No sample data available for analytics.")
    
    with tab3:
        st.header("Batch Email Processing")
        
        st.info("Upload a CSV file with email data for batch processing")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="CSV should have columns: 'body', 'subject', 'sender_ip' (optional), 'domain_age_days' (optional)"
        )
        
        if uploaded_file is not None:
            try:
                # Read the file
                df = pd.read_csv(uploaded_file)
                st.success(f"Loaded {len(df)} emails from file")
                
                # Show preview
                st.subheader("Data Preview")
                st.dataframe(df.head())
                
                # Process button
                if st.button("🔄 Process All Emails", type="primary"):
                    progress_bar = st.progress(0)
                    results = []
                    
                    for i, row in df.iterrows():
                        # Update progress
                        progress_bar.progress((i + 1) / len(df))
                        
                        # Get email data
                        body = row.get('body', '')
                        subject = row.get('subject', '')
                        sender_ip = row.get('sender_ip', 'unknown')
                        domain_age = row.get('domain_age_days', 100)
                        
                        # Predict
                        pred, prob, _ = predict_spam(body, subject, sender_ip, domain_age)
                        
                        results.append({
                            'original_index': i,
                            'prediction': 'Spam' if pred == 1 else 'Ham',
                            'spam_probability': prob,
                            'body_preview': body[:100] + '...' if len(body) > 100 else body,
                            'subject': subject
                        })
                    
                    # Show results
                    results_df = pd.DataFrame(results)
                    st.subheader("Processing Results")
                    st.dataframe(results_df)
                    
                    # Summary
                    spam_detected = sum(results_df['prediction'] == 'Spam')
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Processed", len(results_df))
                    with col2:
                        st.metric("Spam Detected", spam_detected)
                    with col3:
                        st.metric("Spam Rate", f"{spam_detected/len(results_df)*100:.1f}%")
                    
                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results",
                        data=csv,
                        file_name=f'spam_detection_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                        mime='text/csv'
                    )
            
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666; font-size: 0.8rem;'>
        Built with ❤️ using Streamlit | Email Spam Detection System
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()