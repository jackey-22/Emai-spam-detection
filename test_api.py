#!/usr/bin/env python3
"""Test script for the spam detection API."""

import requests
import json

def test_api():
    """Test the spam detection API with sample data."""
    base_url = "http://127.0.0.1:5000"
    
    # Test health check
    print("Testing health check...")
    try:
        response = requests.get(f"{base_url}/")
        print(f"Health check response: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Health check failed: {e}")
        return
    
    # Test spam prediction
    print("\nTesting spam prediction...")
    
    # Test case 1: Spam-like email
    spam_email = {
        "body": "free money offer click now urgent",
        "subject": "amazing deal",
        "sender_ip": "blacklist_ip",
        "domain_age_days": 5
    }
    
    try:
        response = requests.post(f"{base_url}/predict", 
                                headers={"Content-Type": "application/json"},
                                json=spam_email)
        print(f"Spam test response: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Spam test failed: {e}")
    
    # Test case 2: Ham-like email
    ham_email = {
        "body": "meeting tomorrow office",
        "subject": "schedule update",
        "sender_ip": "192.168.1.1",
        "domain_age_days": 300
    }
    
    try:
        response = requests.post(f"{base_url}/predict", 
                                headers={"Content-Type": "application/json"},
                                json=ham_email)
        print(f"Ham test response: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Ham test failed: {e}")

if __name__ == "__main__":
    test_api()