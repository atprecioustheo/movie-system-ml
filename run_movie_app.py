#!/usr/bin/env python3
"""
Movie Recommendation System - Production Runner
"""

import os
import sys
import subprocess

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = ['flask', 'pandas', 'numpy', 'scikit-learn', 'joblib']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("Installing missing packages...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install'] + missing_packages)
        print("✅ Packages installed successfully!")

def check_data_files():
    """Check if required data files exist"""
    required_files = [
        'ml-latest-small/ratings.csv',
        'ml-latest-small/movies.csv'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing data files: {', '.join(missing_files)}")
        print("Please ensure MovieLens dataset is in the ml-latest-small folder")
        return False
    
    print("✅ All data files found!")
    return True

def main():
    """Main function to run the movie recommendation app"""
    print("🎬 Movie Recommendation System - Deployment")
    print("=" * 50)
    
    # Check dependencies
    print("📦 Checking dependencies...")
    check_dependencies()
    
    # Check data files
    print("📁 Checking data files...")
    if not check_data_files():
        return
    
    # Import and run the app
    print("🚀 Starting Movie Recommendation System...")
    try:
        from movie_recommender_app import app, load_and_train_model
        
        # Load model
        if load_and_train_model():
            print("✅ Model loaded successfully!")
            print("🌐 Web server starting at http://localhost:5000")
            print("📊 Access the recommendation system in your browser")
            print("⏹️  Press Ctrl+C to stop the server")
            print("-" * 50)
            
            # Run the Flask app
            app.run(host='0.0.0.0', port=5000, debug=False)
        else:
            print("❌ Failed to load model")
            
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()