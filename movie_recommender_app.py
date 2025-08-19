from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.model_selection import train_test_split
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

class MovieRecommenderSVD:
    def __init__(self, n_components=50, random_state=42):
        self.n_components = n_components
        self.model = TruncatedSVD(n_components=n_components, random_state=random_state)
        self.user_features = None
        self.item_features = None
        self.mean_rating = None
        
    def fit(self, user_item_matrix):
        self.mean_rating = user_item_matrix.mean().mean()
        centered_matrix = user_item_matrix - self.mean_rating
        self.user_features = self.model.fit_transform(centered_matrix)
        self.item_features = self.model.components_
        return self
    
    def predict(self, user_item_matrix):
        return np.dot(self.user_features, self.item_features) + self.mean_rating
    
    def recommend_movies(self, user_id, user_item_matrix, movies_df, n_recommendations=10):
        if user_id not in user_item_matrix.index:
            return []
        
        user_idx = list(user_item_matrix.index).index(user_id)
        predicted_ratings = self.predict(user_item_matrix)[user_idx]
        user_ratings = user_item_matrix.loc[user_id]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        movie_predictions = []
        for movie_id in unrated_movies:
            if movie_id in user_item_matrix.columns:
                movie_idx = list(user_item_matrix.columns).index(movie_id)
                pred_rating = predicted_ratings[movie_idx]
                movie_predictions.append((movie_id, pred_rating))
        
        movie_predictions.sort(key=lambda x: x[1], reverse=True)
        top_movies = movie_predictions[:n_recommendations]
        
        recommendations = []
        for movie_id, pred_rating in top_movies:
            movie_info = movies_df[movies_df['movieId'] == movie_id]
            if len(movie_info) > 0:
                title = movie_info['title'].iloc[0]
                genres = movie_info['genres'].iloc[0] if 'genres' in movie_info.columns else 'Unknown'
                recommendations.append({
                    'title': title,
                    'predicted_rating': round(pred_rating, 2),
                    'genres': genres
                })
        
        return recommendations

# Global variables
model = None
user_item_matrix = None
movies_df = None
ratings_df = None

def load_and_train_model():
    """Load data and train the recommendation model"""
    global model, user_item_matrix, movies_df, ratings_df
    
    try:
        # Load data
        ratings_df = pd.read_csv('ml-latest-small/ratings.csv')
        movies_df = pd.read_csv('ml-latest-small/movies.csv')
        
        # Filter data
        min_ratings = 10
        user_counts = ratings_df['userId'].value_counts()
        active_users = user_counts[user_counts >= min_ratings].index
        ratings_filtered = ratings_df[ratings_df['userId'].isin(active_users)]
        
        movie_counts = ratings_filtered['movieId'].value_counts()
        popular_movies = movie_counts[movie_counts >= min_ratings].index
        ratings_filtered = ratings_filtered[ratings_filtered['movieId'].isin(popular_movies)]
        
        # Create user-item matrix
        user_item_matrix = ratings_filtered.pivot_table(
            index='userId', 
            columns='movieId', 
            values='rating'
        ).fillna(0)
        
        # Train model
        model = MovieRecommenderSVD(n_components=50)
        model.fit(user_item_matrix)
        
        logger.info(f"Model trained successfully!")
        logger.info(f"Users: {len(user_item_matrix.index)}")
        logger.info(f"Movies: {len(user_item_matrix.columns)}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error loading/training model: {e}")
        return False

# HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Movie Recommendation System</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }
        .container { max-width: 1200px; margin: 0 auto; padding: 20px; }
        .header { text-align: center; color: white; margin-bottom: 30px; }
        .header h1 { font-size: 2.5em; margin-bottom: 10px; }
        .card { background: white; border-radius: 15px; padding: 30px; margin-bottom: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.2); }
        .form-group { margin-bottom: 20px; }
        label { display: block; margin-bottom: 8px; font-weight: 600; color: #333; }
        input, select { width: 100%; padding: 12px; border: 2px solid #ddd; border-radius: 8px; font-size: 16px; }
        input:focus, select:focus { outline: none; border-color: #667eea; }
        .btn { background: linear-gradient(45deg, #667eea, #764ba2); color: white; padding: 12px 30px; border: none; border-radius: 8px; cursor: pointer; font-size: 16px; font-weight: 600; transition: transform 0.2s; }
        .btn:hover { transform: translateY(-2px); }
        .recommendations { margin-top: 30px; }
        .movie-item { background: #f8f9fa; padding: 15px; margin-bottom: 10px; border-radius: 8px; border-left: 4px solid #667eea; }
        .movie-title { font-weight: 600; color: #333; margin-bottom: 5px; }
        .movie-details { color: #666; font-size: 14px; }
        .rating { background: #667eea; color: white; padding: 4px 8px; border-radius: 4px; font-size: 12px; }
        .loading { text-align: center; color: #667eea; margin: 20px 0; }
        .error { background: #f8d7da; color: #721c24; padding: 15px; border-radius: 8px; margin: 10px 0; }
        .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 30px; }
        .stat-card { background: rgba(255,255,255,0.1); color: white; padding: 20px; border-radius: 10px; text-align: center; }
        .stat-number { font-size: 2em; font-weight: bold; }
        .stat-label { font-size: 0.9em; opacity: 0.8; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎬 Movie Recommendation System</h1>
            <p>Discover your next favorite movie with AI-powered recommendations</p>
        </div>
        
        <div class="stats">
            <div class="stat-card">
                <div class="stat-number" id="totalUsers">-</div>
                <div class="stat-label">Active Users</div>
            </div>
            <div class="stat-card">
                <div class="stat-number" id="totalMovies">-</div>
                <div class="stat-label">Movies Available</div>
            </div>
            <div class="stat-card">
                <div class="stat-number" id="totalRatings">-</div>
                <div class="stat-label">Total Ratings</div>
            </div>
        </div>
        
        <div class="card">
            <h2>Get Personalized Recommendations</h2>
            <form id="recommendForm">
                <div class="form-group">
                    <label for="userId">Select User ID:</label>
                    <select id="userId" name="userId" required>
                        <option value="">Choose a user...</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="numRecommendations">Number of Recommendations:</label>
                    <select id="numRecommendations" name="numRecommendations">
                        <option value="5">5 movies</option>
                        <option value="10" selected>10 movies</option>
                        <option value="15">15 movies</option>
                        <option value="20">20 movies</option>
                    </select>
                </div>
                <button type="submit" class="btn">Get Recommendations</button>
            </form>
            
            <div id="loading" class="loading" style="display: none;">
                <p>🔄 Generating recommendations...</p>
            </div>
            
            <div id="error" class="error" style="display: none;"></div>
            
            <div id="recommendations" class="recommendations"></div>
        </div>
    </div>

    <script>
        // Load initial data
        fetch('/api/stats')
            .then(response => response.json())
            .then(data => {
                document.getElementById('totalUsers').textContent = data.users;
                document.getElementById('totalMovies').textContent = data.movies;
                document.getElementById('totalRatings').textContent = data.ratings;
            });

        // Load user options
        fetch('/api/users')
            .then(response => response.json())
            .then(data => {
                const select = document.getElementById('userId');
                data.users.slice(0, 50).forEach(userId => {
                    const option = document.createElement('option');
                    option.value = userId;
                    option.textContent = `User ${userId}`;
                    select.appendChild(option);
                });
            });

        // Handle form submission
        document.getElementById('recommendForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const userId = document.getElementById('userId').value;
            const numRecommendations = document.getElementById('numRecommendations').value;
            
            if (!userId) {
                showError('Please select a user ID');
                return;
            }
            
            showLoading(true);
            hideError();
            
            try {
                const response = await fetch('/api/recommend', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        user_id: parseInt(userId),
                        num_recommendations: parseInt(numRecommendations)
                    })
                });
                
                const data = await response.json();
                
                if (data.error) {
                    showError(data.error);
                } else {
                    displayRecommendations(data.recommendations, userId);
                }
            } catch (error) {
                showError('Failed to get recommendations. Please try again.');
            } finally {
                showLoading(false);
            }
        });

        function displayRecommendations(recommendations, userId) {
            const container = document.getElementById('recommendations');
            
            if (recommendations.length === 0) {
                container.innerHTML = '<p>No recommendations found for this user.</p>';
                return;
            }
            
            let html = `<h3>Recommendations for User ${userId}</h3>`;
            recommendations.forEach((movie, index) => {
                html += `
                    <div class="movie-item">
                        <div class="movie-title">${index + 1}. ${movie.title}</div>
                        <div class="movie-details">
                            <span class="rating">⭐ ${movie.predicted_rating}</span>
                            <span style="margin-left: 10px;">📁 ${movie.genres}</span>
                        </div>
                    </div>
                `;
            });
            
            container.innerHTML = html;
        }

        function showLoading(show) {
            document.getElementById('loading').style.display = show ? 'block' : 'none';
        }

        function showError(message) {
            const errorDiv = document.getElementById('error');
            errorDiv.textContent = message;
            errorDiv.style.display = 'block';
        }

        function hideError() {
            document.getElementById('error').style.display = 'none';
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/stats')
def get_stats():
    """Get system statistics"""
    if user_item_matrix is None or ratings_df is None:
        return jsonify({'error': 'Model not loaded'})
    
    return jsonify({
        'users': len(user_item_matrix.index),
        'movies': len(user_item_matrix.columns),
        'ratings': len(ratings_df)
    })

@app.route('/api/users')
def get_users():
    """Get list of available users"""
    if user_item_matrix is None:
        return jsonify({'error': 'Model not loaded'})
    
    return jsonify({
        'users': list(user_item_matrix.index)
    })

@app.route('/api/recommend', methods=['POST'])
def recommend():
    """Get movie recommendations for a user"""
    if model is None or user_item_matrix is None or movies_df is None:
        return jsonify({'error': 'Model not loaded'})
    
    data = request.json
    user_id = data.get('user_id')
    num_recommendations = data.get('num_recommendations', 10)
    
    if not user_id:
        return jsonify({'error': 'User ID is required'})
    
    try:
        recommendations = model.recommend_movies(
            user_id, 
            user_item_matrix, 
            movies_df, 
            n_recommendations=num_recommendations
        )
        
        return jsonify({
            'user_id': user_id,
            'recommendations': recommendations
        })
        
    except Exception as e:
        logger.error(f"Error generating recommendations: {e}")
        return jsonify({'error': 'Failed to generate recommendations'})

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'data_loaded': user_item_matrix is not None
    })

if __name__ == '__main__':
    print("🚀 Starting Movie Recommendation System...")
    
    # Load and train model
    if load_and_train_model():
        print("✅ Model loaded successfully!")
        print("🌐 Starting web server...")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("❌ Failed to load model. Please check your data files.")