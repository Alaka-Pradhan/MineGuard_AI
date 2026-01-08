from flask import Flask, request, jsonify, render_template, send_from_directory, url_for
from flask_cors import CORS
import os
import json
from datetime import datetime, timezone
from model import RockfallRiskModel
from config import Config
import logging
from pathlib import Path

# Import ALERT_THRESHOLDS from config
ALERT_THRESHOLDS = {
    'high_risk': 0.7,      # Probability >= 0.7 is high risk
    'medium_risk': 0.4,    # 0.4 <= Probability < 0.7 is medium risk
    'low_risk': 0.0        # Probability < 0.4 is low risk
}
import pandas as pd

# Initialize Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')
app.config.from_object(Config)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Ensure the upload directory exists
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global variables
model = None
history = []
MAX_HISTORY = 1000  # Maximum number of predictions to keep in history

# Load the model
print("Loading model...")
try:
    model = RockfallRiskModel.load_model()
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {str(e)}")
    print("Please train the model first by running 'python model.py'")

@app.route('/')
def index():
    """Render the main dashboard"""
    return render_template('index.html', title='MineGuard AI Dashboard')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make a prediction using the model"""
    """API endpoint for making predictions"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please train the model first.'
        }), 500
    
    try:
        # Get input data
        if not request.is_json:
            return jsonify({'error': 'Request must be JSON'}), 400
            
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
            
        # Required fields with their default values
        required_fields = {
            'Rainfall_mm_last_24h': 0.0,
            'Vibration_mm_s': 0.0,
            'Vibration_g': 0.0,
            'Slope_before_deg': 0.0,
            'Slope_after_deg': 0.0,
            'Crack_length_before_m': 0.0,
            'Crack_length_after_m': 0.0,
            'Crack_width_before_cm': 0.0,
            'Crack_width_after_cm': 0.0,
            'Groundwater_level_m': 0.0,
            'Temperature_C': 0.0,
            'Humidity_%': 0.0,
            'Wind_speed_m_s': 0.0,
            'Rainfall_Category': 'Light',
            'Blasting_activity': 'No',
            'Weather_conditions': 'Clear',
            'Rock_type': 'sandstone',
            'Latitude': 21.2514,  # Default to Chhattisgarh coordinates
            'Longitude': 81.6296  # Default to Chhattisgarh coordinates
        }
        
        # Use the exact feature order from the trained model
        expected_features = [
            'Latitude', 'Longitude', 'Rainfall_mm_last_24h', 'Rainfall_Category',
            'Vibration_mm_s', 'Vibration_g', 'Slope_before_deg', 'Slope_after_deg',
            'Crack_length_before_m', 'Crack_length_after_m', 'Crack_width_before_cm',
            'Crack_width_after_cm', 'Groundwater_level_m', 'Blasting_activity',
            'Temperature_C', 'Humidity_%', 'Wind_speed_m_s', 'Weather_conditions', 'Rock_type'
        ]
        
        # Define numerical features for type checking
        NUMERICAL_FEATURES = [
            'Latitude', 'Longitude', 'Rainfall_mm_last_24h', 'Vibration_mm_s', 'Vibration_g',
            'Slope_before_deg', 'Slope_after_deg', 'Crack_length_before_m', 'Crack_length_after_m',
            'Crack_width_before_cm', 'Crack_width_after_cm', 'Groundwater_level_m',
            'Temperature_C', 'Humidity_%', 'Wind_speed_m_s'
        ]
        
        # Log expected features for debugging
        print(f"\n=== Expected Features in Order ===")
        for i, feat in enumerate(expected_features, 1):
            print(f"{i}. {feat}")
        
        # Validate and prepare input features in the correct order
        input_features = {}
        missing_fields = []
        
        for field in expected_features:
            value = data.get(field, None)
            
            # If not in request, try to get default value
            if value is None:
                value = required_fields.get(field, None)
                
            if value is None:
                missing_fields.append(field)
                continue
                
            # Convert numeric fields to float if they're not already
            if field in NUMERICAL_FEATURES:
                try:
                    value = float(value)
                except (ValueError, TypeError) as e:
                    print(f"Error converting {field} to float: {e}")
                    return jsonify({
                        'error': f'Invalid value for {field}: expected a number, got {value}'
                    }), 400
            
            input_features[field] = value
        
        # Check for any missing fields
        if missing_fields:
            print(f"\nWARNING: Missing values for fields: {', '.join(missing_fields)}")
            return jsonify({
                'error': f'Missing required fields: {', '.join(missing_fields)}',
                'missing_fields': missing_fields
            }), 400
        
        # Add timestamp separately (not for model processing)
        timestamp = datetime.now(timezone.utc).isoformat()
        
        # Log input features for debugging
        print("\n=== Input Features ===")
        for key, value in input_features.items():
            print(f"{key}: {value} (type: {type(value)})")
            
        # Check for missing or None values
        missing = [k for k, v in input_features.items() if v is None]
        if missing:
            print(f"\nWARNING: Missing or None values for: {', '.join(missing)}")
            
        # Log the keys being sent to the model
        print(f"\nKeys being sent to model: {list(input_features.keys())}")
            
        # Make prediction
        prediction = model.predict(input_features)[0]
        print(f"\nRaw prediction: {prediction}")
        
        # Get probability if available, otherwise use prediction as probability
        try:
            proba = model.predict_proba(input_features)
            print(f"Raw probabilities: {proba}")
            probability = proba[0][1]  # Probability of class 1 (rockfall)
            print(f"Rockfall probability: {probability:.4f}")
            
            # Adjusted thresholds for testing - make high-risk more likely
            print(f"Raw probability: {probability:.4f}")
            if probability >= 0.3:  # Lowered high risk threshold for testing
                risk_level = 'high'
            elif probability >= 0.1:  # Lowered medium risk threshold
                risk_level = 'medium'
            else:
                risk_level = 'low'
            alert_level = risk_level
        except (AttributeError, IndexError) as e:
            print(f"Error getting probabilities: {str(e)}")
            # If predict_proba is not available, use the prediction
            probability = float(prediction)  # 0.0 or 1.0
            risk_level = 'high' if prediction == 1 else 'low'
            alert_level = risk_level
            
        print(f"Final prediction: {prediction}, Probability: {probability:.4f}, Risk Level: {risk_level}")
        
        # Prepare response
        result = {
            'prediction': int(prediction),
            'probability': float(probability),
            'risk_level': risk_level,
            'alert_level': alert_level,
            'timestamp': timestamp,
            'features': input_features
        }
        
        # Add feature importance if available
        if hasattr(model, 'feature_importances_'):
            result['feature_importance'] = dict(zip(
                model.feature_names_in_,
                model.feature_importances_.tolist()
            ))
        
        # Store in history (for demo purposes)
        history_entry = {
            'id': len(history) + 1,
            'timestamp': timestamp,
            'location': f"{data.get('mine_name', 'Unknown')} ({data.get('latitude')}, {data.get('longitude')})",
            'risk_level': risk_level,
            'probability': float(probability),
            'alert_level': alert_level,
            'factors': result.get('feature_importance', {})
        }
        
        history.append(history_entry)
        
        # Keep only the most recent predictions
        if len(history) > MAX_HISTORY:
            history.pop(0)
            
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 400

@app.route('/api/history')
def get_history():
    """API endpoint for getting prediction history"""
    try:
        limit = min(int(request.args.get('limit', 10)), 100)  # Default to 10, max 100
        # For demo purposes, return the most recent predictions
        recent_history = history[-limit:][::-1]  # Most recent first
        return jsonify(recent_history)
    except Exception as e:
        app.logger.error(f"Error getting history: {str(e)}")
        return jsonify({'error': 'Failed to retrieve prediction history'}), 500

@app.route('/api/stats')
def get_stats():
    """API endpoint for getting prediction statistics"""
    try:
        if not history:
            return jsonify({
                'total_predictions': 0,
                'risk_percentage': 0,
                'alert_levels': {
                    'low': 0,
                    'medium': 0,
                    'high': 0
                },
                'recent_alerts': []
            })
        
        # Calculate basic statistics
        total = len(history)
        high_risk = sum(1 for h in history if h['alert_level'] == 'high')
        medium_risk = sum(1 for h in history if h['alert_level'] == 'medium')
        low_risk = sum(1 for h in history if h['alert_level'] == 'low')
        
        # Get recent alerts (last 5 high/medium risk events)
        recent_alerts = [
            h for h in history 
            if h['alert_level'] in ['high', 'medium']
        ][-5:][::-1]  # Most recent first
        
        return jsonify({
            'total_predictions': total,
            'risk_percentage': round(((high_risk + medium_risk) / total) * 100, 1) if total > 0 else 0,
            'alert_levels': {
                'low': low_risk,
                'medium': medium_risk,
                'high': high_risk
            },
            'recent_alerts': recent_alerts
        })
    except Exception as e:
        app.logger.error(f"Error getting stats: {str(e)}")
        return jsonify({'error': f'Failed to retrieve statistics: {str(e)}'}), 500

@app.route('/api/features', methods=['GET'])
def get_features():
    """API endpoint for getting feature information"""
    features = {
        'numerical': [
            'Rainfall_mm_last_24h', 'Vibration_mm_s', 'Vibration_g',
            'Slope_before_deg', 'Slope_after_deg', 'Crack_length_before_m',
            'Crack_length_after_m', 'Crack_width_before_cm', 'Crack_width_after_cm',
            'Groundwater_level_m', 'Temperature_C', 'Humidity_%', 'Wind_speed_m_s'
        ],
        'categorical': [
            'Rainfall_Category', 'Blasting_activity', 'Weather_conditions', 'Rock_type'
        ]
    }
    return jsonify(features)

@app.route('/api/model_info', methods=['GET'])
def get_model_info():
    """API endpoint for getting model information"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded.'
        }), 404
    
    try:
        # Get feature importances if available
        feature_importances = {}
        if hasattr(model.model, 'feature_importances_'):
            feature_importances = dict(zip(
                FEATURES['numerical'] + FEATURES['categorical'],
                model.model.feature_importances_
            ))
        
        return jsonify({
            'model_type': model.model.__class__.__name__,
            'n_estimators': model.model.n_estimators if hasattr(model.model, 'n_estimators') else None,
            'feature_importances': feature_importances,
            'last_updated': datetime.fromtimestamp(os.path.getmtime(Config.model_path)).isoformat() 
                           if os.path.exists(Config.model_path) else None
        })
    
    except Exception as e:
        return jsonify({
            'error': f'Failed to get model info: {str(e)}'
        }), 500

# Serve static files
@app.route('/static/<path:path>')
def serve_static(path):
    return send_from_directory('static', path)

# Error handlers
@app.errorhandler(404)
def not_found_error(error):
    return render_template('error.html', error=error), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', error=error), 500

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('static', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('uploads', exist_ok=True)
    
    # Create static subdirectories if they don't exist
    static_dirs = ['css', 'js', 'img']
    for dir_name in static_dirs:
        dir_path = os.path.join('static', dir_name)
        os.makedirs(dir_path, exist_ok=True)
    
    # Start the Flask application
    app.run(debug=True, host='0.0.0.0', port=5000)
