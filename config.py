import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).parent.absolute()

# Data paths
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'
UPLOAD_DIR = BASE_DIR / 'uploads'
LOGS_DIR = BASE_DIR / 'logs'

# Create directories if they don't exist
for directory in [DATA_DIR, MODEL_DIR, UPLOAD_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True, parents=True)

# Model configuration
MODEL_CONFIG = {
    'model_path': str(MODEL_DIR / 'rockfall_risk_model.joblib'),
    'preprocessor_path': str(MODEL_DIR / 'preprocessor.joblib'),
    'random_state': 42,
    'test_size': 0.2,
    'n_estimators': 200,
    'max_depth': None,  # Let the model decide
    'class_weight': 'balanced',
    'n_jobs': -1  # Use all available cores
}

# Feature configuration
NUMERICAL_FEATURES = [
    'Rainfall_mm_last_24h', 'Vibration_mm_s', 'Vibration_g',
    'Slope_before_deg', 'Slope_after_deg', 'Crack_length_before_m',
    'Crack_length_after_m', 'Crack_width_before_cm', 'Crack_width_after_cm',
    'Groundwater_level_m', 'Temperature_C', 'Humidity_%', 'Wind_speed_m_s',
    'Latitude', 'Longitude'
]

CATEGORICAL_FEATURES = [
    'Rainfall_Category', 'Blasting_activity', 'Weather_conditions', 'Rock_type'
]

TARGET_COLUMN = 'Rockfall_occurred'

# Feature engineering parameters
FEATURE_ENGINEERING = {
    'create_interactions': True,
    'polynomial_degree': 2,
    'interaction_pairs': [
        ('Slope_before_deg', 'Rainfall_mm_last_24h'),
        ('Crack_length_before_m', 'Crack_width_before_cm'),
        ('Slope_before_deg', 'Crack_length_before_m')
    ]
}

# Alert thresholds
ALERT_THRESHOLDS = {
    'high_risk': 0.7,      # Probability >= 0.7 is high risk
    'medium_risk': 0.4,    # 0.4 <= Probability < 0.7 is medium risk
    'low_risk': 0.0        # Probability < 0.4 is low risk
}

# API configuration
class Config:
    # Security
    DEBUG = os.getenv('FLASK_DEBUG', 'False').lower() in ('true', '1', 't')
    SECRET_KEY = os.getenv('SECRET_KEY', secrets.token_hex(32))
    
    # File uploads
    UPLOAD_FOLDER = str(UPLOAD_DIR)
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max upload size
    
    # Database (if using SQLAlchemy in the future)
    SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL', f'sqlite:///{BASE_DIR}/app.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = str(LOGS_DIR / 'app.log')
    
    # API settings
    API_PREFIX = '/api/v1'
    JSON_SORT_KEYS = False
    
    # CORS settings
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', '*').split(',')
    
    # Cache settings
    CACHE_TYPE = 'simple'
    CACHE_DEFAULT_TIMEOUT = 300  # 5 minutes
    
    # Rate limiting
    RATELIMIT_DEFAULT = '200 per day;50 per hour'
    
    # Model settings
    MODEL_UPDATE_INTERVAL = 3600  # Check for model updates every hour (in seconds)
    
    # Email notifications (if implemented)
    MAIL_SERVER = os.getenv('MAIL_SERVER')
    MAIL_PORT = int(os.getenv('MAIL_PORT', 587))
    MAIL_USE_TLS = os.getenv('MAIL_USE_TLS', 'True').lower() in ('true', '1', 't')
    MAIL_USERNAME = os.getenv('MAIL_USERNAME')
    MAIL_PASSWORD = os.getenv('MAIL_PASSWORD')
    MAIL_DEFAULT_SENDER = os.getenv('MAIL_DEFAULT_SENDER', 'noreply@rockfall-prediction.com')
    
    # Performance
    JSONIFY_PRETTYPRINT_REGULAR = DEBUG
    
    # Security headers
    SESSION_COOKIE_SECURE = not DEBUG
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    
    @staticmethod
    def init_app(app):
        pass
