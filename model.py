import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from collections import Counter
import joblib
import os
from config import MODEL_CONFIG, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN

# Combine numerical and categorical features
FEATURES = {
    'numerical': NUMERICAL_FEATURES,
    'categorical': CATEGORICAL_FEATURES,
    'target': TARGET_COLUMN
}
from data_processing import RockfallDataProcessor

def load_dataset(file_path):
    """
    Load and prepare the dataset from a file
    
    Args:
        file_path (str): Path to the dataset file
        
    Returns:
        pandas.DataFrame: Loaded dataset or None if loading fails
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")
            
        # Try to detect file type by extension
        _, file_extension = os.path.splitext(file_path)
        file_extension = file_extension.lower()
        
        if file_extension == '.csv':
            data = pd.read_csv(file_path)
        elif file_extension in ['.xls', '.xlsx']:
            data = pd.read_excel(file_path)
        elif file_extension == '.json':
            data = pd.read_json(file_path)
        else:
            # Try CSV first, then try other formats
            try:
                data = pd.read_csv(file_path)
            except:
                try:
                    data = pd.read_excel(file_path)
                except:
                    data = pd.read_json(file_path)
        
        print(f"Dataset loaded successfully with {len(data)} records and {len(data.columns)} columns")
        print("Available columns:", list(data.columns))
        return data
        
    except Exception as e:
        print(f"Error loading dataset from {file_path}")
        print(f"Error details: {str(e)}")
        print(f"Current working directory: {os.getcwd()}")
        print(f"Files in directory: {os.listdir(os.path.dirname(file_path) or '.')}")
        return None

class RockfallRiskModel:
    def __init__(self):
        self.model = None
        self.processor = RockfallDataProcessor()
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the machine learning model with class weights"""
        # The class weights will be calculated based on the training data distribution
        self.model = RandomForestClassifier(
            n_estimators=MODEL_CONFIG['n_estimators'],
            max_depth=MODEL_CONFIG['max_depth'],
            random_state=MODEL_CONFIG['random_state'],
            class_weight='balanced',  # Automatically adjust weights inversely proportional to class frequencies
            n_jobs=-1
        )
        
        # Initialize SMOTE for handling class imbalance
        self.smote = SMOTE(
            sampling_strategy='auto',
            random_state=MODEL_CONFIG['random_state'],
            k_neighbors=5
        )
        # Update features based on the actual dataset
        self.numerical_features = [
            'Rainfall_mm_last_24h', 'Vibration_mm_s', 'Vibration_g',
            'Slope_before_deg', 'Slope_after_deg', 'Crack_length_before_m',
            'Crack_length_after_m', 'Crack_width_before_cm', 'Crack_width_after_cm',
            'Groundwater_level_m', 'Temperature_C', 'Humidity_%', 'Wind_speed_m_s',
            'Latitude', 'Longitude'
        ]
        self.categorical_features = [
            'Rainfall_Category', 'Blasting_activity', 'Weather_conditions', 'Rock_type'
        ]
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Train the model on the provided data with SMOTE and class weights
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target variable
            test_size (float): Proportion of data to use for testing
            random_state (int): Random seed for reproducibility
            
        Returns:
            dict: Training metrics
        """
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print("\nClass distribution before SMOTE:", Counter(y_train))
        
        # Preprocess the training data
        X_train_processed = self.processor.preprocess_data(X_train, fit=True)
        
        # Apply SMOTE to the training data
        print("Applying SMOTE...")
        X_train_resampled, y_train_resampled = self.smote.fit_resample(X_train_processed, y_train)
        print("Class distribution after SMOTE:", Counter(y_train_resampled))
        
        # Train the model on the resampled data
        print("Training model...")
        self.model.fit(X_train_resampled, y_train_resampled)
        
        # Evaluate on test set
        X_test_processed = self.processor.preprocess_data(X_test)
        y_pred = self.model.predict(X_test_processed)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        conf_matrix = confusion_matrix(y_test, y_pred).tolist()
        
        metrics = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': conf_matrix,
            'feature_importances': dict(zip(
                FEATURES['numerical'] + FEATURES['categorical'],
                self.model.feature_importances_
            ))
        }
        
        return metrics
    
    def predict(self, X, return_probability=False):
        """
        Make predictions on new data
        
        Args:
            X (DataFrame or dict): Input features as a DataFrame or dictionary
            
        Returns:
            array: Predicted class labels (0 or 1)
        """
        # Convert dict to DataFrame if needed
        if isinstance(X, dict):
            X = pd.DataFrame([X])
            
        # Preprocess the input data
        X_processed = self.processor.preprocess_data(X, fit=False)
        
        # Make predictions
        return self.model.predict(X_processed)
        
    def predict_proba(self, X):
        """
        Predict class probabilities for X.
        
        Args:
            X (DataFrame or dict): Input features as a DataFrame or dictionary
            
        Returns:
            array: Array of shape (n_samples, n_classes) with class probabilities
        """
        # Convert dict to DataFrame if needed
        if isinstance(X, dict):
            X = pd.DataFrame([X])
            
        # Preprocess the input data
        X_processed = self.processor.preprocess_data(X, fit=False)
        
        # Predict probabilities
        return self.model.predict_proba(X_processed)
    
    def save_model(self, model_path=None):
        """Save the model and preprocessor to disk"""
        if model_path is None:
            model_path = MODEL_CONFIG['model_path']
            
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save both model and preprocessor in a single file
        model_data = {
            'model': self.model,
            'processor': self.processor
        }
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path='models/rockfall_risk_model.joblib'):
        """
        Load a trained model from disk
        
        Args:
            model_path (str): Path to the saved model
            
        Returns:
            RockfallRiskModel: Loaded model instance
        """
        if not os.path.exists(model_path):
            # If model file doesn't exist, create a new model and train it
            print(f"Model file not found at {model_path}. Creating a new model...")
            model = cls()
            
            # Load the dataset
            DATA_FILE = 'chhattisgarh_rockfall_extended.csv'
            TARGET_COLUMN = 'Rockfall_occurred'
            
            print(f"Loading dataset from {DATA_FILE}...")
            X, y = load_custom_data(DATA_FILE, TARGET_COLUMN)
            
            if X is not None and y is not None:
                # Train the model
                print("Training the model...")
                model.train(X, y)
                
                # Save the trained model
                os.makedirs('models', exist_ok=True)
                model.save_model(model_path)
                print(f"Model trained and saved to {model_path}")
            else:
                print("Failed to load dataset. Using untrained model.")
            
            return model
        else:
            try:
                # Load the existing model
                print(f"Loading model from {model_path}...")
                model_data = joblib.load(model_path)
                
                if isinstance(model_data, dict) and 'model' in model_data and 'processor' in model_data:
                    model = cls()
                    model.model = model_data['model']
                    model.processor = model_data['processor']
                    
                    # Set feature names for scikit-learn compatibility
                    if hasattr(model.model, 'feature_names_in_'):
                        model.feature_names_in_ = model.processor.get_feature_names_out()
                    
                    print("Model loaded successfully!")
                    return model
                else:
                    print("Invalid model file format. Creating a new model...")
                    return cls()
                    
            except Exception as e:
                print(f"Error loading model: {str(e)}")
                print("Creating a new model...")
                return cls()

def generate_sample_data(n_samples=1000):
    """Generate sample data for demonstration purposes"""
    np.random.seed(42)
    
    # Generate numerical features
    data = {
        'rainfall': np.random.uniform(0, 50, n_samples),
        'vibration': np.random.uniform(0, 10, n_samples),
        'slope_tilt': np.random.uniform(0, 30, n_samples),
        'bench_height': np.random.uniform(5, 30, n_samples),
        'crack_length': np.random.uniform(0, 10, n_samples),
        'crack_width': np.random.uniform(0, 2, n_samples),
        'crack_depth': np.random.uniform(0, 5, n_samples),
        'rock_type': np.random.choice(['sandstone', 'limestone', 'shale', 'granite'], n_samples),
        'weather_condition': np.random.choice(['sunny', 'rainy', 'cloudy', 'stormy'], n_samples),
        'time_of_day': np.random.choice(['day', 'night'], n_samples)
    }
    
    # Create a DataFrame
    df = pd.DataFrame(data)
    
    # Generate target variable (risk level) based on some rules
    risk_factors = (
        (df['rainfall'] > 30) |
        (df['vibration'] > 7) |
        (df['slope_tilt'] > 20) |
        (df['crack_length'] > 5) |
        (df['crack_width'] > 1) |
        (df['crack_depth'] > 2)
    )
    
    # Add some noise
    noise = np.random.random(n_samples) > 0.9
    df['risk_level'] = (risk_factors | noise).astype(int)
    
    return df

def load_custom_data(file_path, target_column, file_type='csv'):
    """
    Load custom dataset from file
    
    Args:
        file_path (str): Path to the data file
        target_column (str): Name of the target column
        file_type (str): Type of file ('csv', 'excel', 'json')
        
    Returns:
        tuple: (X, y) where X is the feature DataFrame and y is the target Series
    """
    try:
        if file_type == 'csv':
            data = pd.read_csv(file_path)
        elif file_type == 'excel':
            data = pd.read_excel(file_path)
        elif file_type == 'json':
            data = pd.read_json(file_path)
        else:
            raise ValueError("Unsupported file type. Use 'csv', 'excel', or 'json'.")
        
        # Separate features and target
        if target_column not in data.columns:
            raise ValueError(f"Target column '{target_column}' not found in the dataset")
            
        X = data.drop(columns=[target_column])
        y = data[target_column]
        
        return X, y
        
    except Exception as e:
        print(f"Error loading dataset from {file_path}")
        print(f"Error details: {str(e)}")
        print(f"Current working directory: {os.getcwd()}")
        print(f"Files in directory: {os.listdir(os.path.dirname(file_path) or '.')}")
        return None

if __name__ == "__main__":
    try:
        # Configuration for the actual dataset
        import os
        
        # Define the data file path relative to the script location
        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        DATA_FILE = os.path.join(SCRIPT_DIR, 'chhattisgarh_rockfall_combined.csv')
        TARGET_COLUMN = 'Rockfall_occurred'  # Make sure this matches your actual target column name
        
        # Load and preprocess the dataset
        print(f"Loading dataset from {DATA_FILE}...")
        data = load_dataset(DATA_FILE)
        
        if data is None or data.empty:
            print("Failed to load dataset. Please check the file path and try again.")
            exit(1)
            
        # Verify the target column exists
        if TARGET_COLUMN not in data.columns:
            print(f"Error: Target column '{TARGET_COLUMN}' not found in the dataset.")
            print("Available columns:", list(data.columns))
            print("Please update the TARGET_COLUMN variable to match one of the available columns.")
            exit(1)
            
        # Separate features and target
        X = data.drop(columns=[TARGET_COLUMN, 'ML_Label', 'Predicted_risk_score_0_1', 'Mine_Name', 'Timestamp', 'Instrumentation_ID'])
        y = data[TARGET_COLUMN]
        
        print(f"\nDataset loaded successfully!")
        print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
        
        # Initialize and train the model
        print("\nInitializing model...")
        model = RockfallRiskModel()
        
        print("\nTraining model...")
        metrics = model.train(X, y)
        
        # Print model performance with better formatting
        print("\n" + "="*70)
        print("MODEL TRAINING RESULTS")
        print("="*70)
        
        # Print accuracy
        print(f"\n{'Accuracy:':<20} {metrics['accuracy']:.4f}")
        
        # Print classification report
        print("\nClassification Report:")
        report_df = pd.DataFrame(metrics['classification_report']).transpose()
        print("\n" + str(report_df))
        
        # Print confusion matrix
        print("\nConfusion Matrix:")
        conf_matrix = pd.DataFrame(
            metrics['confusion_matrix'],
            index=['Actual No Rockfall', 'Actual Rockfall'],
            columns=['Predicted No Rockfall', 'Predicted Rockfall']
        )
        print("\n" + str(conf_matrix))
        
        # Print feature importances
        print("\n" + "-"*70)
        print("TOP 10 MOST IMPORTANT FEATURES")
        print("-"*70)
        importances = pd.Series(metrics['feature_importances'], index=X.columns)
        top_features = importances.sort_values(ascending=False).head(10)
        for i, (feature, importance) in enumerate(zip(top_features.index, top_features), 1):
            print(f"{i:2}. {feature:<30} {importance:.4f}")
            
        # Save the trained model
        model.save_model()
        print("\n" + "="*70)
        print("Model saved successfully!")
        print("="*70)
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
