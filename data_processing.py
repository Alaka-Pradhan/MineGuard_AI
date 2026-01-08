import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

class RockfallDataProcessor:
    """
    A class for processing and preparing rockfall data for machine learning models.
    
    This class handles data loading, cleaning, feature engineering, and preparation
    of the dataset for training and evaluation.
    """
    
    def __init__(self, file_path=None, test_size=0.2, random_state=42):
        """
        Initialize the RockfallDataProcessor.
        
        Args:
            file_path (str, optional): Path to the CSV file containing the data.
            test_size (float, optional): Proportion of the dataset to include in the test split.
            random_state (int, optional): Random seed for reproducibility.
        """
        self.file_path = file_path
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='median')
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        
    def load_data(self, file_path=None):
        """
        Load data from a CSV file.
        
        Args:
            file_path (str, optional): Path to the CSV file. If None, uses the file_path from initialization.
            
        Returns:
            pandas.DataFrame: The loaded dataset.
        """
        if file_path is None:
            file_path = self.file_path
            
        if file_path is None:
            raise ValueError("No file path provided. Please provide a file path when initializing "
                           "the class or when calling load_data().")
            
        print(f"Loading data from {file_path}...")
        data = pd.read_csv(file_path)
        print(f"Loaded {len(data)} rows with {data.shape[1]} columns.")
        return data
    
    def preprocess_data(self, data, target_column='Risk_Level', fit=False, y=None):
        """
        Preprocess the data by handling missing values, encoding categorical variables,
        and splitting into features and target.
        
        Args:
            data (pandas.DataFrame): The input data.
            target_column (str, optional): Name of the target column.
            fit (bool, optional): Whether to fit the transformers on the data.
            y (pandas.Series, optional): Target variable if it needs to be encoded.
            
        Returns:
            tuple or numpy.ndarray: Processed features (and target if y is provided)
        """
        print("Preprocessing data...")
        
        # Make a copy of the data to avoid modifying the original
        df = data.copy()
        
        # Handle missing values
        print("Handling missing values...")
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        # Fill missing numeric values
        if fit:
            df[numeric_cols] = self.imputer.fit_transform(df[numeric_cols])
        else:
            df[numeric_cols] = self.imputer.transform(df[numeric_cols])
        
        # Fill missing categorical values with mode
        for col in categorical_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
        
        # Encode categorical variables
        print("Encoding categorical variables...")
        
        # First pass: Collect all unique values for each categorical column
        if fit:
            self.categories_ = {}
            for col in categorical_cols:
                if col != target_column:
                    self.categories_[col] = df[col].astype(str).unique()
        
        # Second pass: Encode the data
        for col in categorical_cols:
            if col != target_column and col in df.columns:
                if fit:
                    # During fit, create a new label encoder for each column
                    if not hasattr(self, 'label_encoders_'):
                        self.label_encoders_ = {}
                    self.label_encoders_[col] = LabelEncoder()
                    df[col] = self.label_encoders_[col].fit_transform(df[col].astype(str))
                else:
                    # During transform, handle unseen labels by encoding them as -1
                    if hasattr(self, 'label_encoders_') and col in self.label_encoders_:
                        # Get known labels for this column
                        known_labels = set(self.label_encoders_[col].classes_)
                        # Find and handle unknown labels
                        mask = ~df[col].astype(str).isin(known_labels)
                        if mask.any():
                            print(f"Warning: Found {mask.sum()} unknown labels in column '{col}'. Encoding as -1.")
                            # Temporarily replace unknown labels with a known one for transformation
                            temp_col = df[col].copy()
                            temp_col[mask] = next(iter(known_labels))  # Use first known label as placeholder
                            df[col] = self.label_encoders_[col].transform(temp_col.astype(str))
                            # Now replace the encoded values with -1 for unknown labels
                            df.loc[mask, col] = -1
                        else:
                            df[col] = self.label_encoders_[col].transform(df[col].astype(str))
        
        # Store feature names if fitting
        if fit:
            self.feature_names = [col for col in df.columns if col != target_column]
        
        # Handle target variable if provided separately
        if y is not None and hasattr(y, 'dtype') and str(y.dtype) == 'object':
            if fit:
                self.target_encoder_ = LabelEncoder()
                y_transformed = self.target_encoder_.fit_transform(y.astype(str))
            else:
                if hasattr(self, 'target_encoder_'):
                    # Handle unseen labels in target by encoding them as -1
                    known_targets = set(self.target_encoder_.classes_)
                    y_series = y.astype(str)
                    mask = ~y_series.isin(known_targets)
                    if mask.any():
                        print(f"Warning: Found {mask.sum()} unknown target labels. Encoding as -1.")
                        # Use a placeholder for unknown labels
                        y_temp = y_series.copy()
                        y_temp[mask] = self.target_encoder_.classes_[0]  # Use first known label as placeholder
                        y_transformed = self.target_encoder_.transform(y_temp)
                        y_transformed[mask] = -1  # Replace with -1 for unknown labels
                    else:
                        y_transformed = self.target_encoder_.transform(y_series)
                else:
                    raise ValueError("Target encoder not fitted. Call with fit=True first.")
            return df.values, y_transformed
        
        # Handle target variable if it's in the dataframe
        if target_column in df.columns and str(df[target_column].dtype) == 'object':
            if fit:
                self.target_encoder_ = LabelEncoder()
                y_transformed = self.target_encoder_.fit_transform(df[target_column].astype(str))
            else:
                if hasattr(self, 'target_encoder_'):
                    # Handle unseen labels in target by encoding them as -1
                    known_targets = set(self.target_encoder_.classes_)
                    y_series = df[target_column].astype(str)
                    mask = ~y_series.isin(known_targets)
                    if mask.any():
                        print(f"Warning: Found {mask.sum()} unknown target labels. Encoding as -1.")
                        # Use a placeholder for unknown labels
                        y_temp = y_series.copy()
                        y_temp[mask] = self.target_encoder_.classes_[0]  # Use first known label as placeholder
                        y_transformed = self.target_encoder_.transform(y_temp)
                        y_transformed[mask] = -1  # Replace with -1 for unknown labels
                    else:
                        y_transformed = self.target_encoder_.transform(y_series)
                else:
                    raise ValueError("Target encoder not fitted. Call with fit=True first.")
            return df.drop(columns=[target_column], errors='ignore').values, y_transformed
        
        # If target column is in the data but doesn't need encoding
        if target_column in df.columns:
            return df.drop(columns=[target_column], errors='ignore').values, df[target_column].values
        
        # If no target column, just return features
        return df.values
    
    def split_data(self, X, y):
        """
        Split the data into training and testing sets.
        
        Args:
            X (pandas.DataFrame or numpy.ndarray): Feature matrix.
            y (pandas.Series or numpy.ndarray): Target vector.
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print(f"Splitting data with test size {self.test_size}...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        # Store the splits as instance variables
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """
        Scale the features using StandardScaler.
        
        Args:
            X_train (pandas.DataFrame or numpy.ndarray): Training feature matrix.
            X_test (pandas.DataFrame or numpy.ndarray): Testing feature matrix.
            
        Returns:
            tuple: (X_train_scaled, X_test_scaled)
        """
        print("Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled
    
    def process(self, file_path=None, target_column='Risk_Level'):
        """
        Complete data processing pipeline.
        
        Args:
            file_path (str, optional): Path to the CSV file.
            target_column (str, optional): Name of the target column.
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test) - Processed and scaled data.
        """
        # Load the data
        data = self.load_data(file_path)
        
        # Preprocess the data
        X, y = self.preprocess_data(data, target_column)
        
        # Split the data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Scale the features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def get_feature_importance(self, model, top_n=10):
        """
        Get feature importance from a trained model.
        
        Args:
            model: A trained model with feature_importances_ or coef_ attribute.
            top_n (int, optional): Number of top features to return.
            
        Returns:
            pandas.DataFrame: DataFrame with feature names and their importance scores.
        """
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
        else:
            raise ValueError("Model does not have feature_importances_ or coef_ attribute.")
        
        # Create a DataFrame with feature importances
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        })
        
        # Sort by absolute importance
        feature_importance['abs_importance'] = np.abs(feature_importance['importance'])
        feature_importance = feature_importance.sort_values('abs_importance', ascending=False)
        
        return feature_importance.head(top_n)
