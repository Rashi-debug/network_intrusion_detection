import arff
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
import joblib
from pathlib import Path
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_arff_data(file_path):
    """Load data from ARFF file and convert to pandas DataFrame."""
    logger.info(f"Loading ARFF file: {file_path}")
    
    # First, get the attribute information from the ARFF header
    categorical_cols = []
    numerical_cols = []
    column_names = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith('@attribute'):
                # Parse attribute line
                parts = line.strip().split(maxsplit=2)
                attr_name = parts[1].strip("'")
                attr_type = parts[2]
                
                column_names.append(attr_name)
                if attr_type == 'real' or attr_type == 'numeric':
                    numerical_cols.append(attr_name)
                else:
                    categorical_cols.append(attr_name)
            elif line.startswith('@data'):
                break
    
    # Now load the data using pandas
    df = pd.read_csv(
        file_path,
        comment='@',  # Skip ARFF header lines
        names=column_names,  # Use the column names in order
        na_values=['?']  # Handle missing values
    )
    
    logger.info(f"Loaded {len(df)} rows with {len(numerical_cols)} numerical and {len(categorical_cols)} categorical features")
    return df, categorical_cols, numerical_cols

def preprocess_data(train_data, test_data, categorical_cols, numerical_cols):
    """Preprocess the data using the type information from ARFF."""
    logger.info("Starting data preprocessing...")
    
    # Create copies to avoid modifying original data
    X_train = train_data.copy()
    X_test = test_data.copy()
    
    # Initialize dictionaries for encoders
    encoders = {}
    
    # Handle categorical features (excluding the last one which is the label)
    for column in categorical_cols[:-1]:
        logger.info(f"Processing categorical column: {column}")
        encoder = LabelEncoder()
        # Combine train and test values for encoding
        all_values = pd.concat([X_train[column], X_test[column]])
        encoder.fit(all_values)
        
        # Transform both train and test data
        X_train[column] = encoder.transform(X_train[column]).astype('float32')
        X_test[column] = encoder.transform(X_test[column]).astype('float32')
        
        # Store the encoder
        encoders[column] = encoder
    
    # Handle numerical features
    logger.info("Processing numerical columns...")
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols].astype('float32'))
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols].astype('float32'))
    
    # Handle labels (last categorical column)
    label_column = categorical_cols[-1]
    label_encoder = LabelEncoder()
    y_train = pd.Series(label_encoder.fit_transform(train_data[label_column]))
    y_test = pd.Series(label_encoder.transform(test_data[label_column]))
    encoders['label'] = label_encoder
    
    # Drop label column from features
    X_train = X_train.drop(columns=[label_column])
    X_test = X_test.drop(columns=[label_column])
    
    # Get number of unique classes
    num_classes = len(label_encoder.classes_)
    logger.info(f"Number of unique classes: {num_classes}")
    
    logger.info("Data preprocessing completed.")
    return X_train, X_test, y_train, y_test, encoders, scaler, num_classes

def create_model(num_classes):
    """Create and return an XGBoost classifier with optimized parameters."""
    return XGBClassifier(
        n_estimators=500,
        max_depth=10,
        learning_rate=0.1,
        objective='multi:softprob',
        tree_method='hist',
        predictor='auto',
        eval_metric=['mlogloss', 'merror'],
        use_label_encoder=False,
        num_class=num_classes,
        random_state=42,
        n_jobs=-1
    )

def train_model_with_cv(X, y, num_classes, n_folds=5):
    """Train model with cross-validation and return best model."""
    logger.info(f"\nTraining model with {n_folds}-fold cross-validation...")
    
    # Convert to numpy arrays if needed
    if isinstance(X, pd.DataFrame):
        X = X.values
    if isinstance(y, pd.Series):
        y = y.values
    
    logger.info(f"Number of classes: {num_classes}")
    
    # Initialize cross-validation
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    # Initialize variables to track best model
    best_score = float('-inf')
    best_model = None
    
    # Train and evaluate on each fold
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        logger.info(f"\nTraining fold {fold}/{n_folds}")
        
        # Split data
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # Initialize and train model
        model = create_model(num_classes)
        model.fit(
            X_train_fold, y_train_fold,
            eval_set=[(X_val_fold, y_val_fold)],
            verbose=100
        )
        
        # Get validation score using predict_proba
        y_pred_proba = model.predict_proba(X_val_fold)
        y_pred = np.argmax(y_pred_proba, axis=1)
        val_score = np.mean(y_pred == y_val_fold)
        logger.info(f"Validation accuracy for fold {fold}: {val_score:.4f}")
        
        # Update best model if needed
        if val_score > best_score:
            best_score = val_score
            best_model = model
    
    logger.info(f"\nBest validation accuracy: {best_score:.4f}")
    return best_model, best_score

def plot_feature_importance(model, feature_names, output_path):
    """Plot and save feature importance."""
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(15, 10))
    sns.barplot(data=importance_df.head(20), x='importance', y='feature')
    plt.title('Top 20 Most Important Features')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def main():
    # Create directories
    models_dir = Path("models_arff")
    models_dir.mkdir(exist_ok=True)
    
    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Load ARFF files
    logger.info("Loading training data...")
    train_data, categorical_cols, numerical_cols = load_arff_data(
        r"archive (1)/KDDTrain+.arff"
    )
    
    logger.info("Loading test data...")
    test_data, _, _ = load_arff_data(
        r"archive (1)/KDDTest+.arff"
    )
    
    # Preprocess data
    logger.info("Preprocessing data...")
    X_train, X_test, y_train, y_test, encoders, scaler, num_classes = preprocess_data(
        train_data, test_data, categorical_cols, numerical_cols
    )
    
    # Train model with cross-validation
    logger.info("Training model with cross-validation...")
    model, best_score = train_model_with_cv(X_train, y_train, num_classes)
    
    # Save model and preprocessors
    logger.info("Saving model and preprocessors...")
    model_path = models_dir / f"model_arff_{timestamp}.json"
    encoders_path = models_dir / f"encoders_arff_{timestamp}.joblib"
    scaler_path = models_dir / f"scaler_arff_{timestamp}.joblib"
    
    model.save_model(str(model_path))
    joblib.dump(encoders, encoders_path)
    joblib.dump(scaler, scaler_path)
    
    # Plot feature importance
    plot_feature_importance(
        model,
        X_train.columns,
        models_dir / f"feature_importance_arff_{timestamp}.png"
    )
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    y_pred_proba = model.predict_proba(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Save evaluation report
    report = classification_report(y_test, y_pred)
    with open(models_dir / f"evaluation_report_arff_{timestamp}.txt", "w") as f:
        f.write("Test Set Classification Report:\n\n")
        f.write(report)
    
    logger.info("\nTest Set Classification Report:\n")
    logger.info(report)
    
    logger.info(f"Model and artifacts saved in {models_dir} with timestamp: {timestamp}")

if __name__ == "__main__":
    main() 