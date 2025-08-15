import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib
import os

def load_processed_data():
    """Loads the processed data for modeling."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_data_dir = os.path.join(base_dir, 'data', 'processed')
    
    X_train = pd.read_csv(os.path.join(processed_data_dir, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(processed_data_dir, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(processed_data_dir, 'y_train.csv')).squeeze()
    y_test = pd.read_csv(os.path.join(processed_data_dir, 'y_test.csv')).squeeze()
    
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    """Trains the Logistic Regression model."""
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluates the model's performance and prints the classification report."""
    y_pred = model.predict(X_test)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

def save_model(model, file_path):
    """Saves the trained model to a file."""
    joblib.dump(model, file_path)
    print(f"Model saved to {file_path}")

def main():
    """Main function to run the model training and evaluation pipeline."""
    # Load the data
    X_train, X_test, y_train, y_test = load_processed_data()
    
    # Train the model
    trained_model = train_model(X_train, y_train)
    
    # Evaluate the model
    evaluate_model(trained_model, X_test, y_test)
    
    # Save the model
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    save_model(trained_model, os.path.join(models_dir, 'final_model.joblib'))

if __name__ == '__main__':
    main()