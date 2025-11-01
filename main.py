import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report, confusion_matrix
import time
import warnings
warnings.filterwarnings('ignore')


class LightGBMClassificationPipeline:
    def __init__(self, data, target_col, id_col, categorical_cols, numerical_cols):
        """
        Initialize the LightGBM classification pipeline using sklearn Pipeline
        
        Parameters:
        -----------
        data : pd.DataFrame
            Input dataset
        target_col : str
            Name of the target column
        id_col : str or list
            Name(s) of ID column(s) to exclude from training
        categorical_cols : list
            List of categorical column names
        numerical_cols : list
            List of numerical column names
        """
        self.data = data.copy()
        self.target_col = target_col
        self.id_col = [id_col] if isinstance(id_col, str) else id_col
        self.categorical_cols = categorical_cols
        self.numerical_cols = numerical_cols
        
        self.preprocessor = None
        self.pipeline = None
        self.best_params = None
        
        # Store datasets for Optuna optimization
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
    def create_preprocessor(self):
        """Create sklearn ColumnTransformer for preprocessing"""
        from sklearn.preprocessing import StandardScaler, OrdinalEncoder
        
        # Define transformers for different column types
        numerical_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])
        
        # Combine transformers
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_cols),
                ('cat', categorical_transformer, self.categorical_cols)
            ],
            remainder='drop'
        )
        
        self.preprocessor = preprocessor
        return preprocessor
    
    def split_data(self):
        """Split data into train, validation, and test sets"""
        # Separate features and target
        X = self.data.drop(columns=[self.target_col] + self.id_col)
        y = self.data[self.target_col]
        
        # First split: train+val (80%) and test (20%)
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Second split: train (70% of total) and validation (10% of total)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.125, random_state=42, stratify=y_temp
        )
        
        print(f"Train set: {self.X_train.shape[0]} samples")
        print(f"Validation set: {self.X_val.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        print(f"\nClass distribution in train set:")
        print(self.y_train.value_counts(normalize=True))
        
    def objective(self, trial):
        """Optuna objective function for hyperparameter optimization"""
        params = {
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        }
        
        # Create pipeline with current parameters
        model = lgb.LGBMClassifier(
            objective='binary',
            verbosity=-1,
            random_state=42,
            **params
        )
        
        pipeline = Pipeline(steps=[
            ('preprocessor', self.preprocessor),
            ('classifier', model)
        ])
        
        # Fit on train data
        pipeline.fit(
            self.X_train, 
            self.y_train,
            classifier__eval_set=[(self.preprocessor.transform(self.X_val), self.y_val)],
            classifier__eval_metric='auc',
            classifier__callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )
        
        # Predict probabilities on validation set
        y_pred_proba = pipeline.predict_proba(self.X_val)[:, 1]
        auc_score = roc_auc_score(self.y_val, y_pred_proba)
        
        return auc_score
    
    def optimize_hyperparameters(self, n_trials=1):
        """Run Optuna optimization"""
        print("\n" + "="*50)
        print("Starting Hyperparameter Optimization with Optuna")
        print("Optimizing for AUC-ROC")
        print("="*50)
        
        study = optuna.create_study(
            direction='maximize', 
            study_name='lightgbm_classification'
        )
        
        study.optimize(
            self.objective,
            n_trials=n_trials,
            show_progress_bar=True
        )
        
        print(f"\nBest AUC-ROC Score: {study.best_value:.4f}")
        print("\nBest Hyperparameters:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value}")
        
        self.best_params = study.best_params
        return study
    
    def create_final_pipeline(self):
        """Create final pipeline with best parameters"""
        model = lgb.LGBMClassifier(
            objective='binary',
            verbosity=-1,
            random_state=42,
            n_jobs=-1,
            **self.best_params
        )
        
        self.pipeline = Pipeline(steps=[
            ('preprocessor', self.preprocessor),
            ('classifier', model)
        ])
        
        return self.pipeline
    
    def train_final_model(self):
        """Train final model with best parameters"""
        print("\n" + "="*50)
        print("Training Final Model")
        print("="*50)
        
        # Combine train and validation for final training
        X_train_full = pd.concat([self.X_train, self.X_val])
        y_train_full = pd.concat([self.y_train, self.y_val])
        
        self.pipeline.fit(X_train_full, y_train_full)
        
        print("Training complete!")
        
    def evaluate(self):
        """Evaluate model on all sets"""
        print("\n" + "="*50)
        print("Model Evaluation")
        print("="*50)
        
        for name, X, y in [('Train', self.X_train, self.y_train), 
                           ('Validation', self.X_val, self.y_val), 
                           ('Test', self.X_test, self.y_test)]:
            
            y_pred = self.pipeline.predict(X)
            y_pred_proba = self.pipeline.predict_proba(X)[:, 1]
            
            auc = roc_auc_score(y, y_pred_proba)
            acc = accuracy_score(y, y_pred)
            
            print(f"\n{name} Set Metrics:")
            print(f"  AUC-ROC:  {auc:.4f}")
            print(f"  Accuracy: {acc:.4f}")
            
            if name == 'Test':
                print(f"\nConfusion Matrix ({name} Set):")
                print(confusion_matrix(y, y_pred))
                print(f"\nClassification Report ({name} Set):")
                print(classification_report(y, y_pred))
    
    def get_feature_importance(self, top_n=20):
        """Get and display feature importance"""
        model = self.pipeline.named_steps['classifier']
        
        # Get feature names after preprocessing
        feature_names = []
        feature_names.extend(self.numerical_cols)
        feature_names.extend(self.categorical_cols)
        
        importance = model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("\n" + "="*50)
        print(f"Top {top_n} Feature Importances")
        print("="*50)
        print(importance_df.head(top_n).to_string(index=False))
        
        return importance_df
    
    def run_pipeline(self, n_trials=1):
        """Execute the complete training pipeline"""
        print("="*50)
        print("LightGBM Classification Training Pipeline")
        print("Using sklearn Pipeline")
        print("="*50)
        
        # Split data
        self.split_data()
        
        # Create preprocessor
        self.create_preprocessor()
        
        # Fit preprocessor on training data
        self.preprocessor.fit(self.X_train)
        
        # Optimize hyperparameters
        study = self.optimize_hyperparameters(n_trials=n_trials)
        
        # Create and train final pipeline
        self.create_final_pipeline()
        self.train_final_model()
        
        # Evaluate
        self.evaluate()
        
        # Feature importance
        self.get_feature_importance()
        
        print("\n" + "="*50)
        print("Pipeline Complete!")
        print("="*50)
        
        return self.pipeline


# Example usage
if __name__ == "__main__":
    # Generate sample classification dataset
    np.random.seed(42)


    dataset = pd.read_csv("./data/train.csv")
    # Initialize and run pipeline
    pipeline = LightGBMClassificationPipeline(
        data=dataset,
        target_col='loan_paid_back',
        id_col='id',
        categorical_cols=["gender","marital_status","education_level","employment_status","loan_purpose","grade_subgrade"],
        numerical_cols=["annual_income","debt_to_income_ratio","credit_score","loan_amount","interest_rate"]
    )
    
    # Run with 30 trials for faster execution (increase for better results)
    trained_pipeline = pipeline.run_pipeline(n_trials=1)
    
    # Access trained pipeline and components
    print(f"\nTrained pipeline available as: pipeline.pipeline")
    print(f"Best parameters: pipeline.best_params")
    
    # Make predictions on new data

    print("\n" + "="*50)
    print("Making predictions on the test dataset")

    test_data = pd.read_csv("./data/test.csv")
    test_data.drop_duplicates(subset=["id"],inplace=True)
    predictions = trained_pipeline.predict(test_data)
    probabilities = trained_pipeline.predict_proba(test_data)
    
    submissions = pd.concat([test_data["id"],pd.Series(probabilities[:,1])])

    save_dir  ="./logs"
    file_name = f"{str(time.time())}_submissions.csv"
    print(f"Saving predictions to {save_dir}/{file_name}")
    submissions.columns = ["id","loan_paid_back"]
    submissions.to_csv(f"{save_dir}/{file_name}")