"""Data Preprocessing Pipeline for Credit Card Fraud Detection.

Handles missing values, data type standardization, datetime decomposition,
cyclical transformations, and ColumnTransformer construction for tree and linear models.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Canonical categorical and numerical columns for Kaggle Playground S6E11
CATEGORICAL_COLS = [
    'category',
    'gender',
    'state',
    'job',
    'merchant_id',
    'payment_method',
    'device_type',
    'auth_method'
]

NUMERICAL_COLS = [
    'amt',
    'city_pop',
    'cvv_retries',
    'distance_from_home',
    'distance_from_last_txn',
    'hours_since_last_txn',
    'merchant_risk_score',
    'user_avg_daily_spend',
    'user_age'
]

BOOLEAN_COLS = [
    'is_foreign_transaction',
    'is_high_risk_country',
    'has_disputed_before',
    'is_device_changed'
]


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes types, fills missing values, and creates missingness flags."""
    df = df.copy()
    
    # Process boolean columns to int32
    for col in BOOLEAN_COLS:
        if col in df.columns:
            df[col] = df[col].astype(bool).astype(np.int32)
            
    # Standardize string categories
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna('Missing').astype(str)
            
    # Numeric columns missing flags
    for col in NUMERICAL_COLS:
        if col in df.columns:
            if df[col].isnull().any():
                df[f'{col}_is_missing'] = df[col].isnull().astype(np.int32)
                
    return df


def parse_datetime_features(df: pd.DataFrame, time_col: str = 'trans_date_trans_time') -> pd.DataFrame:
    """Extracts temporal components and cyclical sin/cos representations."""
    df = df.copy()
    
    if time_col in df.columns:
        dt = pd.to_datetime(df[time_col], errors='coerce')
        hour = dt.dt.hour.fillna(12).astype(np.int32)
        day_of_week = dt.dt.dayofweek.fillna(3).astype(np.int32)
        day_of_month = dt.dt.day.fillna(15).astype(np.int32)
        
        df['hour'] = hour
        df['day_of_week'] = day_of_week
        df['day_of_month'] = day_of_month
        
        # Cyclical continuous transformations
        df['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
        df['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
        df['day_sin'] = np.sin(2.0 * np.pi * day_of_week / 7.0).astype(np.float32)
        df['day_cos'] = np.cos(2.0 * np.pi * day_of_week / 7.0).astype(np.float32)
        
        # High-risk behavioral flags
        df['is_night'] = ((hour >= 0) & (hour <= 5)).astype(np.int32)
        df['is_weekend'] = (day_of_week >= 5).astype(np.int32)
        
    return df


def build_preprocessor(pipeline_type: str = 'tree') -> ColumnTransformer:
    """Constructs a scikit-learn ColumnTransformer tailored to the model family.
    
    Args:
        pipeline_type: 'tree' for label-encoded ordinal features,
                       'linear' or 'neural' for one-hot and scaled features.
    """
    if pipeline_type == 'tree':
        num_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median'))
        ])
        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])
    elif pipeline_type in ['linear', 'neural']:
        num_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
    else:
        raise ValueError(f"Unknown pipeline_type: {pipeline_type}")
        
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, NUMERICAL_COLS),
            ('cat', cat_transformer, CATEGORICAL_COLS),
            ('passthrough', 'passthrough', BOOLEAN_COLS)
        ],
        remainder='drop'
    )
    return preprocessor


def save_preprocessor(preprocessor, path: str):
    """Saves fitted preprocessor to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str):
    """Loads fitted preprocessor from disk."""
    return joblib.load(path)
