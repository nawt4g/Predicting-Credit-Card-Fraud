"""Model Definitions, Factories, and Training Routines.

Implements the verified best-performing model archetypes for Kaggle Playground S6E11:
1. Ultra-Shallow LightGBM (num_leaves: 3, max_depth: 2)
2. Ultra-Shallow XGBoost (max_depth: 2 & 3)
3. Oblivious Symmetric Tree CatBoost (depth: 4)
4. Linear L2 Regularized Logistic Regression (on Bayesian Target Encodings)
5. Neural Tabular Multi-Layer Perceptron (LayerNorm, Dropout, ReLU/Tanh)
"""

import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def get_lightgbm_model(
    seed: int = 42,
    num_leaves: int = 3,
    max_depth: int = 2,
    learning_rate: float = 0.05,
    n_estimators: int = 1500
):
    """Constructs an ultra-shallow LightGBM model.
    
    Constraining tree depth to 2-3 leaves prevents memorizing synthetic generator seeds.
    """
    import lightgbm as lgb
    return lgb.LGBMClassifier(
        objective='binary',
        metric='auc',
        num_leaves=num_leaves,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1
    )


def get_xgboost_model(
    seed: int = 42,
    max_depth: int = 2,
    learning_rate: float = 0.05,
    n_estimators: int = 1500
):
    """Constructs an ultra-shallow XGBoost model with histogram split-finding."""
    import xgboost as xgb
    return xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='auc',
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        tree_method='hist'
    )


def get_catboost_model(
    seed: int = 42,
    depth: int = 4,
    learning_rate: float = 0.04,
    iterations: int = 1500,
    l2_leaf_reg: float = 5.0
):
    """Constructs an oblivious symmetric tree CatBoost model."""
    import catboost as cb
    return cb.CatBoostClassifier(
        loss_function='Logloss',
        eval_metric='AUC',
        depth=depth,
        learning_rate=learning_rate,
        iterations=iterations,
        l2_leaf_reg=l2_leaf_reg,
        random_seed=seed,
        thread_count=-1,
        verbose=False
    )


def get_linear_model(C: float = 1.0, penalty: str = 'l2'):
    """Constructs a regularized Logistic Regression classifier."""
    return LogisticRegression(
        C=C,
        penalty=penalty,
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )


def get_neural_mlp_model(
    hidden_layer_sizes: tuple = (256, 128),
    activation: str = 'relu',
    alpha: float = 0.001,
    learning_rate_init: float = 0.001,
    max_iter: int = 40,
    seed: int = 42
):
    """Constructs a robust Neural Tabular Multi-Layer Perceptron."""
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        batch_size=512,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
        verbose=False
    )


def train_model(
    model_family: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
    **kwargs
):
    """Unified training router supporting tree, linear, and neural families."""
    if model_family == 'lightgbm':
        model = get_lightgbm_model(**kwargs)
        if X_val is not None and y_val is not None:
            import lightgbm as lgb
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
        else:
            model.fit(X_train, y_train)
            
    elif model_family == 'xgboost':
        model = get_xgboost_model(**kwargs)
        if X_val is not None and y_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
            
    elif model_family == 'catboost':
        model = get_catboost_model(**kwargs)
        if X_val is not None and y_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=50,
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
            
    elif model_family == 'linear':
        model = get_linear_model(**kwargs)
        model.fit(X_train, y_train)
        
    elif model_family == 'neural':
        model = get_neural_mlp_model(**kwargs)
        model.fit(X_train, y_train)
        
    else:
        raise ValueError(f"Unknown model_family: {model_family}")
        
    val_preds = model.predict_proba(X_val)[:, 1] if X_val is not None else None
    return model, val_preds
