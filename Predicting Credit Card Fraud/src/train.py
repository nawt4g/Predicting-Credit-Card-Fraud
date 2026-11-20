"""End-to-End Training Pipeline for Credit Card Fraud Detection.

Supports single model training, cross-validation, and holdout evaluation
using the consolidated feature engineering and model factories.

Usage:
    python src/train.py --model lightgbm --seed 42
    python src/train.py --model xgboost --seed 42
    python src/train.py --model catboost --seed 42
    python src/train.py --model linear --seed 42
    python src/train.py --model all
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import clean_raw_data, parse_datetime_features, build_preprocessor
from src.features import build_feature_matrix, extract_digit_features
from src.models import train_model, get_lightgbm_model, get_xgboost_model, get_catboost_model, get_linear_model
from src.evaluation import evaluate_predictions, fast_auc, compute_pr_auc


def load_training_dataset(
    data_path: str = "data/train.csv",
    train_idx_path: str = "models/train_indices.npy",
    val_idx_path: str = "models/valid_indices.npy"
):
    """Loads raw dataset and applies canonical train/validation split indices."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Training dataset not found at {data_path}")
        
    print(f"[INFO] Loading raw data from {data_path}...")
    df = pd.read_csv(data_path)
    
    y = df['is_fraud'].values.astype(np.int32)
    
    # Load canonical indices if available to preserve exact split alignment
    if os.path.exists(train_idx_path) and os.path.exists(val_idx_path):
        print(f"[INFO] Loading canonical 80/20 split indices...")
        train_idx = np.load(train_idx_path)
        val_idx = np.load(val_idx_path)
    else:
        print("[INFO] Generating stratified 80/20 train/validation split...")
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, val_idx = next(sss.split(df, y))
        
    return df, y, train_idx, val_idx


def prepare_features(df_train: pd.DataFrame, df_val: pd.DataFrame, y_train: np.ndarray):
    """Preprocesses and builds engineered feature matrices."""
    print("[INFO] Preprocessing raw data and parsing datetime features...")
    df_train_clean = parse_datetime_features(clean_raw_data(df_train))
    df_val_clean = parse_datetime_features(clean_raw_data(df_val))
    
    print("[INFO] Building engineered feature matrices (sub-cents, target encodings, interactions)...")
    X_train_full, te_encoder = build_feature_matrix(df_train_clean, y=y_train, is_train=True)
    X_val_full, _ = build_feature_matrix(df_val_clean, encoder=te_encoder, is_train=False)
    
    # Drop identifier columns and target
    drop_cols = ['id', 'trans_date_trans_time', 'is_fraud']
    cols_to_drop = [c for c in drop_cols if c in X_train_full.columns]
    X_train_clean = X_train_full.drop(columns=cols_to_drop)
    X_val_clean = X_val_full.drop(columns=cols_to_drop)
    
    # Encode categorical columns with OrdinalEncoder for tree inputs
    cat_cols = X_train_clean.select_dtypes(include=['object', 'category']).columns.tolist()
    for col in cat_cols:
        X_train_clean[col] = X_train_clean[col].astype('category').cat.codes
        X_val_clean[col] = X_val_clean[col].astype('category').cat.codes
        
    return X_train_clean, X_val_clean, te_encoder


def run_training(
    model_name: str = "lightgbm",
    seed: int = 42,
    output_dir: str = "models",
    data_path: str = "data/train.csv"
):
    """Executes feature preparation, model fitting, and validation evaluation."""
    os.makedirs(output_dir, exist_ok=True)
    df, y, train_idx, val_idx = load_training_dataset(data_path)
    
    df_tr = df.iloc[train_idx].copy()
    y_tr = y[train_idx]
    df_v = df.iloc[val_idx].copy()
    y_v = y[val_idx]
    
    X_tr, X_v, te_encoder = prepare_features(df_tr, df_v, y_tr)
    
    print(f"\n[INFO] Starting training for '{model_name}' (Seed: {seed})...")
    print(f"       Train shape: {X_tr.shape}, Validation shape: {X_v.shape}")
    
    model, val_preds = train_model(
        model_family=model_name,
        X_train=X_tr.values,
        y_train=y_tr,
        X_val=X_v.values,
        y_val=y_v,
        seed=seed
    )
    
    metrics = evaluate_predictions(y_v, val_preds)
    print("\n" + "=" * 50)
    print(f"EVALUATION METRICS [{model_name.upper()}]")
    print("=" * 50)
    print(f"Holdout ROC-AUC : {metrics['roc_auc']:.6f}")
    print(f"Holdout PR-AUC  : {metrics['pr_auc']:.6f}")
    print(f"Log Loss        : {metrics['log_loss']:.6f}")
    print(f"Brier Score     : {metrics['brier_score']:.6f}")
    print("=" * 50)
    
    # Save model artifact
    save_path = os.path.join(output_dir, f"{model_name}_seed_{seed}.joblib")
    joblib.dump(model, save_path)
    print(f"[SUCCESS] Model artifact saved to {save_path}")
    
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection Training Pipeline")
    parser.add_argument(
        "--model",
        type=str,
        default="lightgbm",
        choices=["lightgbm", "xgboost", "catboost", "linear", "neural", "all"],
        help="Model architecture family to train"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data-path", type=str, default="data/train.csv", help="Path to raw training CSV")
    parser.add_argument("--output-dir", type=str, default="models", help="Directory to save model checkpoints")
    args = parser.parse_args()
    
    models_to_run = ["lightgbm", "xgboost", "catboost", "linear"] if args.model == "all" else [args.model]
    
    for m in models_to_run:
        run_training(model_name=m, seed=args.seed, output_dir=args.output_dir, data_path=args.data_path)


if __name__ == "__main__":
    main()
