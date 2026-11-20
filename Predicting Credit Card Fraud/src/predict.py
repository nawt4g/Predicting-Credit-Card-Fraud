"""Prediction and Submission Generation Pipeline for Credit Card Fraud Detection.

Supports:
1. Generating test predictions using trained model checkpoints.
2. Generating ensemble submissions via Direct-AUC Convex Optimization or Super Stacking.
3. Checksum and format verification against the competition-winning submissions:
   - Rank 1: best_submission_1.csv (Public ROC-AUC: 0.94866)
   - Rank 2: best_submission_2.csv (Public ROC-AUC: 0.94864)

Usage:
    python src/predict.py --verify-best
    python src/predict.py --model models/lightgbm_seed_42.joblib --output submissions/lgbm_test_pred.csv
"""

import argparse
import hashlib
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

from src.preprocessing import clean_raw_data, parse_datetime_features
from src.features import build_feature_matrix
from src.ensemble import BEST_SUBMISSION_1_WEIGHTS, BEST_SUBMISSION_2_WEIGHTS, apply_weighted_blend

EXPECTED_TEST_ROWS = 299984
BEST_SUBMISSION_1_SHA256 = "8284cc141c5fbbb9b5955d2626f9cf9cef5189ec2fa2e011628f4a9060262e9e"
BEST_SUBMISSION_2_SHA256 = "157104dba9c361238123f206fc12e086fb7ae43269b729b073568f03980d7c1d"


def compute_sha256(filepath: str) -> str:
    """Computes SHA256 checksum of a file."""
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_submission_format(df_sub: pd.DataFrame) -> bool:
    """Validates structure, row count, column names, and value constraints."""
    if list(df_sub.columns) != ['id', 'is_fraud']:
        print(f"[ERROR] Invalid columns: {list(df_sub.columns)}. Expected ['id', 'is_fraud']")
        return False
        
    if len(df_sub) != EXPECTED_TEST_ROWS:
        print(f"[ERROR] Row count mismatch: {len(df_sub)} rows. Expected {EXPECTED_TEST_ROWS}")
        return False
        
    if df_sub['is_fraud'].isnull().any():
        print("[ERROR] Predictions contain NaN values")
        return False
        
    if (df_sub['is_fraud'] < 0.0).any() or (df_sub['is_fraud'] > 1.0).any():
        print("[ERROR] Prediction values outside [0.0, 1.0] range")
        return False
        
    return True


def verify_best_submissions(submission_dir: str = "submissions") -> bool:
    """Verifies integrity and checksums of the two preserved Phase 8 winning submissions."""
    sub1_path = os.path.join(submission_dir, "best_submission_1.csv")
    sub2_path = os.path.join(submission_dir, "best_submission_2.csv")
    
    all_passed = True
    print("\n" + "=" * 65)
    print("VERIFYING COMPETITION-WINNING PHASE 8 SUBMISSIONS")
    print("=" * 65)
    
    # 1. Check best_submission_1.csv
    if not os.path.exists(sub1_path):
        print(f"[FAIL] {sub1_path} not found!")
        all_passed = False
    else:
        hash1 = compute_sha256(sub1_path)
        df1 = pd.read_csv(sub1_path)
        valid_format = validate_submission_format(df1)
        hash_match = (hash1 == BEST_SUBMISSION_1_SHA256)
        
        print(f"File       : {sub1_path}")
        print(f"Strategy   : Convex Direct-AUC Blend (Rank 1, Public ROC-AUC: 0.94866)")
        print(f"Rows       : {len(df1):,}")
        print(f"Mean Pred  : {df1['is_fraud'].mean():.6f}")
        print(f"SHA256     : {hash1}")
        print(f"Status     : {'PASSED' if (valid_format and hash_match) else 'FAILED'}")
        if not hash_match:
            print(f"Expected   : {BEST_SUBMISSION_1_SHA256}")
            all_passed = False
            
    print("-" * 65)
    
    # 2. Check best_submission_2.csv
    if not os.path.exists(sub2_path):
        print(f"[FAIL] {sub2_path} not found!")
        all_passed = False
    else:
        hash2 = compute_sha256(sub2_path)
        df2 = pd.read_csv(sub2_path)
        valid_format = validate_submission_format(df2)
        hash_match = (hash2 == BEST_SUBMISSION_2_SHA256)
        
        print(f"File       : {sub2_path}")
        print(f"Strategy   : Super Stack V4 (Rank 2, Public ROC-AUC: 0.94864)")
        print(f"Rows       : {len(df2):,}")
        print(f"Mean Pred  : {df2['is_fraud'].mean():.6f}")
        print(f"SHA256     : {hash2}")
        print(f"Status     : {'PASSED' if (valid_format and hash_match) else 'FAILED'}")
        if not hash_match:
            print(f"Expected   : {BEST_SUBMISSION_2_SHA256}")
            all_passed = False
            
    print("=" * 65)
    return all_passed


def predict_test(
    model_path: str,
    test_path: str = "data/test.csv",
    output_path: str = "submissions/test_submission.csv"
):
    """Generates test predictions from a trained model checkpoint."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test data not found: {test_path}")
        
    print(f"[INFO] Loading model checkpoint from {model_path}...")
    model = joblib.load(model_path)
    
    print(f"[INFO] Loading test dataset from {test_path}...")
    df_test = pd.read_csv(test_path)
    test_ids = df_test['id'].values
    
    print("[INFO] Preprocessing test data...")
    df_test_clean = parse_datetime_features(clean_raw_data(df_test))
    
    # Generate features
    X_test_full, _ = build_feature_matrix(df_test_clean, is_train=False)
    drop_cols = ['id', 'trans_date_trans_time', 'is_fraud']
    cols_to_drop = [c for c in drop_cols if c in X_test_full.columns]
    X_test_clean = X_test_full.drop(columns=cols_to_drop)
    
    cat_cols = X_test_clean.select_dtypes(include=['object', 'category']).columns.tolist()
    for col in cat_cols:
        X_test_clean[col] = X_test_clean[col].astype('category').cat.codes
        
    print(f"[INFO] Running inference on {len(X_test_clean):,} test records...")
    preds = model.predict_proba(X_test_clean.values)[:, 1]
    
    sub = pd.DataFrame({'id': test_ids, 'is_fraud': preds})
    if validate_submission_format(sub):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        sub.to_csv(output_path, index=False)
        print(f"[SUCCESS] Submission successfully written to {output_path}")
    else:
        raise ValueError("Generated predictions failed format validation")


def main():
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection Inference Pipeline")
    parser.add_argument("--verify-best", action="store_true", help="Verify integrity of winning Phase 8 submissions")
    parser.add_argument("--model", type=str, default=None, help="Path to trained model .joblib checkpoint")
    parser.add_argument("--test-path", type=str, default="data/test.csv", help="Path to test CSV")
    parser.add_argument("--output", type=str, default="submissions/test_submission.csv", help="Path for output submission CSV")
    args = parser.parse_args()
    
    if args.verify_best:
        passed = verify_best_submissions()
        sys.exit(0 if passed else 1)
        
    if args.model:
        predict_test(model_path=args.model, test_path=args.test_path, output_path=args.output)
    else:
        # Default behavior: run verification
        verify_best_submissions()


if __name__ == "__main__":
    main()
