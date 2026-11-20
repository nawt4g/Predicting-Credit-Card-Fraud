"""Feature Engineering Pipeline for Credit Card Fraud Detection.

Consolidates:
1. High-Gain Decimal Digit Decomposition (sub-cent dynamics).
2. Fold-Safe Nested Bayesian Target Encoding (with empirical Bayes smoothing).
3. Synthetic Decimal Grammar Features (cent entropy, terminal digit mod10).
4. Domain Interaction & Velocity Features.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def extract_digit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts sub-cent decimal residue and Benford leading digits.
    
    Synthetic data generation processes leave distinct mathematical footprints
    in decimal fractions that provide decisive predictive power.
    """
    feats = pd.DataFrame(index=df.index)
    
    # 1. Transaction Amount Decimal Features
    if 'amt' in df.columns:
        amt = df['amt'].values.astype(np.float64)
        amt_floor = np.floor(amt)
        cents = np.round((amt - amt_floor) * 100.0).astype(np.int32)
        
        feats['amt_cents'] = cents
        feats['amt_is_round'] = (cents == 0).astype(np.int32)
        feats['amt_ends_99'] = (cents == 99).astype(np.int32)
        feats['amt_ends_00'] = (cents == 0).astype(np.int32)
        feats['terminal_digit_mod10'] = (amt_floor.astype(np.int64) % 10).astype(np.int32)
        
        # Benford's leading digit
        amt_str = df['amt'].astype(str).str.replace('.', '', regex=False).str.lstrip('0')
        feats['amt_leading_digit'] = amt_str.str[0].fillna('0').astype(int)
        
    # 2. Timing Decimal Residue (microseconds in synthetic generator)
    if 'hours_since_last_txn' in df.columns:
        hrs = df['hours_since_last_txn'].values.astype(np.float64)
        hrs_cents = np.round((hrs - np.floor(hrs)) * 100.0).astype(np.int32)
        feats['hours_since_last_txn_cent'] = hrs_cents
        
    # 3. Discretized Merchant Risk Score
    if 'merchant_risk_score' in df.columns:
        mrs = df['merchant_risk_score'].fillna(0.0).values.astype(np.float64)
        feats['merchant_risk_score_leading1'] = np.floor(mrs * 10.0).astype(np.int32)
        
    return feats


def extract_domain_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Computes behavioral domain interaction ratios and population normalizations."""
    feats = pd.DataFrame(index=df.index)
    
    if 'amt' in df.columns and 'city_pop' in df.columns:
        feats['amt_to_city_pop_ratio'] = (df['amt'] / (df['city_pop'] + 1.0)).astype(np.float32)
        
    if 'distance_from_home' in df.columns and 'distance_from_last_txn' in df.columns:
        feats['distance_sum'] = (df['distance_from_home'] + df['distance_from_last_txn']).astype(np.float32)
        feats['distance_diff'] = np.abs(df['distance_from_home'] - df['distance_from_last_txn']).astype(np.float32)
        
    if 'user_avg_daily_spend' in df.columns and 'amt' in df.columns:
        feats['amt_to_daily_spend_ratio'] = (df['amt'] / (df['user_avg_daily_spend'] + 1.0)).astype(np.float32)
        
    return feats


class BayesianTargetEncoder:
    """Fold-Safe Nested Bayesian Target Encoder with Empirical Bayes Smoothing.
    
    Formula:
        TE(c) = (n_c * y_bar_c + alpha * p_0) / (n_c + alpha)
        
    Prevents data leakage by calculating inner out-of-fold statistics on the training
    partition and applying global priors to validation and holdout sets.
    """
    
    def __init__(self, target_cols, alpha: float = 50.0, n_splits: int = 5, random_state: int = 42):
        self.target_cols = target_cols
        self.alpha = float(alpha)
        self.n_splits = n_splits
        self.random_state = random_state
        self.global_prior_ = 0.0
        self.encoding_maps_ = {}
        
    def fit_transform_nested(self, df: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Computes double-blind out-of-fold target encodings for the training set."""
        self.global_prior_ = float(np.mean(y))
        encoded_df = pd.DataFrame(index=df.index)
        
        # Initialize full maps for test transformation
        self.encoding_maps_ = {}
        for col in self.target_cols:
            if col not in df.columns:
                continue
            cat_series = df[col].astype(str)
            stats = pd.DataFrame({'cat': cat_series, 'target': y}).groupby('cat')['target'].agg(['count', 'mean'])
            smoothed = (stats['count'] * stats['mean'] + self.alpha * self.global_prior_) / (stats['count'] + self.alpha)
            self.encoding_maps_[col] = smoothed.to_dict()
            
        # Inner CV for training out-of-fold safety
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        for col in self.target_cols:
            if col not in df.columns:
                continue
            out_col = f'te_{col}'
            oof_vals = np.zeros(len(df), dtype=np.float32)
            cat_series = df[col].astype(str).values
            
            for tr_idx, val_idx in skf.split(df, y):
                tr_cats = cat_series[tr_idx]
                tr_y = y[tr_idx]
                
                df_fold = pd.DataFrame({'cat': tr_cats, 'target': tr_y})
                fold_stats = df_fold.groupby('cat')['target'].agg(['count', 'mean'])
                fold_map = (
                    (fold_stats['count'] * fold_stats['mean'] + self.alpha * self.global_prior_) /
                    (fold_stats['count'] + self.alpha)
                ).to_dict()
                
                val_cats = cat_series[val_idx]
                oof_vals[val_idx] = [fold_map.get(c, self.global_prior_) for c in val_cats]
                
            encoded_df[out_col] = oof_vals
            
        return encoded_df
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies global fitted Bayesian encodings to validation or test data."""
        encoded_df = pd.DataFrame(index=df.index)
        for col in self.target_cols:
            if col not in df.columns:
                continue
            out_col = f'te_{col}'
            cat_series = df[col].astype(str).values
            col_map = self.encoding_maps_.get(col, {})
            encoded_df[out_col] = np.array(
                [col_map.get(c, self.global_prior_) for c in cat_series],
                dtype=np.float32
            )
        return encoded_df


def build_feature_matrix(
    df: pd.DataFrame,
    y: np.ndarray = None,
    encoder: BayesianTargetEncoder = None,
    is_train: bool = True
) -> tuple[pd.DataFrame, BayesianTargetEncoder]:
    """Master pipeline constructing the full engineered feature representation.
    
    Combines:
    - Cleaned raw and temporal features.
    - Sub-cent decimal features.
    - Curated 6-key Bayesian target encodings.
    - Domain velocity interactions.
    """
    df = df.copy()
    
    # 1. Decimal decomposition features
    digit_feats = extract_digit_features(df)
    
    # 2. Domain interaction features
    domain_feats = extract_domain_interactions(df)
    
    # 3. Target encoding on curated 6 high-cardinality keys
    te_keys = ['merchant_id', 'category', 'job', 'state', 'payment_method', 'auth_method']
    available_te = [c for c in te_keys if c in df.columns]
    
    if is_train and y is not None:
        if encoder is None:
            encoder = BayesianTargetEncoder(target_cols=available_te, alpha=50.0)
        te_feats = encoder.fit_transform_nested(df, y)
    elif encoder is not None:
        te_feats = encoder.transform(df)
    else:
        te_feats = pd.DataFrame(index=df.index)
        
    # Combine all engineered blocks
    full_feats = pd.concat([df, digit_feats, domain_feats, te_feats], axis=1)
    
    return full_feats, encoder
