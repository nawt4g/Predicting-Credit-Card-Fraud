"""Validation Metrics, Out-of-Fold Evaluation, and Statistical Hypothesis Testing.

Provides:
1. Fast ROC-AUC & Average Precision (PR-AUC) computation.
2. 1,000-iteration Paired Stratified Bootstrap Significance Testing.
3. Unified prediction evaluation suite.
"""

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def fast_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Calculates ROC-AUC using the fast Wilcoxon-Mann-Whitney rank statistic."""
    y_true = np.asarray(y_true).astype(bool)
    n_pos = np.sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(y_score)
    rank_sum_pos = np.sum(ranks[y_true])
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Calculates PR-AUC (Average Precision score)."""
    return float(average_precision_score(y_true, y_score))


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Generates comprehensive evaluation metrics report."""
    return {
        'roc_auc': fast_auc(y_true, y_score),
        'pr_auc': compute_pr_auc(y_true, y_score),
        'log_loss': float(log_loss(y_true, y_score)),
        'brier_score': float(brier_score_loss(y_true, y_score)),
        'mean_prediction': float(np.mean(y_score)),
        'min_prediction': float(np.min(y_score)),
        'max_prediction': float(np.max(y_score))
    }


def run_paired_stratified_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_iterations: int = 1000,
    seed: int = 42
) -> dict:
    """Runs a paired stratified bootstrap test comparing two model prediction vectors.
    
    Returns:
        Dictionary containing mean AUC difference, 95% Confidence Interval,
        and two-sided empirical p-value.
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    
    diffs = np.zeros(n_iterations, dtype=np.float64)
    
    for i in range(n_iterations):
        b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        b_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        boot_idx = np.concatenate([b_pos, b_neg])
        
        auc_a = fast_auc(y_true[boot_idx], pred_a[boot_idx])
        auc_b = fast_auc(y_true[boot_idx], pred_b[boot_idx])
        diffs[i] = auc_a - auc_b
        
    mean_diff = float(np.mean(diffs))
    ci_lower = float(np.percentile(diffs, 2.5))
    ci_upper = float(np.percentile(diffs, 97.5))
    
    # Two-sided empirical p-value
    if mean_diff >= 0:
        p_value = 2.0 * float(np.mean(diffs <= 0))
    else:
        p_value = 2.0 * float(np.mean(diffs >= 0))
    p_value = min(1.0, max(0.0, p_value))
    
    return {
        'mean_diff': mean_diff,
        'ci_95_lower': ci_lower,
        'ci_95_upper': ci_upper,
        'p_value': p_value,
        'is_statistically_significant': bool(p_value < 0.05)
    }
