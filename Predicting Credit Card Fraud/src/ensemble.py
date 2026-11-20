"""Ensemble Architectures, Convex Direct-AUC Blending, and Meta-Stacking.

Provides:
1. Nelder-Mead Direct-AUC Convex Optimization (Rank 1 Winning Strategy: 0.94866).
2. Super Stacking via L2 Regularized Meta-Learner (Rank 2 Winning Strategy: 0.94864).
3. Percentile Rank Averaging.
4. Production Weight Configurations for Best Submissions.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# ==============================================================================
# VERIFIED OPTIMAL ENSEMBLE WEIGHTS (Phase 8 Best Models)
# ==============================================================================

# Rank 1 Winner: Convex Direct-AUC Blend of 10 Models (Kaggle Public ROC-AUC: 0.94866)
BEST_SUBMISSION_1_WEIGHTS = {
    'P6_XGB_depth2': 0.2821,
    'P7_CAT_D4': 0.2348,
    'P5_Ensemble_V2': 0.1376,
    'P7_LGBM_S999': 0.1265,
    'P7_TE7_LR_6K': 0.1000,
    'P7_XGB_D3': 0.0633,
    'P7_Ensemble_V3': 0.0558,
    'P6_CatBoost_depth3': 0.0000,
    'P6_Ensemble_Best': 0.0000,
    'P7_TE7_BAYES_7K': 0.0000
}

# Rank 2 Winner: Super Stack V4 across 8 Diverse Models (Kaggle Public ROC-AUC: 0.94864)
BEST_SUBMISSION_2_WEIGHTS = {
    'CatBoost_Depth4': 0.2837,
    'XGB_Depth2': 0.2738,
    'TE_LR_6K': 0.2292,
    'LGBM_5Seed_Bag': 0.1091,
    'TE_Bayes_7K': 0.0885,
    'Linear_LogReg_L2': 0.0157,
    'Neural_MLP_Wide': 0.0000,
    'LGBM_S999': 0.0000
}


def direct_auc_convex_blend(preds_matrix: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Optimizes ensemble weights directly on the Wilcoxon-Mann-Whitney ROC-AUC metric.
    
    Uses Nelder-Mead simplex search with softmax parameterization to enforce
    strict convex non-negativity and unit-sum constraints:
        w_i >= 0,  sum(w_i) = 1
        
    Args:
        preds_matrix: 2D numpy array of shape (N_samples, M_models).
        y_true: 1D ground truth binary array of shape (N_samples,).
        
    Returns:
        Optimal 1D weight vector of shape (M_models,).
    """
    n_models = preds_matrix.shape[1]
    
    # Loss objective: negative ROC-AUC
    def objective(logits):
        w = softmax(logits)
        blend = np.dot(preds_matrix, w)
        return -roc_auc_score(y_true, blend)
        
    init_logits = np.zeros(n_models)
    res = minimize(
        objective,
        init_logits,
        method='Nelder-Mead',
        options={'maxiter': 500, 'xatol': 1e-4, 'fatol': 1e-4}
    )
    
    optimal_weights = softmax(res.x)
    return optimal_weights


def rank_average(preds_list: list[np.ndarray], weights: list[float] = None) -> np.ndarray:
    """Combines model prediction arrays using percentile rank averaging."""
    n_models = len(preds_list)
    if weights is None:
        weights = [1.0 / n_models] * n_models
    weights = np.array(weights) / np.sum(weights)
    
    ranked_sum = np.zeros_like(preds_list[0], dtype=np.float64)
    for p, w in zip(preds_list, weights):
        ranks = rankdata(p) / float(len(p))
        ranked_sum += w * ranks
        
    return ranked_sum


def super_stack(
    oof_matrix: np.ndarray,
    y_train: np.ndarray,
    test_matrix: np.ndarray,
    C: float = 1.0
) -> tuple[np.ndarray, np.ndarray, LogisticRegression]:
    """Meta-stacking using L2-regularized Logistic Regression meta-learner."""
    meta_model = LogisticRegression(C=C, penalty='l2', solver='lbfgs', max_iter=1000, random_state=42)
    meta_model.fit(oof_matrix, y_train)
    
    oof_meta_preds = meta_model.predict_proba(oof_matrix)[:, 1]
    test_meta_preds = meta_model.predict_proba(test_matrix)[:, 1]
    
    return oof_meta_preds, test_meta_preds, meta_model


def apply_weighted_blend(
    predictions_dict: dict[str, np.ndarray],
    weights_dict: dict[str, float]
) -> np.ndarray:
    """Applies named weight dictionary to prediction arrays."""
    total_weight = sum(weights_dict.values())
    first_arr = next(iter(predictions_dict.values()))
    blend = np.zeros_like(first_arr, dtype=np.float64)
    
    for name, weight in weights_dict.items():
        if weight > 0.0 and name in predictions_dict:
            blend += weight * predictions_dict[name]
            
    if total_weight > 0.0:
        blend /= total_weight
        
    return blend
