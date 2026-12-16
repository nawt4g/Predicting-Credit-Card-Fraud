"""Pipeline 1: huấn luyện các mô hình thành phần và lưu dự đoán vào outputs/member_preds_1.npz.

Chạy từ thư mục gốc dự án: python tools/train_run1.py
"""


import gc
import time


# --- Khai báo thư viện và cấu hình ---

from pathlib import Path
import gc
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import rtdl_num_embeddings as rne
import tabm
from scipy import sparse
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer, RobustScaler, StandardScaler, SplineTransformer, OneHotEncoder

warnings.filterwarnings("ignore")

ROOT = Path.cwd()
for cand in [Path.cwd(), *Path.cwd().parents]:
    if (cand / "data" / "train.csv").exists() and (cand / "references").exists():
        ROOT = cand
        break

DATA, SUBS, OUTS = ROOT / "data", ROOT / "submissions", ROOT / "outputs"
SUBS.mkdir(parents=True, exist_ok=True)
OUTS.mkdir(parents=True, exist_ok=True)

FAST_SMOKE = False          # True: chạy 1 fold với ít vòng lặp để kiểm tra nhanh
TRAIN_TABM = True
TRAIN_AUX = True            # huấn luyện mô hình phụ cho velocity_score và log1p(amount_usd)
TRAIN_GLM = True            # huấn luyện mô hình thành phần SplineGLM
TRAIN_GBM = True            # XGB_GBM: cây học phần sai lệch của SplineGLM (cần bật TRAIN_GLM)
USE_REFIT = True            # dự đoán test bằng mô hình fit toàn bộ train với 1,25 lần số vòng tốt nhất trung bình
ENC_SEEDS = 1 if FAST_SMOKE else 3   # kết hợp nhiều seed mã hóa cho LGB_l2t
N_FOLDS = 1 if FAST_SMOKE else 5
LGB_ROUNDS = 80 if FAST_SMOKE else 1500
XGB_ROUNDS = 80 if FAST_SMOKE else 1500
CB_ROUNDS = 80 if FAST_SMOKE else 800
L2T_ROUNDS = 80 if FAST_SMOKE else 30000
D1_ROUNDS = 80 if FAST_SMOKE else 12000
P3_ROUNDS = 80 if FAST_SMOKE else 4000
GBM_ROUNDS = 80 if FAST_SMOKE else 4000
REALMLP_EPOCHS = 2 if FAST_SMOKE else 8
TABM_EPOCHS = 2 if FAST_SMOKE else 6
BATCH = 4096
REFIT_MULT = 1.25

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("ROOT   ", ROOT)
print("device ", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
print("FAST_SMOKE", FAST_SMOKE, "| folds", N_FOLDS, "| AUX", TRAIN_AUX, "| GLM", TRAIN_GLM,
      "| GBM", TRAIN_GBM, "| REFIT", USE_REFIT, "| ENC_SEEDS", ENC_SEEDS)
assert (DATA / "train.csv").exists(), "Put Kaggle train.csv in data/"

# --- Nạp dữ liệu huấn luyện, kiểm tra và tệp mẫu ---

train_df = pd.read_csv(DATA / "train.csv")
test_df = pd.read_csv(DATA / "test.csv")
sample = pd.read_csv(DATA / "sample_submission.csv")
y_all = train_df["is_fraud"].to_numpy(int)
n_train, n_test = len(train_df), len(test_df)
assert sample["id"].equals(test_df["id"])

BOOL_COLS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
CAT_STR = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLOAT6 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km",
          "account_balance_usd", "velocity_score", "merchant_risk_score"]
COUNT_COLS = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km",
              "merchant_risk_score", "velocity_score", "customer_age", "card_age_months"]


def get_zones(df):
    mrs, vel = df["merchant_risk_score"].to_numpy(), df["velocity_score"].to_numpy()
    clean = (
        (df["cvv_retry_count"].to_numpy() == 0)
        & (df["prior_disputes"].to_numpy() == 0)
        & (~df["is_new_merchant"].to_numpy(bool))
        & (~df["is_foreign_transaction"].to_numpy(bool))
        & (~df["used_vpn"].to_numpy(bool))
        & (~df["ip_country_mismatch"].to_numpy(bool))
        & (~df["billing_shipping_mismatch"].to_numpy(bool))
        & (~df["is_ai_generated_scam_attempt"].to_numpy(bool))
    )
    z1 = mrs < 13.1
    z2 = (vel <= 4.1) & (mrs <= 20.0)
    z3 = clean & (vel <= 4.1) & (mrs <= 33.8)
    z4 = clean & (vel <= 6.0) & (mrs <= 25.0)
    return z1 | z2 | z3 | z4


zones_tr, zones_te = get_zones(train_df), get_zones(test_df)
print(
    f"zones train={zones_tr.sum():,} frauds={y_all[zones_tr].sum()} | "
    f"test={zones_te.sum():,}"
)


def U(v):
    return (rankdata(v) - 0.5) / len(v)


def L(v):
    return logit(np.clip(U(v), 1e-6, 1 - 1e-6))


def Zr(scores, zone_mask):
    r = U(scores).copy()
    r[zone_mask] -= 2.0
    return U(r)

# --- Tạo đặc trưng phục vụ các mô hình ---

from itertools import combinations

TOP6 = ["cvv_retry_count", "ip_country_mismatch", "is_foreign_transaction",
        "is_new_merchant", "billing_shipping_mismatch", "auth_method"]
TRI_SPECS = list(combinations(TOP6, 3))          # 20 tổ hợp tương tác ba biến


def digit_keys(d):
    """Extract digit/format keys for the 6 float columns."""
    out = {}
    for c in FLOAT6:
        x = d[c].astype(float)
        i = np.floor(x).astype(np.int64)
        s = pd.Series(i).astype(str)
        out[f"cents_{c}"] = (np.round(x * 100).astype(np.int64) % 100).astype(np.int32)
        out[f"int_{c}"] = i
        out[f"ten_{c}"] = np.floor(x / 10).astype(np.int64)
        out[f"dec_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)
        out[f"lead1_{c}"] = (s.str.len() * 10 + s.str[0].astype(np.int64)).astype(np.int64)
        out[f"lead2_{c}"] = (s.str.len() * 100 + s.str[:2].astype(np.int64)).astype(np.int64)
    return pd.DataFrame(out, index=d.index)


def engineer(df):
    d = df.copy()
    for c in BOOL_COLS:
        d[c] = d[c].astype(np.int32)
    d["fsum"] = sum(d[c] for c in BOOL_COLS) + (d["cvv_retry_count"] > 0).astype(np.int32)
    d["log_amount"] = np.log1p(np.maximum(0.0, d["amount_usd"])).astype(np.float32)
    d["log_hrs"] = np.log1p(np.maximum(0.0, d["hours_since_last_txn"])).astype(np.float32)
    d["log_bal"] = np.log1p(np.maximum(0.0, d["account_balance_usd"])).astype(np.float32)
    d["log_dist"] = np.log1p(np.maximum(0.0, d["distance_from_home_km"])).astype(np.float32)
    d["spend_vel"] = np.log1p(d["amount_usd"] / (d["hours_since_last_txn"] + 0.05)).astype(np.float32)
    d["amt_bal_ratio"] = np.log1p(d["amount_usd"] / (d["account_balance_usd"] + 1.0)).astype(np.float32)
    d["risk_x_vel"] = (d["merchant_risk_score"] * d["velocity_score"] / 100.0).astype(np.float32)
    amt = d["amount_usd"].to_numpy()
    d["amt_cents"] = np.round((amt - np.floor(amt)) * 100).astype(np.int32)
    d["hrs_cents"] = np.round((d["hours_since_last_txn"] - np.floor(d["hours_since_last_txn"])) * 100).astype(np.int32)
    d["mrs_dec"] = np.round((d["merchant_risk_score"] - np.floor(d["merchant_risk_score"])) * 10).astype(np.int32)
    d["vel_dec"] = np.round((d["velocity_score"] - np.floor(d["velocity_score"])) * 10).astype(np.int32)
    d["mrs_lt_131"] = (d["merchant_risk_score"] < 13.1).astype(np.int32)
    d["vel_is_zero"] = (d["velocity_score"] == 0).astype(np.int32)
    d["cat_auth"] = d["merchant_category"].astype(str) + "_" + d["auth_method"].astype(str)
    d["auth_cvv"] = d["auth_method"].astype(str) + "_" + d["cvv_retry_count"].astype(str)
    d["cat_auth_fsum"] = d["cat_auth"] + "_" + d["fsum"].astype(str)
    d["flag_sig"] = (
        d["is_foreign_transaction"].astype(str) + d["is_new_merchant"].astype(str)
        + d["used_vpn"].astype(str) + d["ip_country_mismatch"].astype(str)
        + d["billing_shipping_mismatch"].astype(str) + d["is_ai_generated_scam_attempt"].astype(str)
        + "_" + d["cvv_retry_count"].astype(str)
    )
    d["ctx_cat_age"] = d["merchant_category"].astype(str) + "|" + d["customer_age"].astype(str)
    d["ctx_cat_card_txn"] = (
        d["merchant_category"].astype(str) + "|" + d["card_type"].astype(str)
        + "|" + d["txn_count_last_24h"].astype(str)
    )
    for a, b, c in TRI_SPECS:
        d[f"tri_{a}__{b}__{c}"] = d[a].astype(str) + "|" + d[b].astype(str) + "|" + d[c].astype(str)
    dk = digit_keys(d)
    for c in dk.columns:
        d[c] = dk[c]
    return d


d_tr = engineer(train_df)
d_te = engineer(test_df)

# Đặc trưng tần suất: đếm giá trị trên train và test gộp, không dùng nhãn.
_both = pd.concat([d_tr[COUNT_COLS], d_te[COUNT_COLS]], ignore_index=True)
for c in COUNT_COLS:
    _vc = _both[c].value_counts()
    d_tr["cnt_" + c] = d_tr[c].map(_vc).fillna(0).astype(np.float32)
    d_te["cnt_" + c] = d_te[c].map(_vc).fillna(0).astype(np.float32)
del _both

TE_SPECS = [
    ("merchant_risk_score", 10.0), ("velocity_score", 10.0), ("customer_age", 15.0),
    ("card_age_months", 15.0), ("amount_usd", 200.0), ("hours_since_last_txn", 200.0),
    ("distance_from_home_km", 200.0), ("account_balance_usd", 200.0),
    ("txn_count_last_24h", 20.0), ("cvv_retry_count", 20.0), ("prior_disputes", 20.0),
    ("amt_cents", 30.0), ("hrs_cents", 30.0), ("merchant_category", 20.0),
    ("auth_method", 20.0), ("cat_auth", 15.0), ("auth_cvv", 15.0),
    ("cat_auth_fsum", 20.0), ("flag_sig", 20.0),
    ("ctx_cat_age", 15.0), ("ctx_cat_card_txn", 15.0),
]
for _c in FLOAT6:
    TE_SPECS += [
        (f"cents_{_c}", 20.0), (f"lead1_{_c}", 20.0), (f"lead2_{_c}", 20.0),
        (f"int_{_c}", 50.0), (f"ten_{_c}", 50.0), (f"dec_{_c}", 50.0),
    ]
TE_SPECS += [(f"tri_{a}__{b}__{c}", 20.0) for a, b, c in TRI_SPECS]

te_code_tr, te_code_te, te_ncats = {}, {}, {}
for col, _ in TE_SPECS:
    codes, uniq = pd.factorize(pd.concat([d_tr[col], d_te[col]], ignore_index=True), sort=False)
    te_code_tr[col] = codes[:n_train].astype(np.int32)
    te_code_te[col] = codes[n_train:].astype(np.int32)
    te_ncats[col] = len(uniq)


def fold_te(trn_idx, val_idx, seed):
    y_trn = y_all[trn_idx]
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_in = list(skf_in.split(np.zeros(len(trn_idx)), y_trn))
    p0 = float(y_trn.mean())
    lp0 = float(logit(np.clip(p0, 1e-6, 1 - 1e-6)))
    out_tr = np.zeros((len(trn_idx), len(TE_SPECS)), np.float32)
    out_va = np.zeros((len(val_idx), len(TE_SPECS)), np.float32)
    out_te = np.zeros((n_test, len(TE_SPECS)), np.float32)
    for j, (col, alpha) in enumerate(TE_SPECS):
        k_max = te_ncats[col]
        cf = te_code_tr[col][trn_idx]
        oof_p = np.zeros(len(trn_idx), np.float32)
        for f_tr, f_va in folds_in:
            cnt = np.bincount(cf[f_tr], minlength=k_max).astype(np.float64)
            sm = np.bincount(cf[f_tr], weights=y_trn[f_tr], minlength=k_max).astype(np.float64)
            rate = (sm + alpha * p0) / (cnt + alpha)
            oof_p[f_va] = rate[cf[f_va]]
        out_tr[:, j] = (logit(np.clip(oof_p, 1e-6, 1 - 1e-6)) - lp0).astype(np.float32)
        cnt_f = np.bincount(cf, minlength=k_max).astype(np.float64)
        sm_f = np.bincount(cf, weights=y_trn, minlength=k_max).astype(np.float64)
        rate_f = (sm_f + alpha * p0) / (cnt_f + alpha)
        out_va[:, j] = (logit(np.clip(rate_f[te_code_tr[col][val_idx]], 1e-6, 1 - 1e-6)) - lp0).astype(np.float32)
        out_te[:, j] = (logit(np.clip(rate_f[te_code_te[col]], 1e-6, 1 - 1e-6)) - lp0).astype(np.float32)
    return out_tr, out_va, out_te


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_ids = np.zeros(n_train, np.int32)
for i, (_, va) in enumerate(skf.split(d_tr, y_all)):
    fold_ids[va] = i
folds_to_run = list(range(N_FOLDS)) if N_FOLDS < 5 else list(range(5))
print("feature rows", n_train, n_test, "| TE keys", len(TE_SPECS))

# --- Chia fold và mã hóa đặc trưng ---

TREE_BASE = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
    "fsum", "log_amount", "log_hrs", "log_bal", "log_dist", "spend_vel", "amt_bal_ratio",
    "risk_x_vel", "amt_cents", "hrs_cents", "mrs_dec", "vel_dec", "mrs_lt_131", "vel_is_zero",
] + ["cnt_" + c for c in COUNT_COLS] + BOOL_COLS

NN_NUM = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
    "fsum", "log_amount", "log_hrs", "log_bal", "log_dist", "spend_vel", "amt_bal_ratio",
    "risk_x_vel", "amt_cents", "hrs_cents",
] + ["cnt_" + c for c in COUNT_COLS] + BOOL_COLS
NN_CAT = CAT_STR + [
    "customer_age", "card_age_months", "time_of_day_hour", "day_of_week",
    "cvv_retry_count", "prior_disputes", "txn_count_last_24h", "mrs_dec", "vel_dec",
    "cat_auth", "auth_cvv",
]

AUX_NAMES = ["aux_velocity", "aux_log_amount"]
AUX_TARGETS = [("velocity_score", "raw"), ("amount_usd", "log1p")]
AUX_CACHE = {}


def fold_aux(trn_idx, val_idx, seed):
    out_tr = np.zeros((len(trn_idx), 2), np.float32)
    out_va = np.zeros((len(val_idx), 2), np.float32)
    out_te = np.zeros((n_test, 2), np.float32)
    y_trn = y_all[trn_idx]
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_in = list(skf_in.split(np.zeros(len(trn_idx)), y_trn))
    for j, (tcol, how) in enumerate(AUX_TARGETS):
        fcols = [c for c in TREE_BASE if c != tcol]
        tv = d_tr[tcol].to_numpy(np.float64)
        tt = d_te[tcol].to_numpy(np.float64)
        if how == "log1p":
            tv = np.log1p(np.maximum(tv, 0.0))
            tt = np.log1p(np.maximum(tt, 0.0))
        A_tr = d_tr.iloc[trn_idx][fcols]
        A_va = d_tr.iloc[val_idx][fcols]
        A_te = d_te[fcols]
        for a, b in folds_in:
            reg = lgb.LGBMRegressor(
                n_estimators=200, num_leaves=15, learning_rate=0.05,
                min_child_samples=100, reg_lambda=5.0, verbose=-1,
                n_jobs=-1, random_state=seed,
            )
            reg.fit(A_tr.iloc[a], tv[trn_idx][a])
            out_tr[b, j] = reg.predict(A_tr.iloc[b])
            if len(val_idx):
                out_va[:, j] += reg.predict(A_va) / 5.0
            out_te[:, j] += reg.predict(A_te) / 5.0
    return out_tr, out_va, out_te


def get_aux(fold, trn_idx, val_idx):
    if fold not in AUX_CACHE:
        AUX_CACHE[fold] = fold_aux(trn_idx, val_idx, seed=42 + fold)
    return AUX_CACHE[fold]


def pack(idx, te, aux, source, cat_idx):
    base = (d_tr.iloc[idx] if source == "train" else d_te).loc[:, TREE_BASE].reset_index(drop=True)
    X = base.copy()
    for j, (col, _) in enumerate(TE_SPECS):
        X[f"te_{col}"] = te[:, j]
    for j, nm in enumerate(AUX_NAMES):
        X[nm] = aux[:, j]
    for c in CAT_STR:
        cats = pd.Categorical(d_tr.iloc[cat_idx][c]).categories
        src = d_tr.iloc[idx][c] if source == "train" else d_te[c]
        X[c] = pd.Categorical(src.to_numpy(), categories=cats)
    return X


def to_xgb(frame):
    z = frame.copy()
    for c in CAT_STR:
        z[c] = z[c].cat.codes.astype(np.int32)
    return z.to_numpy(np.float32)


def glm_design_fit(dA, teA, auxA):
    def prep_nums(d):
        z = d[NN_NUM].astype(np.float64).reset_index(drop=True).copy()
        for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn"):
            z[c] = np.log1p(z[c].clip(lower=0))
        return z

    zA = prep_nums(dA)
    sc_n = StandardScaler().fit(zA)
    spl = SplineTransformer(n_knots=8, degree=3, knots="quantile").fit(sc_n.transform(zA))
    oh_c = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit(dA[CAT_STR].astype(str))
    small = [c for c in NN_NUM if dA[c].nunique() <= 100]
    oh_s = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=True).fit(dA[small])
    sc_a = StandardScaler().fit(auxA)
    sc_t = StandardScaler().fit(teA)   # te_* đã là log-odds từ fold_te

    def build(d, te, aux):
        z = sc_n.transform(prep_nums(d))
        flags = d[BOOL_COLS].to_numpy(np.float32)
        return sparse.hstack([
            sparse.csr_matrix(z),
            sparse.csr_matrix(flags),
            sparse.csr_matrix(sc_a.transform(aux)),
            oh_c.transform(d[CAT_STR].astype(str)),
            sparse.csr_matrix(spl.transform(z)),
            oh_s.transform(d[small]),
            sparse.csr_matrix(sc_t.transform(te)),
        ]).tocsr()

    return build


tree_names = ["LGB_l3", "XGB_d2", "LGB_l2t", "XGB_d1", "CB_d4", "LGB_p3"]
glm_names = ["SplineGLM"] if TRAIN_GLM else []
gbm_names = ["XGB_GBM"] if (TRAIN_GLM and TRAIN_GBM) else []
n_tree = len(tree_names)
oof_tree = np.zeros((n_train, n_tree), np.float32)
test_tree = np.zeros((n_test, n_tree), np.float64)
oof_glm = np.zeros((n_train, len(glm_names)), np.float32)
test_glm = np.zeros((n_test, len(glm_names)), np.float64)
oof_gbm = np.zeros((n_train, len(gbm_names)), np.float32)
test_gbm = np.zeros((n_test, len(gbm_names)), np.float64)
ITER = {n: [] for n in tree_names}      # lưu số vòng tốt nhất từng fold để huấn luyện lại
t0 = time.time()
for fold in folds_to_run:
    trn_idx = np.where(fold_ids != fold)[0]
    val_idx = np.where(fold_ids == fold)[0]
    y_trn, y_val = y_all[trn_idx], y_all[val_idx]
    te_tr, te_va, te_te = fold_te(trn_idx, val_idx, seed=42 + fold)

    if TRAIN_AUX:
        aux_tr, aux_va, aux_te = get_aux(fold, trn_idx, val_idx)
    else:
        aux_tr = np.zeros((len(trn_idx), 2), np.float32)
        aux_va = np.zeros((len(val_idx), 2), np.float32)
        aux_te = np.zeros((n_test, 2), np.float32)

    X_tr = pack(trn_idx, te_tr, aux_tr, "train", trn_idx)
    X_va = pack(val_idx, te_va, aux_va, "train", trn_idx)
    X_te = pack(np.arange(n_test), te_te, aux_te, "test", trn_idx)
    cat_features = CAT_STR
    X_tr_np, X_va_np, X_te_np = to_xgb(X_tr), to_xgb(X_va), to_xgb(X_te)
    xgb_device = "cuda" if device.type == "cuda" else "cpu"

    # --- Mô hình 0: LightGBM với 3 lá ---
    m0 = lgb.LGBMClassifier(
        n_estimators=LGB_ROUNDS, num_leaves=3, max_depth=2, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.6, min_child_samples=200, max_bin=1024,
        objective="binary", n_jobs=-1, verbose=-1, random_state=42 + fold,
    )
    m0.fit(X_tr, y_trn, eval_set=[(X_va, y_val)], categorical_feature=cat_features,
           callbacks=[lgb.early_stopping(80, verbose=False)])
    oof_tree[val_idx, 0] = m0.predict_proba(X_va)[:, 1]
    test_tree[:, 0] += m0.predict_proba(X_te)[:, 1] / len(folds_to_run)
    ITER["LGB_l3"].append(m0.best_iteration_ or LGB_ROUNDS)

    # --- Mô hình 1: XGBoost độ sâu 2 ---
    m1 = xgb.XGBClassifier(
        n_estimators=XGB_ROUNDS, max_depth=2, learning_rate=0.04, max_bin=1024,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=50,
        reg_alpha=2.0, reg_lambda=10.0,
        tree_method="hist", device=xgb_device,
        eval_metric="auc", n_jobs=-1, random_state=42 + fold, early_stopping_rounds=80,
        objective="binary:logistic",
    )
    m1.fit(X_tr_np, y_trn, eval_set=[(X_va_np, y_val)], verbose=False)
    oof_tree[val_idx, 1] = m1.predict_proba(X_va_np)[:, 1]
    test_tree[:, 1] += m1.predict_proba(X_te_np)[:, 1] / len(folds_to_run)
    ITER["XGB_d2"].append(m1.best_iteration + 1)

    # --- Mô hình 2: LightGBM tinh chỉnh, kết hợp nhiều seed mã hóa ---
    oof_l2 = np.zeros(len(val_idx), np.float32)
    tst_l2 = np.zeros(n_test, np.float64)
    it_l2 = 0.0
    for s in range(ENC_SEEDS):
        if s == 0:
            te_b = (te_tr, te_va, te_te)
            Xb_tr, Xb_va, Xb_te = X_tr, X_va, X_te
        else:
            tb_tr, tb_va, tb_te = fold_te(trn_idx, val_idx, seed=42 + fold + 1000 * s)
            te_b = (tb_tr, tb_va, tb_te)
            Xb_tr = pack(trn_idx, tb_tr, aux_tr, "train", trn_idx)
            Xb_va = pack(val_idx, tb_va, aux_va, "train", trn_idx)
            Xb_te = pack(np.arange(n_test), tb_te, aux_te, "test", trn_idx)
        mb = lgb.LGBMClassifier(
            n_estimators=L2T_ROUNDS, num_leaves=2, learning_rate=0.03,
            min_child_samples=455, subsample=0.979, subsample_freq=1,
            colsample_bytree=0.486, reg_lambda=22.85,
            objective="binary", n_jobs=-1, verbose=-1, random_state=42 + fold + s,
        )
        mb.fit(Xb_tr, y_trn, eval_set=[(Xb_va, y_val)], categorical_feature=cat_features,
               callbacks=[lgb.early_stopping(400, verbose=False)])
        oof_l2 += mb.predict_proba(Xb_va)[:, 1] / ENC_SEEDS
        tst_l2 += mb.predict_proba(Xb_te)[:, 1] / ENC_SEEDS
        it_l2 += (mb.best_iteration_ or L2T_ROUNDS) / ENC_SEEDS
        if s > 0:
            del Xb_tr, Xb_va, Xb_te, tb_tr, tb_va, tb_te, mb
            gc.collect()
    oof_tree[val_idx, 2] = oof_l2
    test_tree[:, 2] += tst_l2 / len(folds_to_run)
    ITER["LGB_l2t"].append(it_l2)

    # --- Mô hình 3: XGBoost độ sâu 1, mô hình hóa hiệu ứng cộng ---
    m3 = xgb.XGBClassifier(
        n_estimators=D1_ROUNDS, max_depth=1, learning_rate=0.08, max_bin=256,
        subsample=0.8, colsample_bytree=0.5, min_child_weight=20,
        tree_method="hist", device=xgb_device,
        eval_metric="auc", n_jobs=-1, random_state=42 + fold, early_stopping_rounds=400,
        objective="binary:logistic",
    )
    m3.fit(X_tr_np, y_trn, eval_set=[(X_va_np, y_val)], verbose=False)
    oof_tree[val_idx, 3] = m3.predict_proba(X_va_np)[:, 1]
    test_tree[:, 3] += m3.predict_proba(X_te_np)[:, 1] / len(folds_to_run)
    ITER["XGB_d1"].append(m3.best_iteration + 1)

    # --- Mô hình 4: CatBoost độ sâu 4 ---
    X_tr_cb = X_tr.copy()
    X_va_cb = X_va.copy()
    X_te_cb = X_te.copy()
    for c in cat_features:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)
    try:
        m4 = cb.CatBoostClassifier(
            iterations=CB_ROUNDS, depth=4, learning_rate=0.05, l2_leaf_reg=8.0,
            loss_function="Logloss", eval_metric="AUC", random_seed=42 + fold,
            verbose=False, early_stopping_rounds=40, thread_count=-1,
            task_type="CPU",
        )
        m4.fit(X_tr_cb, y_trn, eval_set=(X_va_cb, y_val), cat_features=cat_features, use_best_model=True)
        oof_tree[val_idx, 4] = m4.predict_proba(X_va_cb)[:, 1]
        test_tree[:, 4] += m4.predict_proba(X_te_cb)[:, 1] / len(folds_to_run)
        ITER["CB_d4"].append((m4.get_best_iteration() or CB_ROUNDS) + 1)
    except Exception as exc:
        print("CatBoost failed, skip fold", fold, exc)
        ITER["CB_d4"].append(CB_ROUNDS)
    del X_tr_cb, X_va_cb, X_te_cb

    # --- Mô hình 5: LightGBM 4 lá với max_bin=255 ---
    m5 = lgb.LGBMClassifier(
        n_estimators=P3_ROUNDS, num_leaves=4, learning_rate=0.03,
        min_child_samples=100, max_bin=255, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.5, reg_lambda=1.0,
        objective="binary", n_jobs=-1, verbose=-1, random_state=42 + fold,
    )
    m5.fit(X_tr, y_trn, eval_set=[(X_va, y_val)], categorical_feature=cat_features,
           callbacks=[lgb.early_stopping(300, verbose=False)])
    oof_tree[val_idx, 5] = m5.predict_proba(X_va)[:, 1]
    test_tree[:, 5] += m5.predict_proba(X_te)[:, 1] / len(folds_to_run)
    ITER["LGB_p3"].append(m5.best_iteration_ or P3_ROUNDS)

    # --- SplineGLM và logit OOF bên trong làm điểm khởi tạo cho GLM-boost ---
    if TRAIN_GLM:
        dA = d_tr.iloc[trn_idx].reset_index(drop=True)
        dB = d_tr.iloc[val_idx].reset_index(drop=True)
        dT = d_te.reset_index(drop=True)
        build = glm_design_fit(dA, te_tr, aux_tr)
        DA, DB, DT = build(dA, te_tr, aux_tr), build(dB, te_va, aux_va), build(dT, te_te, aux_te)
        glm = LogisticRegression(C=0.1, max_iter=2000, tol=1e-5).fit(DA, y_trn)
        oof_glm[val_idx, 0] = glm.predict_proba(DB)[:, 1]
        test_glm[:, 0] += glm.predict_proba(DT)[:, 1] / len(folds_to_run)

        if gbm_names:
            # Tạo logit OOF bằng 3 fold bên trong phần train để tránh rò rỉ vào init_score.
            za = np.zeros(len(trn_idx), np.float64)
            pos = np.arange(len(trn_idx))
            for a, b in StratifiedKFold(3, shuffle=True, random_state=100 + fold).split(pos, y_trn):
                lm = LogisticRegression(C=0.1, max_iter=2000, tol=1e-5).fit(DA[a], y_trn[a])
                za[b] = lm.decision_function(DA[b])
            zb = glm.decision_function(DB)
            zt = glm.decision_function(DT)
            gbm = xgb.XGBClassifier(
                n_estimators=GBM_ROUNDS, max_depth=2, learning_rate=0.03, max_bin=256,
                subsample=0.8, colsample_bytree=0.6, min_child_weight=20, reg_lambda=5.0,
                tree_method="hist", device=xgb_device,
                eval_metric="auc", n_jobs=-1, random_state=42 + fold, early_stopping_rounds=150,
                objective="binary:logistic",
            )
            gbm.fit(X_tr_np, y_trn, base_margin=za.astype(np.float32),
                    eval_set=[(X_va_np, y_val)], base_margin_eval_set=[zb.astype(np.float32)],
                    verbose=False)
            oof_gbm[val_idx, 0] = expit(gbm.predict(X_va_np, base_margin=zb.astype(np.float32), output_margin=True))
            test_gbm[:, 0] += expit(gbm.predict(X_te_np, base_margin=zt.astype(np.float32), output_margin=True)) / len(folds_to_run)
            ITER["XGB_GBM"] = ITER.get("XGB_GBM", []) + [gbm.best_iteration + 1]
            del gbm, za, zb, zt
        del DA, DB, DT, glm, build, dA, dB, dT

    msg = "  ".join(
        f"{tree_names[i]}={roc_auc_score(y_val, oof_tree[val_idx, i]):.5f}"
        for i in range(n_tree) if oof_tree[val_idx, i].std() > 0
    )
    if TRAIN_GLM:
        msg += f"  SplineGLM={roc_auc_score(y_val, oof_glm[val_idx, 0]):.5f}"
        if gbm_names:
            msg += f"  XGB_GBM={roc_auc_score(y_val, oof_gbm[val_idx, 0]):.5f}"
    print(f"Fold {fold+1}/{N_FOLDS} | {msg} | {time.time()-t0:.0f}s total", flush=True)
    del m0, m1, m3, m4, m5, X_tr, X_va, X_te, X_tr_np, X_va_np, X_te_np
    gc.collect()

if N_FOLDS < 5:
    cover = np.isin(fold_ids, folds_to_run)
    print("SMOKE OOF on", cover.sum(), "rows")
    y_eval, oof_eval = y_all[cover], oof_tree[cover]
else:
    y_eval, oof_eval = y_all, oof_tree

for i, name in enumerate(tree_names):
    if oof_eval[:, i].std() == 0:
        continue
    print(f"  {name:8s} OOF AUC={roc_auc_score(y_eval, oof_eval[:, i]):.6f} AP={average_precision_score(y_eval, oof_eval[:, i]):.6f}")
if TRAIN_GLM:
    _cov = np.isin(fold_ids, folds_to_run)
    print(f"  SplineGLM OOF AUC={roc_auc_score(y_all[_cov], oof_glm[_cov, 0]):.6f}")
    if gbm_names:
        print(f"  XGB_GBM  OOF AUC={roc_auc_score(y_all[_cov], oof_gbm[_cov, 0]):.6f}")

# --- Huấn luyện lại trên toàn bộ dữ liệu để dự đoán test ---

if USE_REFIT:
    t_refit = time.time()
    all_idx = np.arange(n_train)
    empty_idx = np.array([], dtype=np.int64)
    te_ftr, _, te_fte = fold_te(all_idx, empty_idx, seed=777)
    if TRAIN_AUX:
        aux_ftr, _, aux_fte = fold_aux(all_idx, empty_idx, seed=777)
    else:
        aux_ftr = np.zeros((n_train, 2), np.float32)
        aux_fte = np.zeros((n_test, 2), np.float32)
    Xf_tr = pack(all_idx, te_ftr, aux_ftr, "train", all_idx)
    Xf_te = pack(np.arange(n_test), te_fte, aux_fte, "test", all_idx)
    Xf_tr_np, Xf_te_np = to_xgb(Xf_tr), to_xgb(Xf_te)
    y_full = y_all

    # --- Huấn luyện lại 5 mô hình cây trên toàn bộ tập train ---
    n_it = {n: int(round(np.mean(ITER[n]) * REFIT_MULT)) for n in tree_names if ITER.get(n)}
    print("refit rounds:", n_it)

    m = lgb.LGBMClassifier(
        n_estimators=n_it["LGB_l3"], num_leaves=3, max_depth=2, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.6, min_child_samples=200, max_bin=1024,
        objective="binary", n_jobs=-1, verbose=-1, random_state=777,
    )
    m.fit(Xf_tr, y_full, categorical_feature=CAT_STR)
    test_tree[:, 0] = m.predict_proba(Xf_te)[:, 1]
    print(f"refit LGB_l3  {n_it['LGB_l3']} rounds | {time.time()-t_refit:.0f}s", flush=True)

    m = xgb.XGBClassifier(
        n_estimators=n_it["XGB_d2"], max_depth=2, learning_rate=0.04, max_bin=1024,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=50,
        reg_alpha=2.0, reg_lambda=10.0,
        tree_method="hist", device=xgb_device,
        eval_metric="auc", n_jobs=-1, random_state=777, objective="binary:logistic",
    )
    m.fit(Xf_tr_np, y_full, verbose=False)
    test_tree[:, 1] = m.predict_proba(Xf_te_np)[:, 1]
    print(f"refit XGB_d2  {n_it['XGB_d2']} rounds | {time.time()-t_refit:.0f}s", flush=True)

    m = lgb.LGBMClassifier(
        n_estimators=n_it["LGB_l2t"], num_leaves=2, learning_rate=0.03,
        min_child_samples=455, subsample=0.979, subsample_freq=1,
        colsample_bytree=0.486, reg_lambda=22.85,
        objective="binary", n_jobs=-1, verbose=-1, random_state=777,
    )
    m.fit(Xf_tr, y_full, categorical_feature=CAT_STR)
    test_tree[:, 2] = m.predict_proba(Xf_te)[:, 1]
    print(f"refit LGB_l2t {n_it['LGB_l2t']} rounds | {time.time()-t_refit:.0f}s", flush=True)

    m = xgb.XGBClassifier(
        n_estimators=n_it["XGB_d1"], max_depth=1, learning_rate=0.08, max_bin=256,
        subsample=0.8, colsample_bytree=0.5, min_child_weight=20,
        tree_method="hist", device=xgb_device,
        eval_metric="auc", n_jobs=-1, random_state=777, objective="binary:logistic",
    )
    m.fit(Xf_tr_np, y_full, verbose=False)
    test_tree[:, 3] = m.predict_proba(Xf_te_np)[:, 1]
    print(f"refit XGB_d1  {n_it['XGB_d1']} rounds | {time.time()-t_refit:.0f}s", flush=True)

    Xf_tr_cb = Xf_tr.copy()
    Xf_te_cb = Xf_te.copy()
    for c in CAT_STR:
        Xf_tr_cb[c] = Xf_tr_cb[c].astype(str)
        Xf_te_cb[c] = Xf_te_cb[c].astype(str)
    m = cb.CatBoostClassifier(
        iterations=n_it["CB_d4"], depth=4, learning_rate=0.05, l2_leaf_reg=8.0,
        loss_function="Logloss", eval_metric="AUC", random_seed=777,
        verbose=False, thread_count=-1, task_type="CPU",
    )
    m.fit(Xf_tr_cb, y_full, cat_features=CAT_STR)
    test_tree[:, 4] = m.predict_proba(Xf_te_cb)[:, 1]
    print(f"refit CB_d4   {n_it['CB_d4']} rounds | {time.time()-t_refit:.0f}s", flush=True)

    m = lgb.LGBMClassifier(
        n_estimators=n_it["LGB_p3"], num_leaves=4, learning_rate=0.03,
        min_child_samples=100, max_bin=255, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.5, reg_lambda=1.0,
        objective="binary", n_jobs=-1, verbose=-1, random_state=777,
    )
    m.fit(Xf_tr, y_full, categorical_feature=CAT_STR)
    test_tree[:, 5] = m.predict_proba(Xf_te)[:, 1]
    print(f"refit LGB_p3  {n_it['LGB_p3']} rounds | {time.time()-t_refit:.0f}s", flush=True)
    del Xf_tr_cb, Xf_te_cb, Xf_tr, Xf_te, Xf_tr_np, Xf_te_np   # giải phóng khoảng 1 GB bộ nhớ trước khi fit lại GLM
    gc.collect()

    # --- Huấn luyện lại SplineGLM trên toàn bộ tập train ---
    if TRAIN_GLM:
        d_full = d_tr.reset_index(drop=True)
        build_f = glm_design_fit(d_full, te_ftr, aux_ftr)
        DA_f = build_f(d_full, te_ftr, aux_ftr)
        DT_f = build_f(d_te.reset_index(drop=True), te_fte, aux_fte)
        glm_f = LogisticRegression(C=0.1, max_iter=2000, tol=1e-5).fit(DA_f, y_full)
        test_glm[:, 0] = glm_f.predict_proba(DT_f)[:, 1]
        del DA_f, DT_f, glm_f, build_f, d_full
        print(f"refit SplineGLM | {time.time()-t_refit:.0f}s", flush=True)

    del te_ftr, te_fte, aux_ftr, aux_fte, m
    gc.collect()
    print(f"full refit done in {(time.time()-t_refit)/60:.1f} min")
else:
    print("USE_REFIT=False: test predictions stay as fold averages")

# --- Huấn luyện mạng nơ-ron RealMLP và TabM ---

oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
X_cat_all = (oe.fit_transform(d_tr[NN_CAT].astype(str)).astype(np.int64) + 1)
X_cat_tst = (oe.transform(d_te[NN_CAT].astype(str)).astype(np.int64) + 1)
cat_cards = [int(X_cat_all[:, i].max()) + 1 for i in range(len(NN_CAT))]
X_base_tr = d_tr[NN_NUM].to_numpy(np.float32)
X_base_te = d_te[NN_NUM].to_numpy(np.float32)


class RealMLPPeriodicNet(nn.Module):
    def __init__(self, n_num, cards, d_emb=8, d_hid=256):
        super().__init__()
        self.num_emb = rne.PeriodicEmbeddings(
            n_num, d_embedding=d_emb, n_frequencies=16, frequency_init_scale=0.04, activation=True, lite=True,
        )
        self.cat_embs = nn.ModuleList([nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cards])
        in_dim = n_num * d_emb + n_num + sum(e.embedding_dim for e in self.cat_embs)
        self.drop_in = nn.Dropout(0.1)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_hid), nn.LayerNorm(d_hid), nn.SiLU())
        self.block1 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(0.35), nn.Linear(d_hid, d_hid))
        self.block2 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(0.35), nn.Linear(d_hid, d_hid))
        self.head = nn.Sequential(nn.LayerNorm(d_hid), nn.SiLU(), nn.Linear(d_hid, 1))
        self.skip = nn.Linear(in_dim, 1)

    def forward(self, xn, xc):
        en = self.num_emb(xn).flatten(1)
        ec = torch.cat([emb(xc[:, i]) for i, emb in enumerate(self.cat_embs)], dim=1)
        x = self.drop_in(torch.cat([xn, en, ec], dim=1))
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return (self.head(h) + self.skip(x)).squeeze(-1)


def predict_batches(model, xn, xc, tabm_mean=False):
    model.eval()
    out = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for s in range(0, len(xn), 8192):
            logits = model(xn[s:s + 8192], xc[s:s + 8192]).squeeze(-1)
            if tabm_mean:
                out.append(torch.sigmoid(logits).mean(dim=1).float().cpu().numpy())
            else:
                out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out)


n_nn = 2 if TRAIN_TABM else 1
nn_names = ["RealMLP"] + (["TabM"] if TRAIN_TABM else [])
oof_nn = np.zeros((n_train, n_nn), np.float32)
test_nn = np.zeros((n_test, n_nn), np.float64)
use_amp = device.type == "cuda"

for fold in folds_to_run:
    t_f = time.time()
    trn_idx = np.where(fold_ids != fold)[0]
    val_idx = np.where(fold_ids == fold)[0]
    y_trn = y_all[trn_idx].astype(np.float32)
    y_val = y_all[val_idx]
    te_tr, te_va, te_te = fold_te(trn_idx, val_idx, seed=42 + fold)
    if TRAIN_AUX and fold in AUX_CACHE:
        aux_tr, aux_va, aux_te = AUX_CACHE[fold]
    elif TRAIN_AUX:
        aux_tr, aux_va, aux_te = fold_aux(trn_idx, val_idx, seed=42 + fold)
    else:
        aux_tr = np.zeros((len(trn_idx), 2), np.float32)
        aux_va = np.zeros((len(val_idx), 2), np.float32)
        aux_te = np.zeros((n_test, 2), np.float32)
    raw_tr = np.hstack([X_base_tr[trn_idx], te_tr, aux_tr])
    raw_va = np.hstack([X_base_tr[val_idx], te_va, aux_va])
    raw_te = np.hstack([X_base_te, te_te, aux_te])

    rs = RobustScaler()
    rs_tr = rs.fit_transform(raw_tr).astype(np.float32)
    rs_va = rs.transform(raw_va).astype(np.float32)
    rs_te = rs.transform(raw_te).astype(np.float32)
    rs_tr = rs_tr / np.sqrt(1.0 + (rs_tr / 3.0) ** 2)
    rs_va = rs_va / np.sqrt(1.0 + (rs_va / 3.0) ** 2)
    rs_te = rs_te / np.sqrt(1.0 + (rs_te / 3.0) ** 2)
    qt = QuantileTransformer(n_quantiles=2000, output_distribution="normal", random_state=42 + fold)
    qt_tr = np.clip(qt.fit_transform(raw_tr), -5, 5).astype(np.float32)
    qt_va = np.clip(qt.transform(raw_va), -5, 5).astype(np.float32)
    qt_te = np.clip(qt.transform(raw_te), -5, 5).astype(np.float32)
    Xn_tr = np.hstack([rs_tr, qt_tr]).astype(np.float32)
    Xn_va = np.hstack([rs_va, qt_va]).astype(np.float32)
    Xn_te = np.hstack([rs_te, qt_te]).astype(np.float32)

    xn_tr_g = torch.tensor(Xn_tr, device=device)
    xc_tr_g = torch.tensor(X_cat_all[trn_idx], device=device)
    y_tr_g = torch.tensor(y_trn, device=device)
    xn_va_g = torch.tensor(Xn_va, device=device)
    xc_va_g = torch.tensor(X_cat_all[val_idx], device=device)
    xn_te_g = torch.tensor(Xn_te, device=device)
    xc_te_g = torch.tensor(X_cat_tst, device=device)

    torch.manual_seed(42 + fold)
    m1 = RealMLPPeriodicNet(Xn_tr.shape[1], cat_cards).to(device)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=8e-4, weight_decay=5e-3)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=REALMLP_EPOCHS)
    crit = nn.BCEWithLogitsLoss()
    scaler1 = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_auc, best_va, best_te = -1.0, None, None
    for ep in range(REALMLP_EPOCHS):
        m1.train()
        perm = torch.randperm(len(trn_idx), device=device)
        for s in range(0, len(trn_idx), BATCH):
            idx = perm[s:s + BATCH]
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = crit(m1(xn_tr_g[idx], xc_tr_g[idx]), y_tr_g[idx])
            scaler1.scale(loss).backward()
            scaler1.step(opt1)
            scaler1.update()
        sched1.step()
        p_va = predict_batches(m1, xn_va_g, xc_va_g)
        auc = roc_auc_score(y_val, p_va)
        if auc > best_auc:
            best_auc, best_va = auc, p_va
            best_te = predict_batches(m1, xn_te_g, xc_te_g)
    oof_nn[val_idx, 0] = best_va
    test_nn[:, 0] += best_te / len(folds_to_run)
    print(f"Fold {fold+1} RealMLP best AUC={best_auc:.6f} ({time.time()-t_f:.0f}s)")

    if TRAIN_TABM:
        torch.manual_seed(999 + fold)
        num_emb2 = rne.PeriodicEmbeddings(
            Xn_tr.shape[1], d_embedding=8, n_frequencies=16, frequency_init_scale=0.04, activation=True, lite=True,
        )
        m2 = tabm.TabM.make(
            n_num_features=Xn_tr.shape[1], num_embeddings=num_emb2, cat_cardinalities=cat_cards,
            d_out=1, k=16, n_blocks=3, d_block=192, dropout=0.25,
        ).to(device)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=3e-3)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=TABM_EPOCHS)
        scaler2 = torch.amp.GradScaler("cuda", enabled=use_amp)
        best_auc2, best_va2, best_te2 = -1.0, None, None
        for ep in range(TABM_EPOCHS):
            m2.train()
            perm = torch.randperm(len(trn_idx), device=device)
            for s in range(0, len(trn_idx), BATCH):
                idx = perm[s:s + BATCH]
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = m2(xn_tr_g[idx], xc_tr_g[idx]).squeeze(-1)
                    loss = crit(out, y_tr_g[idx].unsqueeze(1).expand_as(out))
                scaler2.scale(loss).backward()
                scaler2.step(opt2)
                scaler2.update()
            sched2.step()
            p_va = predict_batches(m2, xn_va_g, xc_va_g, tabm_mean=True)
            auc = roc_auc_score(y_val, p_va)
            if auc > best_auc2:
                best_auc2, best_va2 = auc, p_va
                best_te2 = predict_batches(m2, xn_te_g, xc_te_g, tabm_mean=True)
        oof_nn[val_idx, 1] = best_va2
        test_nn[:, 1] += best_te2 / len(folds_to_run)
        print(f"Fold {fold+1} TabM    best AUC={best_auc2:.6f} ({time.time()-t_f:.0f}s)")
        del m2

    del xn_tr_g, xc_tr_g, y_tr_g, xn_va_g, xc_va_g, xn_te_g, xc_te_g, m1
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

cover = np.isin(fold_ids, folds_to_run)
for i, name in enumerate(nn_names):
    print(f"  {name:8s} OOF AUC={roc_auc_score(y_all[cover], oof_nn[cover, i]):.6f}")

# --- Kết hợp dự đoán và đánh giá bằng OOF ---

names = tree_names + glm_names + gbm_names + nn_names
oof_all = np.column_stack([oof_tree, oof_glm, oof_gbm, oof_nn])
tst_all = np.column_stack([test_tree, test_glm, test_gbm, test_nn])
cover = np.isin(fold_ids, folds_to_run)
y_c = y_all[cover]
z_c = zones_tr[cover]

print("Individual OOF (covered folds)")
aucs = []
for i, name in enumerate(names):
    if oof_all[cover, i].std() == 0:
        aucs.append(-1.0)
        continue
    a = roc_auc_score(y_c, oof_all[cover, i])
    aucs.append(a)
    print(f"  {name:8s} {a:.6f}")

L_oof = np.column_stack([L(oof_all[cover, i]) for i in range(len(names))])
L_tst = np.column_stack([L(tst_all[:, i]) for i in range(len(names))])

rank_oof = np.mean([U(oof_all[cover, i]) for i in range(len(names))], axis=0)
rank_tst = np.mean([U(tst_all[:, i]) for i in range(len(names))], axis=0)

if N_FOLDS == 5:
    oof_lr = np.zeros(n_train)
    tst_lr = np.zeros(n_test)
    L_oof_full = np.column_stack([L(oof_all[:, i]) for i in range(len(names))])
    for f in range(5):
        tr_m, va_m = fold_ids != f, fold_ids == f
        meta = LogisticRegression(C=0.2, max_iter=400)
        meta.fit(L_oof_full[tr_m], y_all[tr_m])
        oof_lr[va_m] = meta.predict_proba(L_oof_full[va_m])[:, 1]
        tst_lr += meta.predict_proba(L_tst)[:, 1] / 5.0
    stack_oof, stack_tst = oof_lr[cover], tst_lr
else:
    w = np.clip(np.array(aucs) - 0.5, 1e-6, None)
    w = w / w.sum()
    stack_oof = expit(L_oof @ w)
    stack_tst = expit(L_tst @ w)

cands = {
    "rank_mean": (rank_oof, rank_tst),
    "logit_stack": (stack_oof, stack_tst),
}
order = np.argsort(aucs)[::-1]
best_i, second_i = int(order[0]), int(order[1])
print("extrapolate pair:", names[best_i], "vs", names[second_i])
l_best, l_sec = L(oof_all[cover, best_i]), L(oof_all[cover, second_i])
gap = l_best - l_sec
cap = np.quantile(np.abs(gap[~z_c]), 0.99) if (~z_c).any() else np.quantile(np.abs(gap), 0.99)
best_alpha, best_a = 0.0, -1.0
for alpha in np.linspace(0.0, 0.8, 17):
    sc = Zr(l_best + alpha * np.clip(gap, -cap, cap), z_c)
    a = roc_auc_score(y_c, sc)
    if a > best_a:
        best_a, best_alpha = a, float(alpha)
print(f"OOF-chosen alpha={best_alpha:.2f} (after Zr) AUC={best_a:.6f}")

l_best_t, l_sec_t = L(tst_all[:, best_i]), L(tst_all[:, second_i])
gap_t = l_best_t - l_sec_t
cap_t = np.quantile(np.abs(gap_t[~zones_te]), 0.99)
cands["extrap"] = (
    Zr(l_best + best_alpha * np.clip(gap, -cap, cap), z_c),
    Zr(l_best_t + best_alpha * np.clip(gap_t, -cap_t, cap_t), zones_te),
)

# Hill-climbing trên thứ hạng (Caruana và cộng sự, 2004); dùng OOF lồng nhau khi chạy đủ 5 fold.
Rmat_oof = np.column_stack([U(oof_all[:, i]) for i in range(len(names))])
Rmat_tst = np.column_stack([U(tst_all[:, i]) for i in range(len(names))])


def _hill(Rm, yv, max_steps=30):
    kk = Rm.shape[1]
    counts = np.zeros(kk)
    blend = np.zeros(len(yv))
    best = -1.0
    for step in range(max_steps):
        sc = [roc_auc_score(yv, (blend * step + Rm[:, j]) / (step + 1)) for j in range(kk)]
        j = int(np.argmax(sc))
        if sc[j] <= best + 1e-7:
            break
        best = sc[j]
        counts[j] += 1
        blend = (blend * step + Rm[:, j]) / (step + 1)
    w = counts / counts.sum() if counts.sum() else np.full(kk, 1.0 / kk)
    return w, blend


if N_FOLDS == 5:
    hc_oof = np.zeros(n_train)
    for f in range(5):
        tr_m, va_m = fold_ids != f, fold_ids == f
        w_f, _ = _hill(Rmat_oof[tr_m], y_all[tr_m])
        hc_oof[va_m] = Rmat_oof[va_m] @ w_f
    w_h, _ = _hill(Rmat_oof, y_all)
    cands["hill_rank"] = (hc_oof[cover], Rmat_tst @ w_h)
    print("hill weights:", {names[i]: round(float(w_h[i]), 3) for i in range(len(names)) if w_h[i] > 0})
else:
    w_h, blend_h = _hill(Rmat_oof[cover], y_c)
    cands["hill_rank"] = (blend_h, Rmat_tst @ w_h)

print("After Zr on train zones (OOF rows):")
picked_name, picked_auc = None, -1.0
picked_test = None
for name, (oof_s, tst_s) in cands.items():
    oof_z = Zr(oof_s, z_c) if name != "extrap" else oof_s
    tst_z = Zr(tst_s, zones_te) if name != "extrap" else tst_s
    a = roc_auc_score(y_c, oof_z)
    print(f"  {name:12s} OOF+Zr AUC={a:.6f}")
    if a > picked_auc:
        picked_name, picked_auc, picked_test = name, a, tst_z

assert picked_test[zones_te].max() < picked_test[~zones_te].min()
print("picked", picked_name, picked_auc)
print("zone sep OK", float(picked_test[zones_te].max()), "<", float(picked_test[~zones_te].min()))

# --- Lưu dự đoán OOF, test và tệp nộp ---

out = SUBS / ("submission_run1_smoke.csv" if FAST_SMOKE else "submission_run1.csv")
pd.DataFrame({"id": sample["id"], "is_fraud": picked_test}).to_csv(out, index=False, lineterminator="\n")
np.savez(
    OUTS / "member_preds_1.npz",
    oof_all=oof_all, tst_all=tst_all, fold_ids=fold_ids, names=np.array(names),
)
print("wrote", out)
print("OOF+Zr", picked_name, f"{picked_auc:.6f}")
print("Upload this CSV on Kaggle. run1: + LGB_p3 (Part-3 recipe) + hill_rank candidate (oh_v tested and reverted: hurt SplineGLM).")
