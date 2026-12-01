"""Member-model training pipeline (extracted from the project notebooks).

Run from the repository root:  python tools/train_run4.py
Writes outputs/member_preds_4.npz (+ optional *_smoke.npz) and a submission CSV.
"""

import gc
import time


# ================= notebook cell 1 =================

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
import rtdl_num_embeddings as rne
import tabm
import catboost as cb
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler, OrdinalEncoder, QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path.cwd()
for cand in [Path.cwd(), *Path.cwd().parents]:
    if (cand / "data" / "train.csv").exists() and (cand / "references").exists():
        ROOT = cand
        break

DATA, SUBS, OUTS = ROOT / "data", ROOT / "submissions", ROOT / "outputs"
SUBS.mkdir(parents=True, exist_ok=True)
OUTS.mkdir(parents=True, exist_ok=True)

FAST_SMOKE = False          # True: 1 fold, ít iteration — chỉ debug
TRAIN_NN = True
TRAIN_TABM = True
N_FOLDS_SMOKE = 1
LGB_ROUNDS = 150 if FAST_SMOKE else 20000
XGB_ROUNDS = 150 if FAST_SMOKE else 20000
BOOST_LR = 0.02
REALMLP_EPOCHS = 2 if FAST_SMOKE else 8
TABM_EPOCHS = 2 if FAST_SMOKE else 6
BATCH = 2048
REFIT_MULT = 1.25
SMOOTH = 20.0
NJOBS = -1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("ROOT   ", ROOT)
print("device ", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
print("FAST_SMOKE", FAST_SMOKE, "| NN", TRAIN_NN, "| TABM", TRAIN_TABM)
assert (DATA / "train.csv").exists(), "Put Kaggle train.csv in data/"

# ================= notebook cell 3 =================

train_df = pd.read_csv(DATA / "train.csv")
test_df = pd.read_csv(DATA / "test.csv")
sample = pd.read_csv(DATA / "sample_submission.csv")
assert sample["id"].equals(test_df["id"])
y_all = train_df["is_fraud"].to_numpy(int)
n_train, n_test = len(train_df), len(test_df)

BOOL_COLS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]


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
print(f"zones train={zones_tr.sum():,} frauds={y_all[zones_tr].sum()} | test={zones_te.sum():,}")


def U(v):
    return (rankdata(v) - 0.5) / len(v)


def Zr(scores, zone_mask):
    r = U(scores).copy()
    r[zone_mask] -= 2.0
    return U(r)


FOLDS_ALL = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_train), y_all))
FOLDS = FOLDS_ALL[:N_FOLDS_SMOKE] if FAST_SMOKE else FOLDS_ALL
fold_ids = np.full(n_train, -1, np.int32)
for f, (_, va) in enumerate(FOLDS):
    fold_ids[va] = f
cover = fold_ids >= 0
print("folds to run:", len(FOLDS), "| covered rows:", int(cover.sum()))

# ================= notebook cell 5 =================

FEATS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
] + BOOL_COLS + ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
NUMS = FEATS[:13]
FLAGS = BOOL_COLS
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km",
          "account_balance_usd", "velocity_score", "merchant_risk_score"]

full = pd.concat([train_df[FEATS], test_df[FEATS]], ignore_index=True)


def key_table(df):
    K = {}
    for c in FEATS:
        K[f"v_{c}"] = df[c].astype(str).values if c in CATS else df[c].values
    for c in FLOATS:
        x = df[c].values
        K[f"cents_{c}"] = (np.round(x * 100) % 100).astype(np.int64)
        K[f"int_{c}"] = np.floor(x).astype(np.int64)
        K[f"ten_{c}"] = np.floor(x / 10).astype(np.int64)
        K[f"dec_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)
    for c in FLOATS:
        i = pd.Series(np.floor(df[c].values).astype(np.int64)).astype(str)
        K[f"l1_{c}"] = (i.str.len() * 10 + i.str[0].astype(int)).values
        K[f"l2_{c}"] = (i.str.len() * 100 + i.str[:2].astype(int)).values
    return K


KEYS = key_table(full)
KNAMES = list(KEYS)
codes = [pd.factorize(pd.Series(KEYS[n]))[0].astype(np.int32) for n in KNAMES]
KMAT = np.column_stack(codes)
NCAT = np.array([c.max() + 1 for c in codes])
del KEYS, codes

RAW = full[NUMS + FLAGS].copy()
for c in CATS:
    RAW[c] = pd.factorize(full[c], sort=True)[0].astype(np.int16)
for c in FLOATS:
    RAW[f"cents_{c}"] = (np.round(full[c].values * 100) % 100).astype(np.int16)
RAWV = RAW.values.astype(np.float32)
CAT_IDX = [list(RAW.columns).index(c) for c in CATS]
print(f"{len(KNAMES)} TE keys, {RAW.shape[1]} raw cols")

# --- joint keys: candidate pairs, G-test keeps the non-additive ones ---
JOINT = [("j_category_risk", ("merchant_category", "merchant_risk_score")),
         ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
         ("j_category_amount", ("merchant_category", "q:amount_usd")),
         ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
         ("j_category_age", ("merchant_category", "customer_age")),
         ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
         ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
         ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
         ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
         ("j_scam_velocity", ("is_ai_generated_scam_attempt", "q:velocity_score")),
         ("j_age_cardage", ("customer_age", "card_age_months")),
         ("j_hour_weekday", ("time_of_day_hour", "day_of_week")),
         ("j_txn_age", ("txn_count_last_24h", "customer_age")),
         ("j_cardtype_amount", ("card_type", "q:amount_usd")),
         ("j_channel_velocity", ("channel", "q:velocity_score")),
         ("j_auth_txn", ("auth_method", "txn_count_last_24h")),
         ("j_device_risk", ("device_type", "q:merchant_risk_score")),
         ("j_category_txn", ("merchant_category", "txn_count_last_24h")),
         ("j_weekday_amount", ("day_of_week", "q:amount_usd")),
         ("j_cardage_amount", ("card_age_months", "q:amount_usd")),
         ("j_foreign_amount", ("is_foreign_transaction", "q:amount_usd")),
         ("j_newmerchant_amount", ("is_new_merchant", "q:amount_usd")),
         ("j_hour_amount", ("time_of_day_hour", "q:amount_usd"))]


def joint_col(df, c):
    return pd.qcut(df[c[2:]], 10, labels=False, duplicates="drop") if c.startswith("q:") else df[c]


def joint_code(df, cols):
    k = np.zeros(len(df), np.int64)
    for c in cols:
        u = pd.factorize(joint_col(df, c))[0]
        k = k * (u.max() + 1) + u
    return pd.factorize(k)[0]


lgt1 = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rows, JCODES = [], {}
for name, cols in JOINT:
    JCODES[name] = joint_code(full, cols).astype(np.int32)
    k = JCODES[name][:n_train]
    add = np.full(n_train, -(len(cols) - 1) * lgt1(y_all.mean()))
    dof = 0
    for c in cols:
        u = pd.factorize(joint_col(full, c))[0][:n_train]
        add += lgt1(np.bincount(u, weights=y_all) / np.bincount(u))[u]
        dof += u.max()
    s, n = np.bincount(k, weights=y_all), np.bincount(k)
    r = np.bincount(k, weights=1 / (1 + np.exp(-add))) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(s > 0, s * np.log(s / (n * r)), 0) + np.where(n > s, (n - s) * np.log((n - s) / (n * (1 - r))), 0)
    rows.append(dict(key=name, cells=(n > 0).sum(), G=2 * g.sum(), df=(n > 0).sum() - 1 - dof))
GT = pd.DataFrame(rows).set_index("key")
GT["kept"] = GT["G"] > 1.2 * GT["df"]
print(GT.round(1).to_string())
USED = list(GT.index[GT["kept"]])
NBASE = KMAT.shape[1]
KMAT = np.column_stack([KMAT] + [JCODES[n] for n in USED])
NCAT = np.append(NCAT, [JCODES[n].max() + 1 for n in USED])
KNAMES += USED
print(f"{len(USED)} joint keys kept -> {len(KNAMES)} keys total")

KCNT = np.column_stack([np.bincount(KMAT[:, j])[KMAT[:, j]] for j in range(KMAT.shape[1])]).astype(np.float32)
CNT = np.column_stack([full[c].map(full[c].value_counts()).values for c in NUMS]).astype(np.float32)
LOGC = np.log1p(KCNT)
ONEHOT = pd.get_dummies(full[CATS].astype(str), dtype=np.float32).values
BASE = np.hstack([full[FLAGS].values.astype(np.float32), ONEHOT])
BASEC = np.hstack([BASE, (LOGC - LOGC.mean(0)) / (LOGC.std(0) + 1e-6)])
del full, RAW

# ================= notebook cell 7 =================

def te_rate(k, t, ncat, prior, smooth):
    s = np.bincount(k, weights=t, minlength=ncat)
    n = np.bincount(k, minlength=ncat)
    return (s + prior * smooth) / (n + smooth)


def te_fold(a, b, smooth=SMOOTH, inner=5, seed=0):
    ya = y_all[a].astype(np.float64)
    Ka, Kb, Kt = KMAT[a], KMAT[b], KMAT[n_train:]
    Ea = np.zeros(Ka.shape, np.float32)
    Eb = np.zeros(Kb.shape, np.float32)
    Et = np.zeros(Kt.shape, np.float32)
    inner_f = list(StratifiedKFold(inner, shuffle=True, random_state=seed).split(np.zeros(len(a)), ya))
    for j in range(KMAT.shape[1]):
        for i, o in inner_f:
            Ea[o, j] = te_rate(Ka[i, j], ya[i], NCAT[j], ya[i].mean(), smooth)[Ka[o, j]]
        r = te_rate(Ka[:, j], ya, NCAT[j], ya.mean(), smooth)
        Eb[:, j], Et[:, j] = r[Kb[:, j]], r[Kt[:, j]]
    return Ea, Eb, Et


ALL = (np.arange(n_train), np.arange(0))
ENC_CACHE = {}


def encodings(f, smooth=SMOOTH):
    if (f, smooth) not in ENC_CACHE:
        ENC_CACHE[(f, smooth)] = te_fold(*(ALL if f == "all" else FOLDS[f]), smooth=smooth)
    return ENC_CACHE[(f, smooth)]


def get_enc(f, smooth):
    # only the default smooth is cached; alt-smooth encodings are computed fresh (RAM)
    if smooth == SMOOTH:
        return encodings(f, smooth)
    return te_fold(*(ALL if f == "all" else FOLDS[f]), smooth=smooth)


t0 = time.time()
_ = encodings(0)
print(f"one fold encoded in {time.time()-t0:.1f}s", flush=True)

OOF, FOLDAVG, REFIT, PRED = {}, {}, {}, {}
GLMZ = {}


def finish(name, oof, foldavg, refit):
    OOF[name], FOLDAVG[name], REFIT[name] = oof, foldavg, refit
    PRED[name] = (rankdata(foldavg) + rankdata(refit)) / (2 * n_test)
    sp = pd.Series(foldavg).corr(pd.Series(refit), method="spearman")
    print(f"==> {name}: foldavg-vs-refit spearman {sp:.4f}", flush=True)


# --- GLM members ---
glm_names = ["glm_te20", "glm_cnt", "glm_c1"]
GLMS = {"glm_te20": (BASE, 0.3), "glm_cnt": (BASEC, 0.3), "glm_c1": (BASE, 1.0)}
oof_g = {n: np.zeros(n_train) for n in glm_names}
pred_g = {n: np.zeros(n_test) for n in glm_names}
refit_g = {}
for f, (a, b) in list(enumerate(FOLDS)) + [("all", ALL)]:
    Ea, Eb, Et = encodings(f)
    lgA = logit(np.clip(Ea, 1e-6, 1 - 1e-6))
    sc = StandardScaler().fit(lgA)
    Za, Zt = sc.transform(lgA), sc.transform(logit(np.clip(Et, 1e-6, 1 - 1e-6)))
    Zb = sc.transform(logit(np.clip(Eb, 1e-6, 1 - 1e-6))) if len(b) else None
    for n, (B, Cc) in GLMS.items():
        Xa, Xt = np.hstack([Za, B[a]]), np.hstack([Zt, B[n_train:]])
        m = LogisticRegression(C=Cc, max_iter=200 if FAST_SMOKE else 1000, tol=1e-7,
                               solver="newton-cholesky").fit(Xa, y_all[a])
        if f == "all":
            refit_g[n] = m.decision_function(Xt)
            GLMZ[(n, "all")] = (m.decision_function(Xa), None, refit_g[n])
            print(f"{n} refit on all {n_train} rows", flush=True)
            continue
        oof_g[n][b] = m.decision_function(np.hstack([Zb, B[b]]))
        GLMZ[(n, f)] = (m.decision_function(Xa), oof_g[n][b], m.decision_function(Xt))
        pred_g[n] += GLMZ[(n, f)][2] / len(FOLDS)
        print(f"{n} fold {f}: AUC {roc_auc_score(y_all[b], oof_g[n][b]):.5f}", flush=True)
    del Ea, Eb, Et, lgA, Za, Zt, Zb, sc
    gc.collect()

for n in glm_names:
    finish(n, oof_g[n], pred_g[n], refit_g[n])

# ================= notebook cell 9 =================

LGB = dict(n_estimators=LGB_ROUNDS, learning_rate=0.03, num_leaves=4,
           min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
           reg_lambda=1.0, max_bin=255, verbose=-1, n_jobs=NJOBS)
XGB = dict(n_estimators=XGB_ROUNDS, learning_rate=0.03, max_depth=2, subsample=0.8,
           colsample_bytree=0.5, min_child_weight=5, reg_lambda=1.0, max_bin=256,
           tree_method="hist", device="cuda" if device.type == "cuda" else "cpu",
           eval_metric="auc", early_stopping_rounds=300, n_jobs=NJOBS)


def fit_tree(kind, Xa, ya, Xb, yb, seed=42):
    if kind == "lgb":
        m = lgb.LGBMClassifier(**{**LGB, "random_state": seed})
        m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="auc", categorical_feature=CAT_IDX,
              callbacks=[lgb.early_stopping(300, verbose=False)])
        return m, m.best_iteration_
    m = xgb.XGBClassifier(**{**XGB, "random_state": seed})
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m, m.best_iteration


def refit_tree(kind, Xa, ya, n_trees, seed=42):
    if kind == "lgb":
        m = lgb.LGBMClassifier(**{**LGB, "n_estimators": n_trees, "random_state": seed})
        return m.fit(Xa, ya, categorical_feature=CAT_IDX)
    P = {k: v for k, v in XGB.items() if k != "early_stopping_rounds"}
    return xgb.XGBClassifier(**{**P, "n_estimators": n_trees}, random_state=seed).fit(Xa, ya)


def run_member(name, kind, use_enc=True, extra_kcnt=True, smooth=SMOOTH):
    oof, pred, its, test = np.zeros(n_train), np.zeros(n_test), [], np.arange(n_train, n_train + n_test)
    kcols = KCNT[:, :NBASE] if extra_kcnt else KCNT
    for f, (a, b) in enumerate(FOLDS):
        parts_a = [RAWV[a]] + ([CNT[a]] if not use_enc else [])
        parts_b = [RAWV[b]] + ([CNT[b]] if not use_enc else [])
        parts_t = [RAWV[test]] + ([CNT[test]] if not use_enc else [])
        if use_enc:
            Ea, Eb, Et = get_enc(f, smooth)
            parts_a += [Ea[:, :NBASE], kcols[a]]
            parts_b += [Eb[:, :NBASE], kcols[b]]
            parts_t += [Et[:, :NBASE], kcols[test]]
        elif extra_kcnt:
            parts_a.append(kcols[a]); parts_b.append(kcols[b]); parts_t.append(kcols[test])
        Xa, Xb, Xt = np.hstack(parts_a), np.hstack(parts_b), np.hstack(parts_t)
        m, it = fit_tree(kind, Xa, y_all[a], Xb, y_all[b])
        its.append(it)
        oof[b] = m.predict_proba(Xb)[:, 1]
        pred += m.predict_proba(Xt)[:, 1] / len(FOLDS)
        print(f"{name} fold {f}: AUC {roc_auc_score(y_all[b], oof[b]):.5f} ({it} trees)", flush=True)
        del Xa, Xb, Xt, m
        gc.collect()
    parts_a = [RAWV[:n_train]] + ([CNT[:n_train]] if not use_enc else [])
    parts_t = [RAWV[n_train:]] + ([CNT[n_train:]] if not use_enc else [])
    if use_enc:
        Ea, _, Et = get_enc("all", smooth)
        parts_a += [Ea[:, :NBASE], kcols[:n_train]]
        parts_t += [Et[:, :NBASE], kcols[n_train:]]
    elif extra_kcnt:
        parts_a.append(kcols[:n_train]); parts_t.append(kcols[n_train:])
    n = int(round(np.mean(its) * REFIT_MULT))
    m = refit_tree(kind, np.hstack(parts_a), y_all, n)
    print(f"{name} refit on all {n_train} rows with {n} trees", flush=True)
    finish(name, oof, pred, m.predict_proba(np.hstack(parts_t))[:, 1])
    del m
    gc.collect()


run_member("lgb_te20", "lgb", use_enc=True)
run_member("xgb_te20", "xgb", use_enc=True)
run_member("lgb_raw", "lgb", use_enc=False, extra_kcnt=False)
run_member("lgb_te50", "lgb", use_enc=True, smooth=50.0)


# --- CatBoost on the same enc view (native categorical support) ---
CB_ITERS = 300 if FAST_SMOKE else 20000


def cb_frame(X):
    d = pd.DataFrame(X)
    for i in CAT_IDX:
        d[i] = d[i].round().astype(np.int64).astype("category")
    return d


def fit_cb(Xa, ya, Xb, yb, seed=42):
    m = cb.CatBoostClassifier(iterations=CB_ITERS, learning_rate=0.03, depth=4,
                              loss_function="Logloss", eval_metric="AUC", early_stopping_rounds=300,
                              random_seed=seed, verbose=False, thread_count=-1,
                              cat_features=CAT_IDX, allow_writing_files=False, used_ram_limit="6Gb")
    m.fit(cb.Pool(cb_frame(Xa), ya, cat_features=CAT_IDX),
          eval_set=cb.Pool(cb_frame(Xb), yb, cat_features=CAT_IDX))
    it = getattr(m, "best_iteration_", None)
    return m, int(it) if it is not None else int(m.tree_count_)


def run_member_cb(name="cb_te", smooth=SMOOTH):
    oof, pred, its = np.zeros(n_train), np.zeros(n_test), []
    test = np.arange(n_train, n_train + n_test)
    kc = KCNT[:, :NBASE]
    for f, (a, b) in enumerate(FOLDS):
        Ea, Eb, Et = get_enc(f, smooth)
        Xa = np.hstack([RAWV[a], Ea[:, :NBASE], kc[a]])
        Xb = np.hstack([RAWV[b], Eb[:, :NBASE], kc[b]])
        Xt = np.hstack([RAWV[test], Et[:, :NBASE], kc[test]])
        m, it = fit_cb(Xa, y_all[a], Xb, y_all[b])
        its.append(it)
        oof[b] = m.predict_proba(cb_frame(Xb))[:, 1]
        pred += m.predict_proba(cb_frame(Xt))[:, 1] / len(FOLDS)
        print(f"{name} fold {f}: AUC {roc_auc_score(y_all[b], oof[b]):.5f} ({it} trees)", flush=True)
        del Xa, Xb, Xt, m
        gc.collect()
    Ea, _, Et = get_enc("all", smooth)
    n = int(round(np.mean(its) * REFIT_MULT))
    m = cb.CatBoostClassifier(iterations=n, learning_rate=0.03, depth=4,
                              loss_function="Logloss", random_seed=42, verbose=False,
                              thread_count=-1, cat_features=CAT_IDX, allow_writing_files=False, used_ram_limit="6Gb")
    m.fit(cb.Pool(cb_frame(np.hstack([RAWV[:n_train], Ea[:, :NBASE], kc[:n_train]])), y_all,
                  cat_features=CAT_IDX))
    print(f"{name} refit on all {n_train} rows with {n} trees", flush=True)
    finish(name, oof, pred, m.predict_proba(cb_frame(np.hstack([RAWV[n_train:], Et[:, :NBASE], kc[n_train:]])))[:, 1])
    del m
    gc.collect()


run_member_cb()

# ================= notebook cell 11 =================

def boost_fit(kind, Xa, ya, za, n_trees=None, Xb=None, yb=None, zb=None):
    if kind == "lgb":
        m = lgb.LGBMClassifier(**{**LGB, "learning_rate": BOOST_LR,
                                  **({"n_estimators": n_trees} if n_trees else {}),
                                  "random_state": 42, "verbose": -1})
        if n_trees:
            return m.fit(Xa, ya, init_score=za, categorical_feature=CAT_IDX), n_trees
        m.fit(Xa, ya, init_score=za, eval_set=[(Xb, yb)], eval_init_score=[zb], eval_metric="auc",
              categorical_feature=CAT_IDX, callbacks=[lgb.early_stopping(300, verbose=False)])
        return m, m.best_iteration_
    P = {**XGB, "learning_rate": BOOST_LR}
    if n_trees:
        P = {k: v for k, v in P.items() if k != "early_stopping_rounds"}
        return xgb.XGBClassifier(**{**P, "n_estimators": n_trees}, random_state=42).fit(
            Xa, ya, base_margin=za), n_trees
    m = xgb.XGBClassifier(**P, random_state=42)
    m.fit(Xa, ya, base_margin=za, eval_set=[(Xb, yb)], base_margin_eval_set=[zb], verbose=False)
    return m, m.best_iteration + 1


def boost_margin(m, X, z, it=None):
    if isinstance(m, lgb.LGBMClassifier):
        return z + m.predict(X, raw_score=True)
    return m.predict(X, base_margin=z, output_margin=True, iteration_range=(0, it) if it else None)


def boost_view(view, idx, E):
    if view == "raw":
        return np.hstack([RAWV[idx], CNT[idx], KCNT[idx]])
    return np.hstack([RAWV[idx], E, KCNT[idx]])


def boost_from_glm(name, kind, view="joint", glm="glm_te20"):
    oof, pred, its, test = np.zeros(n_train), np.zeros(n_test), [], np.arange(n_train, n_train + n_test)
    for f, (a, b) in enumerate(FOLDS):
        Ea, Eb, Et = encodings(f)
        za, zb, zt = GLMZ[(glm, f)]
        Xa, Xb, Xt = (boost_view(view, i, E) for i, E in ((a, Ea), (b, Eb), (test, Et)))
        m, it = boost_fit(kind, Xa, y_all[a], za, Xb=Xb, yb=y_all[b], zb=zb)
        its.append(it)
        oof[b] = boost_margin(m, Xb, zb, it)
        pred += boost_margin(m, Xt, zt, it) / len(FOLDS)
        print(f"{name} fold {f}: GLM {roc_auc_score(y_all[b], zb):.5f} -> boosted "
              f"{roc_auc_score(y_all[b], oof[b]):.5f} ({it} trees)", flush=True)
        del Xa, Xb, Xt, m
        gc.collect()
    Ea, _, Et = encodings("all")
    za, _, zt = GLMZ[(glm, "all")]
    n = int(round(np.mean(its) * REFIT_MULT))
    m, _ = boost_fit(kind, boost_view(view, np.arange(n_train), Ea), y_all, za, n_trees=n)
    print(f"{name} refit on all {n_train} rows with {n} trees", flush=True)
    finish(name, oof, pred, boost_margin(m, boost_view(view, test, Et), zt))
    del m
    gc.collect()


boost_from_glm("glm_boost", "lgb", view="joint", glm="glm_te20")
boost_from_glm("glm_boost_xgb", "xgb", view="joint", glm="glm_te20")
boost_from_glm("glm_boost_c", "lgb", view="joint", glm="glm_cnt")
boost_from_glm("glm_boost_raw", "lgb", view="raw", glm="glm_cnt")

# ================= notebook cell 13 =================

NN_NUM_COLS = NUMS + FLAGS
NN_BASE_TR = train_df[NN_NUM_COLS].to_numpy(np.float32)
NN_BASE_TE = test_df[NN_NUM_COLS].to_numpy(np.float32)
for c in FLOATS:
    cents_tr = (np.asarray(train_df[c] * 100).round().astype(np.int64) % 100)[:, None].astype(np.float32)
    cents_te = (np.asarray(test_df[c] * 100).round().astype(np.int64) % 100)[:, None].astype(np.float32)
    NN_BASE_TR = np.hstack([NN_BASE_TR, cents_tr])
    NN_BASE_TE = np.hstack([NN_BASE_TE, cents_te])
_cat_oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
X_cat_all = (_cat_oe.fit_transform(train_df[CATS].astype(str)).astype(np.int64) + 1)
X_cat_tst = (_cat_oe.transform(test_df[CATS].astype(str)).astype(np.int64) + 1)
cat_cards = [int(X_cat_all[:, i].max()) + 1 for i in range(len(CATS))]
LOGKC = np.log1p(KCNT)


def nn_matrix(idx_rows, E):
    pos_tr = idx_rows < n_train
    base = np.vstack([NN_BASE_TR[idx_rows[pos_tr]], NN_BASE_TE[idx_rows[~pos_tr] - n_train]])
    lg = logit(np.clip(E, 1e-6, 1 - 1e-6))
    return np.hstack([base, lg, LOGKC[idx_rows]])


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
        for s in range(0, len(xn), 2048):
            logits = model(xn[s:s + 2048], xc[s:s + 2048]).squeeze(-1)
            if tabm_mean:
                out.append(torch.sigmoid(logits).mean(dim=1).float().cpu().numpy())
            else:
                out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out)


nn_names = []
if TRAIN_NN:
    nn_names = ["RealMLP"] + (["TabM"] if TRAIN_TABM else [])
    oof_nn = {n: np.zeros(n_train) for n in nn_names}
    pred_nn = {n: np.zeros(n_test) for n in nn_names}
    use_amp = device.type == "cuda"
    crit = nn.BCEWithLogitsLoss()
    idx_te = np.arange(n_train, n_train + n_test)

    for f, (a, b) in enumerate(FOLDS):
        t_f = time.time()
        Ea, Eb, Et = encodings(f)
        raw_tr = nn_matrix(a, Ea)
        raw_va = nn_matrix(b, Eb)
        raw_te = nn_matrix(idx_te, Et)
        rs = RobustScaler().fit(raw_tr)
        qt = QuantileTransformer(n_quantiles=2000, output_distribution="normal", random_state=42 + f).fit(raw_tr)
        Xn_tr = np.clip(np.hstack([rs.transform(raw_tr), qt.transform(raw_tr)]), -8, 8).astype(np.float32)
        Xn_va = np.clip(np.hstack([rs.transform(raw_va), qt.transform(raw_va)]), -8, 8).astype(np.float32)
        Xn_te = np.clip(np.hstack([rs.transform(raw_te), qt.transform(raw_te)]), -8, 8).astype(np.float32)
        y_tr_g = torch.tensor(y_all[a].astype(np.float32), device=device)
        xn_tr_g = torch.tensor(Xn_tr, device=device)
        xc_tr_g = torch.tensor(X_cat_all[a], device=device)
        xn_va_g = torch.tensor(Xn_va, device=device)
        xc_va_g = torch.tensor(X_cat_all[b], device=device)
        xn_te_g = torch.tensor(Xn_te, device=device)
        xc_te_g = torch.tensor(X_cat_tst, device=device)

        best_auc, va_acc, te_acc = -1.0, None, None
        va_list, te_list = [], []
        for seed_off in (0, 1000):
            torch.manual_seed(42 + f + seed_off)
            m1 = RealMLPPeriodicNet(Xn_tr.shape[1], cat_cards).to(device)
            opt1 = torch.optim.AdamW(m1.parameters(), lr=8e-4, weight_decay=5e-3)
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=REALMLP_EPOCHS)
            scaler1 = torch.amp.GradScaler("cuda", enabled=use_amp)
            b_auc, b_va, b_te = -1.0, None, None
            for ep in range(REALMLP_EPOCHS):
                m1.train()
                perm = torch.randperm(len(a), device=device)
                for s in range(0, len(a), BATCH):
                    idx = perm[s:s + BATCH]
                    opt1.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        loss = crit(m1(xn_tr_g[idx], xc_tr_g[idx]), y_tr_g[idx])
                    scaler1.scale(loss).backward()
                    scaler1.step(opt1)
                    scaler1.update()
                sched1.step()
                p_va = predict_batches(m1, xn_va_g, xc_va_g)
                auc = roc_auc_score(y_all[b], p_va)
                if auc > b_auc:
                    b_auc, b_va = auc, p_va
                    b_te = predict_batches(m1, xn_te_g, xc_te_g)
            va_list.append(b_va); te_list.append(b_te)
            best_auc = max(best_auc, b_auc)
            del m1
            if device.type == "cuda":
                torch.cuda.empty_cache()
        oof_nn["RealMLP"][b] = np.mean(va_list, axis=0)
        pred_nn["RealMLP"] += np.mean(te_list, axis=0) / len(FOLDS)
        print(f"Fold {f+1} RealMLP(2seed) best AUC={best_auc:.6f} ({time.time()-t_f:.0f}s)", flush=True)

        if TRAIN_TABM:
            torch.manual_seed(999 + f)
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
                perm = torch.randperm(len(a), device=device)
                for s in range(0, len(a), BATCH):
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
                auc = roc_auc_score(y_all[b], p_va)
                if auc > best_auc2:
                    best_auc2, best_va2 = auc, p_va
                    best_te2 = predict_batches(m2, xn_te_g, xc_te_g, tabm_mean=True)
            oof_nn["TabM"][b] = best_va2
            pred_nn["TabM"] += best_te2 / len(FOLDS)
            print(f"Fold {f+1} TabM    best AUC={best_auc2:.6f} ({time.time()-t_f:.0f}s)", flush=True)
            del m2

        del xn_tr_g, xc_tr_g, y_tr_g, xn_va_g, xc_va_g, xn_te_g, xc_te_g, raw_tr, raw_va, raw_te
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    for n in nn_names:
        OOF[n], FOLDAVG[n] = oof_nn[n], pred_nn[n].copy()
        REFIT[n] = pred_nn[n].copy()
        PRED[n] = rankdata(pred_nn[n]) / n_test
        print(f"  {n:8s} OOF AUC={roc_auc_score(y_all[cover], oof_nn[n][cover]):.6f}")

# ================= notebook cell 15 =================

names = list(OOF.keys())
print("members:", names)
cov_idx = np.where(cover)[0]
y_cov = y_all[cover]

Rm_oof = np.column_stack([U(OOF[n][cover]) for n in names])
Rm_tst = np.column_stack([U(PRED[n]) for n in names])

print("Individual OOF (covered folds)")
for i, n in enumerate(names):
    print(f"  {n:14s} {roc_auc_score(y_cov, OOF[n][cover]):.6f}")


def hill_climb(Rm, yy, iters=100):
    w = np.zeros(Rm.shape[1]); cur = np.zeros(len(yy)); best = 0.0
    for _ in range(iters):
        sc = [roc_auc_score(yy, cur + Rm[:, j]) for j in range(Rm.shape[1])]
        j = int(np.argmax(sc))
        if sc[j] <= best + 1e-7:
            break
        best, cur, w[j] = sc[j], cur + Rm[:, j], w[j] + 1
    return w / w.sum()


def rlogit(r):
    return logit(np.clip(r, 1e-6, 1 - 1e-6))


pos = np.arange(len(cov_idx))
fold_cov = fold_ids[cover]
FOLDS_COV = [(pos[fold_cov != f], pos[fold_cov == f]) for f in sorted(set(fold_cov))]

nested = {"mean": np.zeros(len(cov_idx)), "hill": np.zeros(len(cov_idx)), "stack": np.zeros(len(cov_idx))}
for tr_p, va_p in FOLDS_COV:
    y_tr, y_va = y_all[cov_idx[tr_p]], y_all[cov_idx[va_p]]
    nested["mean"][va_p] = Rm_oof[va_p].mean(1)
    if len(tr_p) == 0:
        nested["hill"][va_p] = nested["mean"][va_p]
        nested["stack"][va_p] = nested["mean"][va_p]
        continue
    w = hill_climb(Rm_oof[tr_p], y_tr)
    nested["hill"][va_p] = Rm_oof[va_p] @ w
    st = LogisticRegression(C=1.0, max_iter=1000, solver="newton-cholesky").fit(rlogit(Rm_oof[tr_p]), y_tr)
    nested["stack"][va_p] = st.decision_function(rlogit(Rm_oof[va_p]))

blend_cv = {k: roc_auc_score(y_cov, v) for k, v in nested.items()}
print("nested blend AUC:", {k: round(v, 6) for k, v in blend_cv.items()})
best = max(blend_cv, key=blend_cv.get)

if best == "mean":
    final_score = Rm_tst.mean(1)
    oof_score = Rm_oof.mean(1)
elif best == "hill":
    w = hill_climb(Rm_oof, y_cov)
    print("hill weights:", {names[i]: round(float(w[i]), 3) for i in range(len(names)) if w[i] > 0})
    final_score = Rm_tst @ w
    oof_score = Rm_oof @ w
else:
    st = LogisticRegression(C=1.0, max_iter=1000, solver="newton-cholesky").fit(rlogit(Rm_oof), y_cov)
    print("stack coefs:", dict(zip(names, np.round(st.coef_[0], 3))))
    final_score = st.decision_function(rlogit(Rm_tst))
    oof_score = st.decision_function(rlogit(Rm_oof))

oof_z = Zr(oof_score, zones_tr[cover])
tst_z = Zr(final_score, zones_te)
print(f"picked={best} | OOF+Zr AUC={roc_auc_score(y_cov, oof_z):.6f}")
assert tst_z[zones_te].max() < tst_z[~zones_te].min()
print("zone sep OK", float(tst_z[zones_te].max()), "<", float(tst_z[~zones_te].min()))

# ================= notebook cell 16 =================

out = SUBS / ("submission_run4_smoke.csv" if FAST_SMOKE else "submission_run4.csv")
pd.DataFrame({"id": sample["id"], "is_fraud": (rankdata(tst_z) - 0.5) / n_test}).to_csv(
    out, index=False, lineterminator="\n")
np.savez(
    OUTS / ("member_preds_4_smoke.npz" if FAST_SMOKE else "member_preds_4.npz"),
    oof=np.column_stack([OOF[n] for n in names]), tst=np.column_stack([PRED[n] for n in names]),
    fold_ids=fold_ids, names=np.array(names), final_oof=oof_z, final_tst=tst_z,
)
print("wrote", out)
print("blend", best, f"OOF+Zr {roc_auc_score(y_cov, oof_z):.6f}")
