# -*- coding: utf-8 -*-
"""
bnpl_credit_risk.py
===================
Du doan rui ro tin dung (Credit Risk Prediction) cho mo hinh Mua truoc Tra sau (BNPL)
Bai toan phan loai nhi phan tren bo du lieu Home Credit Default Risk (Kaggle).

Cach chay tren PyCharm
----------------------
1. Tao thu muc du an, dat file nay va requirements.txt vao thu muc goc.
2. Tao thu muc  data/  va chep 8 tep CSV cua cuoc thi "Home Credit Default Risk" vao do:
   application_train.csv, application_test.csv, bureau.csv, bureau_balance.csv,
   previous_application.csv, POS_CASH_balance.csv, installments_payments.csv,
   credit_card_balance.csv
3. File > Settings > Project > Python Interpreter: tao venv va chay
   pip install -r requirements.txt
4. Chay thu nhanh: dat FAST_MODE = True (khoang vai phut). Chay day du: FAST_MODE = False.
5. Ket qua (bang CSV, bieu do PNG, mo hinh) duoc ghi vao thu muc  outputs/.

Quy trinh (khop voi Muc 3 cua tieu luan)
----------------------------------------
B1 Nap du lieu  -> B2 Lam sach -> B3 Tao dac trung -> B4 Chia Dev/Test phan tang
-> B5 CV 5 gap (Logistic, RandomForest, XGBoost, LightGBM) -> B6 Hieu chuan isotonic
-> B7 Danh gia Test (+ bootstrap CI) -> B8 Nguong theo chi phi / duong cong phe duyet
-> B9 SHAP -> B10 Ablation, PSI, thang diem.
"""
from __future__ import annotations

import gc
import json
import re
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")  # ve bieu do ra file, khong can giao dien
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore")

# ============================================================================
# CAU HINH
# ============================================================================
SEED = 42
DATA_DIR = Path("data")
OUT_DIR = Path("outputs")

FAST_MODE = False          # True: chi dung mau con de chay thu nhanh
FAST_N = 60_000            # so ho so dung o FAST_MODE
TEST_SIZE = 0.20           # ti le tap Test giu kin
N_FOLDS = 3                # so gap kiem dinh cheo
N_BOOT = 200               # so lan bootstrap cho khoang tin cay
EXCLUDE_PROTECTED = True   # loai bien gioi tinh (CODE_GENDER) khoi mo hinh
GBM_SCALE_POS_WEIGHT = None  # None | "auto": trong so lop cho XGBoost/LightGBM
MODELS_TO_RUN = ["Logistic", "RandomForest", "XGBoost", "LightGBM"]

# Phan tich chi phi phe duyet: k = C_bad / C_good (duyet nham no xau / tu choi khach tot)
COST_RATIO_BASE = 5.0
COST_RATIO_GRID = [3, 5, 8, 10]

# Quy doi thang diem: diem co so tai odds co so, PDO diem thi odds nhan doi
BASE_SCORE, BASE_ODDS, PDO = 600, 30, 20


# ============================================================================
# TIEN ICH CHUNG
# ============================================================================
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def reduce_mem(df: pd.DataFrame) -> pd.DataFrame:
    """Ha kieu du lieu so de tiet kiem RAM."""
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
        elif pd.api.types.is_integer_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def read_csv(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay {path}. Hay chep du lieu Home Credit vao thu muc data/.")
    return reduce_mem(pd.read_csv(path, low_memory=True))


def keep_ids(df: pd.DataFrame, ids, col: str = "SK_ID_CURR") -> pd.DataFrame:
    return df if ids is None else df[df[col].isin(ids)]


def one_hot(df, nan_as_category=True):
    orig_cols = list(df.columns)
    cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, dummy_na=nan_as_category, dtype=np.float32)
    new_cols = [c for c in df.columns if c not in orig_cols]
    return df, new_cols


def aggregate(df: pd.DataFrame, key: str, num_aggs: dict, cat_cols: list, prefix: str) -> pd.DataFrame:
    aggs = dict(num_aggs)
    for c in cat_cols:
        aggs[c] = ["mean"]
    out = df.groupby(key).agg(aggs)
    out.columns = [f"{prefix}_{c}_{s}".upper() for c, s in out.columns]
    return out


def sanitize_columns(cols) -> list:
    """Chuan hoa ten cot (LightGBM khong chap nhan mot so ky tu dac biet)."""
    seen, out = {}, []
    for c in cols:
        s = re.sub(r"[^0-9A-Za-z_]+", "_", str(c)).strip("_")
        if s in seen:
            seen[s] += 1
            s = f"{s}_{seen[s]}"
        else:
            seen[s] = 0
        out.append(s)
    return out


def feature_group(col: str) -> str:
    for p in ("BUREAU", "PREV", "POS", "INST", "CC", "APP"):
        if col.startswith(p + "_"):
            return p
    return "BASE"


# ============================================================================
# B1-B3. NAP DU LIEU, LAM SACH, TAO DAC TRUNG
# ============================================================================
def build_application() -> pd.DataFrame:
    df = read_csv("application_train.csv")
    df = df[df["CODE_GENDER"] != "XNA"]
    if FAST_MODE:
        df = df.sample(FAST_N, random_state=SEED)

    # Lam sach
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(np.int8)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", np.nan)

    # Dac trung tu tao (nhom APP_)
    df["APP_CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["APP_ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["APP_CREDIT_TERM"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["APP_GOODS_CREDIT_RATIO"] = df["AMT_GOODS_PRICE"] / df["AMT_CREDIT"]
    df["APP_AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["APP_EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25
    df["APP_EMPLOYED_AGE_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    df["APP_INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, np.nan)
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["APP_EXT_MEAN"] = ext.mean(axis=1)
    df["APP_EXT_MIN"] = ext.min(axis=1)
    df["APP_EXT_STD"] = ext.std(axis=1)
    df["APP_EXT_WEIGHTED"] = 2 * ext["EXT_SOURCE_1"] + 3 * ext["EXT_SOURCE_2"] + 4 * ext["EXT_SOURCE_3"]
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["APP_DOC_COUNT"] = df[doc_cols].sum(axis=1)
    inq_cols = [c for c in df.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    df["APP_INQ_TOTAL"] = df[inq_cols].sum(axis=1)
    return df.replace([np.inf, -np.inf], np.nan)


def build_bureau(ids) -> pd.DataFrame:
    bureau = keep_ids(read_csv("bureau.csv"), ids)
    bb = read_csv("bureau_balance.csv")
    bb = bb[bb["SK_ID_BUREAU"].isin(bureau["SK_ID_BUREAU"])]
    bb, bb_cat = one_hot(bb)
    bb_aggs = {"MONTHS_BALANCE": ["min", "max", "size"]}
    for c in bb_cat:
        bb_aggs[c] = ["mean"]
    bb_agg = bb.groupby("SK_ID_BUREAU").agg(bb_aggs)
    bb_agg.columns = [f"BB_{c}_{s}".upper() for c, s in bb_agg.columns]
    del bb
    gc.collect()

    bureau = bureau.join(bb_agg, how="left", on="SK_ID_BUREAU")
    bureau, b_cat = one_hot(bureau)
    num_aggs = {
        "DAYS_CREDIT": ["min", "max", "mean"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"],
        "DAYS_CREDIT_ENDDATE": ["min", "max"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean", "max"],
        "AMT_CREDIT_SUM": ["mean", "sum", "max"],
        "AMT_CREDIT_SUM_DEBT": ["mean", "sum"],
        "AMT_CREDIT_SUM_OVERDUE": ["mean", "sum"],
        "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "SK_ID_BUREAU": ["count"],
        "BB_MONTHS_BALANCE_SIZE": ["mean", "sum"],
    }
    for c in [c for c in bureau.columns if c.startswith("BB_")]:
        num_aggs.setdefault(c, ["mean"])
    return aggregate(bureau, "SK_ID_CURR", num_aggs, b_cat, "BUREAU")


def build_previous(ids) -> pd.DataFrame:
    prev = keep_ids(read_csv("previous_application.csv"), ids)
    for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
              "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
        prev[c] = prev[c].replace(365243, np.nan)
    prev["APP_CREDIT_RATIO"] = (prev["AMT_APPLICATION"] / prev["AMT_CREDIT"]).replace([np.inf, -np.inf], np.nan)
    prev, cat = one_hot(prev)
    num_aggs = {
        "AMT_ANNUITY": ["mean", "max"],
        "AMT_APPLICATION": ["mean", "max"],
        "AMT_CREDIT": ["mean", "max"],
        "AMT_DOWN_PAYMENT": ["mean", "max"],
        "AMT_GOODS_PRICE": ["mean", "max"],
        "HOUR_APPR_PROCESS_START": ["mean"],
        "RATE_DOWN_PAYMENT": ["mean", "max"],
        "DAYS_DECISION": ["min", "max", "mean"],
        "CNT_PAYMENT": ["mean", "sum"],
        "APP_CREDIT_RATIO": ["mean", "max"],
        "SK_ID_PREV": ["count"],
    }
    return aggregate(prev, "SK_ID_CURR", num_aggs, cat, "PREV")


def build_pos(ids) -> pd.DataFrame:
    pos = keep_ids(read_csv("POS_CASH_balance.csv"), ids)
    pos["LATE"] = (pos["SK_DPD"] > 0).astype(np.int8)
    pos, cat = one_hot(pos)
    num_aggs = {
        "MONTHS_BALANCE": ["max", "mean", "size"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max", "mean"],
        "LATE": ["mean", "sum"],
    }
    return aggregate(pos, "SK_ID_CURR", num_aggs, cat, "POS")


def build_installments(ids) -> pd.DataFrame:
    ins = keep_ids(read_csv("installments_payments.csv"), ids)
    ins["PAYMENT_PERC"] = (ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
    ins["DPD"] = (ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]).clip(lower=0)
    ins["DBD"] = (ins["DAYS_INSTALMENT"] - ins["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    ins["LATE"] = (ins["DPD"] > 0).astype(np.int8)
    ins["UNDERPAID"] = (ins["PAYMENT_DIFF"] > 0).astype(np.int8)
    num_aggs = {
        "NUM_INSTALMENT_VERSION": ["nunique"],
        "DPD": ["max", "mean", "sum"],
        "DBD": ["max", "mean", "sum"],
        "PAYMENT_PERC": ["mean", "max", "min"],
        "PAYMENT_DIFF": ["mean", "max", "sum"],
        "AMT_INSTALMENT": ["max", "mean", "sum"],
        "AMT_PAYMENT": ["min", "max", "mean", "sum"],
        "DAYS_ENTRY_PAYMENT": ["max", "mean"],
        "LATE": ["mean", "sum"],
        "UNDERPAID": ["mean"],
        "SK_ID_PREV": ["count"],
    }
    return aggregate(ins, "SK_ID_CURR", num_aggs, [], "INST")


def build_credit_card(ids) -> pd.DataFrame:
    cc = keep_ids(read_csv("credit_card_balance.csv"), ids)
    cc["UTILIZATION"] = (cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    cc["ATM_SHARE"] = (cc["AMT_DRAWINGS_ATM_CURRENT"] / cc["AMT_DRAWINGS_CURRENT"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    cc["LATE"] = (cc["SK_DPD"] > 0).astype(np.int8)
    cc, cat = one_hot(cc)
    num_aggs = {
        "MONTHS_BALANCE": ["min", "max", "size"],
        "AMT_BALANCE": ["mean", "max"],
        "AMT_CREDIT_LIMIT_ACTUAL": ["mean", "max"],
        "UTILIZATION": ["mean", "max"],
        "ATM_SHARE": ["mean"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max", "mean"],
        "LATE": ["mean"],
        "AMT_PAYMENT_TOTAL_CURRENT": ["mean"],
        "CNT_DRAWINGS_CURRENT": ["mean", "sum"],
    }
    return aggregate(cc, "SK_ID_CURR", num_aggs, cat, "CC")


def build_dataset():
    """Tra ve (X, y, app_clean). app_clean dung cho EDA."""
    log("B1-B2: nap va lam sach bang hoi so chinh")
    app = build_application()
    app_clean = app.copy()
    ids = set(app["SK_ID_CURR"]) if FAST_MODE else None

    tables = {}
    for name, fn in [("bureau", build_bureau), ("previous", build_previous), ("pos", build_pos),
                     ("installments", build_installments), ("credit_card", build_credit_card)]:
        log(f"B3: tong hop bang lich su: {name}")
        tables[name] = fn(ids)
        gc.collect()

    app = app.set_index("SK_ID_CURR")
    y = app.pop("TARGET").astype(int)
    if EXCLUDE_PROTECTED:
        app = app.drop(columns=["CODE_GENDER"])
    app, _ = one_hot(app)
    X = app
    for t in tables.values():
        X = X.join(t, how="left")
    X = X.replace([np.inf, -np.inf], np.nan)
    X.columns = sanitize_columns(X.columns)
    str_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    if str_cols:
        X = pd.get_dummies(X, columns=str_cols, dummy_na=True, dtype=np.float32)
    X = X.astype(np.float32)
    log(f"Kich thuoc ma tran dac trung: {X.shape[0]:,} dong x {X.shape[1]:,} cot; ti le vo no = {y.mean():.4f}")
    return X, y, app_clean


# ============================================================================
# EDA
# ============================================================================
def eda(app: pd.DataFrame) -> None:
    d = OUT_DIR / "eda"
    d.mkdir(parents=True, exist_ok=True)

    vc = app["TARGET"].value_counts().rename_axis("TARGET").reset_index(name="count").sort_values("TARGET")
    vc["share"] = vc["count"] / vc["count"].sum()
    vc.to_csv(d / "target_distribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Khong vo no (0)", "Vo no (1)"], vc["count"].values, color=["#4C72B0", "#C44E52"])
    for i, (n, s) in enumerate(zip(vc["count"], vc["share"])):
        ax.text(i, n, f"{n:,}\n({s:.2%})", ha="center", va="bottom", fontsize=9)
    ax.set_title("Hinh 4.1. Phan phoi bien muc tieu TARGET")
    ax.set_ylabel("So ho so")
    fig.tight_layout()
    fig.savefig(d / "fig_target_distribution.png", dpi=200)
    plt.close(fig)

    miss = app.isna().mean().sort_values(ascending=False).head(30).rename("missing_share")
    miss.to_csv(d / "top_missing.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    miss.head(20).iloc[::-1].plot.barh(ax=ax, color="#8172B2")
    ax.set_title("Hinh 4.2. 20 bien co ti le thieu cao nhat")
    ax.set_xlabel("Ti le thieu")
    fig.tight_layout()
    fig.savefig(d / "fig_missing_top20.png", dpi=200)
    plt.close(fig)

    for col in ["NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "OCCUPATION_TYPE"]:
        t = app.groupby(col)["TARGET"].agg(["count", "mean"]).rename(columns={"mean": "default_rate"})
        t.sort_values("default_rate", ascending=False).to_csv(d / f"default_rate_by_{col}.csv")
    band = pd.cut(app["APP_AGE_YEARS"], [20, 30, 40, 50, 60, 70])
    t = app.groupby(band)["TARGET"].agg(["count", "mean"]).rename(columns={"mean": "default_rate"})
    t.to_csv(d / "default_rate_by_age_band.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(i) for i in t.index], t["default_rate"], color="#55A868")
    ax.set_title("Hinh 4.3. Ti le vo no theo nhom tuoi")
    ax.set_ylabel("Ti le vo no")
    fig.tight_layout()
    fig.savefig(d / "fig_default_rate_by_age.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, c in zip(axes, ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]):
        data = [app.loc[app["TARGET"] == 0, c].dropna(), app.loc[app["TARGET"] == 1, c].dropna()]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["0", "1"])
        ax.set_title(c)
        ax.set_xlabel("TARGET")
    fig.suptitle("Hinh 4.4. Phan phoi EXT_SOURCE theo TARGET")
    fig.tight_layout()
    fig.savefig(d / "fig_ext_source_boxplot.png", dpi=200)
    plt.close(fig)

    corr = app.select_dtypes("number").corr()["TARGET"].drop("TARGET")
    corr.reindex(corr.abs().sort_values(ascending=False).index).head(25).to_csv(d / "top_correlation_with_target.csv", header=["corr"])


# ============================================================================
# B5. MO HINH
# ============================================================================
def clip5(a):
    return np.clip(a, -5, 5)


def gbm_weight_kwargs(y_tr, kind: str) -> dict:
    if GBM_SCALE_POS_WEIGHT is None:
        return {}
    w = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1) if GBM_SCALE_POS_WEIGHT == "auto" else float(GBM_SCALE_POS_WEIGHT)
    return {"scale_pos_weight": w}


def fit_predict_fold(name, X_tr, y_tr, X_va, y_va, X_te):
    if name == "Logistic":
        model = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clip", FunctionTransformer(clip5)),
            ("clf", LogisticRegression(C=0.1, max_iter=500, class_weight="balanced", solver="lbfgs")),
        ])
        model.fit(X_tr, y_tr)
    elif name == "RandomForest":
        model = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=50,
                                           max_features="sqrt", class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=SEED)),
        ])
        model.fit(X_tr, y_tr)
    elif name == "XGBoost":
        model = xgb.XGBClassifier(
            n_estimators=3000, learning_rate=0.03, max_depth=5, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist",
            eval_metric="auc", early_stopping_rounds=100, n_jobs=-1, random_state=SEED,
            **gbm_weight_kwargs(y_tr, "xgb"))
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    elif name == "LightGBM":
        model = lgb.LGBMClassifier(
            n_estimators=5000, learning_rate=0.02, num_leaves=32, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=0.1, reg_lambda=1.0,
            random_state=SEED, n_jobs=-1, verbose=-1, **gbm_weight_kwargs(y_tr, "lgb"))
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    else:
        raise ValueError(name)
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1], model


def run_cv(name, X_dev, y_dev, X_test):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X_dev))
    p_test = np.zeros(len(X_test))
    models = []
    for k, (tr, va) in enumerate(skf.split(X_dev, y_dev), 1):
        p_va, p_te, m = fit_predict_fold(name, X_dev.iloc[tr], y_dev.iloc[tr], X_dev.iloc[va], y_dev.iloc[va], X_test)
        oof[va] = p_va
        p_test += p_te / N_FOLDS
        if name in ("LightGBM", "Logistic"):
            models.append(m)
        log(f"  {name} gap {k}/{N_FOLDS}: ROC-AUC = {roc_auc_score(y_dev.iloc[va], p_va):.4f}")
        gc.collect()
    return oof, p_test, models


# ============================================================================
# B7. CHI SO DANH GIA
# ============================================================================
def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def rank_metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"ROC_AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p), "PR_AUC": average_precision_score(y, p)}


def bootstrap_ci(y, p, n=N_BOOT, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    aucs, aps = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
        aps.append(average_precision_score(y[idx], p[idx]))
    return {"ROC_AUC_lo": np.percentile(aucs, 2.5), "ROC_AUC_hi": np.percentile(aucs, 97.5),
            "PR_AUC_lo": np.percentile(aps, 2.5), "PR_AUC_hi": np.percentile(aps, 97.5)}


# ============================================================================
# B8. NGUONG PHE DUYET THEO CHI PHI, DECILE, THANG DIEM, PSI
# ============================================================================
def expected_cost(y, p, t, c_bad, c_good=1.0) -> float:
    reject = p >= t
    approved_bad = np.sum((~reject) & (y == 1))
    rejected_good = np.sum(reject & (y == 0))
    return c_bad * approved_bad + c_good * rejected_good


def best_threshold(y, p, c_bad) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    costs = [expected_cost(y, p, t, c_bad) for t in grid]
    return float(grid[int(np.argmin(costs))])


def threshold_analysis(y_dev, oof_cal, y_test, p_test_cal) -> pd.DataFrame:
    y_dev, y_test = np.asarray(y_dev), np.asarray(y_test)
    n_pos, n_neg = y_test.sum(), len(y_test) - y_test.sum()
    rows = []
    for k in COST_RATIO_GRID:
        t = best_threshold(y_dev, oof_cal, k)
        reject = p_test_cal >= t
        approved = ~reject
        cost = expected_cost(y_test, p_test_cal, t, k)
        rows.append({
            "cost_ratio_k": k, "threshold": t,
            "approval_rate": approved.mean(),
            "bad_rate_approved": y_test[approved].mean() if approved.any() else np.nan,
            "bad_capture_rate": (reject & (y_test == 1)).sum() / n_pos,
            "good_rejected_rate": (reject & (y_test == 0)).sum() / n_neg,
            "cost_per_applicant": cost / len(y_test),
            "saving_vs_approve_all": 1 - cost / (k * n_pos),
        })
    return pd.DataFrame(rows)


def approval_curve(y, p) -> pd.DataFrame:
    order = np.argsort(p, kind="mergesort")
    ys = np.asarray(y)[order]
    rows = []
    for a in np.arange(0.05, 1.0001, 0.05):
        m = max(int(round(a * len(ys))), 1)
        rows.append({"approval_rate": round(a, 2), "bad_rate_approved": ys[:m].mean()})
    return pd.DataFrame(rows)


def decile_table(y, p) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    t = df.groupby("decile", observed=True).agg(n=("y", "size"), bad=("y", "sum"), mean_pd=("p", "mean"))
    t["bad_rate"] = t["bad"] / t["n"]
    t["lift"] = t["bad_rate"] / df["y"].mean()
    t["cum_bad_capture"] = t["bad"].cumsum() / t["bad"].sum()
    return t.reset_index()


def to_score(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    return offset + factor * np.log((1 - p) / p)


def psi(expected, actual, bins=10) -> float:
    qs = np.quantile(expected, np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    qs = np.unique(qs)
    e = np.clip(np.histogram(expected, qs)[0] / len(expected), 1e-6, None)
    a = np.clip(np.histogram(actual, qs)[0] / len(actual), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def lr_odds_ratios(pipe, columns) -> pd.DataFrame:
    """He so chuan hoa va odds ratio (moi 1 do lech chuan) cua hoi quy Logistic."""
    names = pipe.named_steps["imp"].get_feature_names_out(np.asarray(columns, dtype=object))
    coef = pipe.named_steps["clf"].coef_.ravel()
    df = pd.DataFrame({"feature": names, "coef_std": coef, "odds_ratio_per_1SD": np.exp(coef)})
    return df.reindex(df["coef_std"].abs().sort_values(ascending=False).index)


def fairness_audit(X_test, y_test, p_cal, t, gender) -> pd.DataFrame:
    """Kiem toan cong bang theo nhom (gioi tinh, nhom tuoi) tai nguong phe duyet t.
    Gioi tinh KHONG la dac trung cua mo hinh; chi dung de kiem toan sau huan luyen."""
    y, p = np.asarray(y_test), np.asarray(p_cal)
    groups = {
        "gioi_tinh": gender.reindex(X_test.index).fillna("Unknown").astype(str).values,
        "nhom_tuoi": pd.cut(X_test["APP_AGE_YEARS"], [0, 30, 40, 50, 60, 120]).astype(str).values,
    }
    rows = []
    for attr, g in groups.items():
        for val in pd.unique(g):
            m = g == val
            if m.sum() < 200:
                continue
            approved = p[m] < t
            rows.append({
                "attribute": attr, "group": val, "n": int(m.sum()),
                "actual_default_rate": y[m].mean(),
                "mean_pd": p[m].mean(),
                "roc_auc": roc_auc_score(y[m], p[m]) if len(np.unique(y[m])) > 1 else np.nan,
                "approval_rate": approved.mean(),
                "bad_rate_approved": y[m][approved].mean() if approved.any() else np.nan,
            })
    out = pd.DataFrame(rows)
    out["approval_ratio_vs_max"] = out.groupby("attribute")["approval_rate"].transform(lambda s: s / s.max())
    return out


# ============================================================================
# VE BIEU DO
# ============================================================================
def plot_curves(results, y_test, best) -> None:
    d = OUT_DIR / "figures"
    d.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    for n, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r["p_test"])
        ax.plot(fpr, tpr, label=f"{n} (AUC = {r['metrics']['ROC_AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Ti le duong tinh gia (FPR)")
    ax.set_ylabel("Ti le duong tinh that (TPR)")
    ax.set_title("Hinh 4.5. Duong cong ROC tren tap Test")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(d / "fig_roc.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for n, r in results.items():
        pr, rc, _ = precision_recall_curve(y_test, r["p_test"])
        ax.plot(rc, pr, label=f"{n} (AP = {r['metrics']['PR_AUC']:.3f})")
    ax.axhline(np.mean(y_test), color="k", ls="--", lw=1, label="Co so (ti le vo no)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Hinh 4.6. Duong cong Precision-Recall tren tap Test")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(d / "fig_pr.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    r = results[best]
    for lab, p in [("Truoc hieu chuan", r["p_test"]), ("Sau hieu chuan", r["p_test_cal"])]:
        fo, mp = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        ax.plot(mp, fo, marker="o", label=lab)
    ax.plot([0, 0.5], [0, 0.5], "k--", lw=1)
    ax.set_xlabel("Xac suat du bao trung binh")
    ax.set_ylabel("Ti le vo no thuc te")
    ax.set_title(f"Hinh 4.7. Duong cong hieu chuan - {best}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "fig_calibration.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    p = r["p_test"]
    y = np.asarray(y_test)
    xs = np.sort(p)
    cdf_bad = np.searchsorted(np.sort(p[y == 1]), xs, side="right") / (y == 1).sum()
    cdf_good = np.searchsorted(np.sort(p[y == 0]), xs, side="right") / (y == 0).sum()
    ax.plot(xs, cdf_bad, label="Nhom xau (TARGET = 1)")
    ax.plot(xs, cdf_good, label="Nhom tot (TARGET = 0)")
    ax.set_title(f"Hinh 4.8. Do thi KS - {best} (KS = {r['metrics']['KS']:.3f})")
    ax.set_xlabel("Xac suat vo no du bao")
    ax.set_ylabel("Ham phan phoi tich luy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "fig_ks.png", dpi=200)
    plt.close(fig)


def plot_business(best, y_dev, oof_cal, y_test, p_test_cal, curve: pd.DataFrame) -> None:
    d = OUT_DIR / "figures"
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(curve["approval_rate"] * 100, curve["bad_rate_approved"] * 100, marker="o")
    ax.axhline(np.mean(y_test) * 100, color="k", ls="--", lw=1, label="Ti le no xau khi duyet toan bo")
    ax.set_xlabel("Ti le phe duyet (%)")
    ax.set_ylabel("Ti le no xau trong nhom duoc duyet (%)")
    ax.set_title(f"Hinh 4.9. Duong cong phe duyet - no xau ({best})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "fig_approval_curve.png", dpi=200)
    plt.close(fig)

    y_dev = np.asarray(y_dev)
    grid = np.unique(np.quantile(oof_cal, np.linspace(0.01, 0.99, 197)))
    fig, ax = plt.subplots(figsize=(6, 5))
    for k in COST_RATIO_GRID:
        costs = [expected_cost(y_dev, oof_cal, t, k) / len(y_dev) for t in grid]
        ax.plot(grid, costs, label=f"k = {k}")
    ax.set_xlabel("Nguong tu choi (PD)")
    ax.set_ylabel("Chi phi ky vong tren moi ho so")
    ax.set_title("Hinh 4.10. Chi phi ky vong theo nguong")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "fig_cost_vs_threshold.png", dpi=200)
    plt.close(fig)


# ============================================================================
# B9-B10. SHAP VA ABLATION
# ============================================================================
def shap_analysis(models, X_test, groups: pd.Series) -> None:
    d = OUT_DIR / "figures"
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_test), size=min(5000, len(X_test)), replace=False)
    Xs = X_test.iloc[idx]
    explainer = shap.TreeExplainer(models[0])
    sv = explainer.shap_values(Xs)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    base = float(np.atleast_1d(explainer.expected_value)[-1])

    plt.figure()
    shap.summary_plot(sv, Xs, max_display=20, show=False)
    plt.title("Hinh 4.11. SHAP summary - LightGBM")
    plt.tight_layout()
    plt.savefig(d / "fig_shap_summary.png", dpi=200)
    plt.close()

    plt.figure()
    shap.summary_plot(sv, Xs, plot_type="bar", max_display=20, show=False)
    plt.title("Hinh 4.12. Tam quan trong dac trung (|SHAP| trung binh)")
    plt.tight_layout()
    plt.savefig(d / "fig_shap_bar.png", dpi=200)
    plt.close()

    imp = pd.Series(np.abs(sv).mean(axis=0), index=Xs.columns, name="mean_abs_shap").sort_values(ascending=False)
    imp.head(50).to_csv(OUT_DIR / "shap_top50_features.csv")
    grp = imp.groupby(groups.reindex(imp.index)).sum()
    grp = (grp / grp.sum()).rename("share_of_total_shap").sort_values(ascending=False)
    grp.to_csv(OUT_DIR / "shap_group_importance.csv")

    try:  # giai thich cuc bo cho ho so rui ro cao nhat trong mau
        i = int(np.argmax(sv.sum(axis=1)))
        expl = shap.Explanation(values=sv[i], base_values=base, data=Xs.iloc[i].values,
                                feature_names=list(Xs.columns))
        plt.figure()
        shap.plots.waterfall(expl, max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(d / "fig_shap_waterfall_example.png", dpi=200, bbox_inches="tight")
        plt.close()
    except Exception as exc:  # noqa: BLE001
        log(f"Khong ve duoc waterfall: {exc}")


def ablation(X_dev, y_dev, X_test, y_test, groups: pd.Series) -> pd.DataFrame:
    X_tr, X_va, y_tr, y_va = train_test_split(X_dev, y_dev, test_size=0.15, stratify=y_dev, random_state=SEED)
    stages = [
        ("Ho so chinh (BASE + APP)", {"BASE", "APP"}),
        ("+ Bureau", {"BASE", "APP", "BUREAU"}),
        ("+ Previous application", {"BASE", "APP", "BUREAU", "PREV"}),
        ("+ POS / Installments / Credit card (toan bo)", {"BASE", "APP", "BUREAU", "PREV", "POS", "INST", "CC"}),
    ]
    rows = []
    for label, gs in stages:
        cols = [c for c in X_dev.columns if groups[c] in gs]
        m = lgb.LGBMClassifier(
            n_estimators=3000, learning_rate=0.05, num_leaves=32, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=0.1, reg_lambda=1.0,
            random_state=SEED, n_jobs=-1, verbose=-1)
        m.fit(X_tr[cols], y_tr, eval_set=[(X_va[cols], y_va)], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        auc = roc_auc_score(y_test, m.predict_proba(X_test[cols])[:, 1])
        rows.append({"feature_set": label, "n_features": len(cols), "test_ROC_AUC": auc})
        log(f"  Ablation [{label}]: {len(cols)} dac trung, ROC-AUC Test = {auc:.4f}")
    out = pd.DataFrame(rows)
    out["delta_vs_previous"] = out["test_ROC_AUC"].diff()
    return out


# ============================================================================
# CHUONG TRINH CHINH
# ============================================================================
def main() -> None:
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, app_clean = build_dataset()
    eda(app_clean)
    gender = app_clean.set_index("SK_ID_CURR")["CODE_GENDER"]
    del app_clean
    gc.collect()

    # B4. Chia Dev/Test phan tang
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    log(f"B4: Dev = {len(X_dev):,} | Test = {len(X_test):,} | ti le vo no Dev = {y_dev.mean():.4f}, Test = {y_test.mean():.4f}")
    groups = pd.Series({c: feature_group(c) for c in X.columns})
    groups.value_counts().rename("n_features").to_csv(OUT_DIR / "feature_group_counts.csv")

    # B5-B7. Huan luyen, hieu chuan, danh gia
    results, lgb_models, lr_models = {}, [], []
    for name in MODELS_TO_RUN:
        log(f"B5: kiem dinh cheo {N_FOLDS} gap - {name}")
        oof, p_test, models = run_cv(name, X_dev, y_dev, X_test)
        if name == "LightGBM":
            lgb_models = models
        if name == "Logistic":
            lr_models = models
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, y_dev)
        p_test_cal, oof_cal = iso.predict(p_test), iso.predict(oof)
        m = rank_metrics(y_test, p_test)
        m.update({
            "OOF_ROC_AUC": roc_auc_score(y_dev, oof),
            "Brier_raw": brier_score_loss(y_test, p_test),
            "Brier_cal": brier_score_loss(y_test, p_test_cal),
            "LogLoss_cal": log_loss(y_test, np.clip(p_test_cal, 1e-6, 1 - 1e-6)),
        })
        m.update(bootstrap_ci(y_test, p_test))
        results[name] = {"oof": oof, "oof_cal": oof_cal, "p_test": p_test, "p_test_cal": p_test_cal,
                         "metrics": m, "iso": iso}
        log(f"  {name}: Test ROC-AUC = {m['ROC_AUC']:.4f} | PR-AUC = {m['PR_AUC']:.4f} | KS = {m['KS']:.4f}")

    table = pd.DataFrame({n: r["metrics"] for n, r in results.items()}).T
    table.round(4).to_csv(OUT_DIR / "model_comparison.csv")
    print("\n=== SO SANH MO HINH (tap Test) ===")
    print(table.round(4).to_string())

    # Chon mo hinh tot nhat theo ROC-AUC OOF tren Dev (khong dung Test de chon)
    best = max(results, key=lambda n: results[n]["metrics"]["OOF_ROC_AUC"])
    log(f"Mo hinh duoc chon (theo OOF ROC-AUC): {best}")
    r = results[best]
    plot_curves(results, y_test, best)

    # B8. Nguong theo chi phi, decile, diem so, PSI
    th = threshold_analysis(y_dev, r["oof_cal"], y_test, r["p_test_cal"])
    th.round(4).to_csv(OUT_DIR / "threshold_analysis.csv", index=False)
    t_base = float(th.loc[th["cost_ratio_k"] == COST_RATIO_BASE, "threshold"].iloc[0])
    fairness_audit(X_test, y_test, r["p_test_cal"], t_base, gender).round(4).to_csv(OUT_DIR / "fairness_audit.csv", index=False)
    if lr_models:
        lr_odds_ratios(lr_models[0], X_dev.columns).head(40).round(4).to_csv(OUT_DIR / "logistic_odds_ratios_top40.csv", index=False)
    curve = approval_curve(y_test, r["p_test_cal"])
    curve.round(4).to_csv(OUT_DIR / "approval_curve.csv", index=False)
    decile_table(y_test, r["p_test_cal"]).round(4).to_csv(OUT_DIR / "decile_table.csv", index=False)
    plot_business(best, y_dev, r["oof_cal"], y_test, r["p_test_cal"], curve)

    scores = to_score(r["p_test_cal"])
    bands = pd.cut(scores, [-np.inf, 450, 500, 550, 600, 650, 700, np.inf])
    sb = pd.DataFrame({"band": bands, "y": np.asarray(y_test)}).groupby("band", observed=True)["y"].agg(["size", "mean"])
    sb.columns = ["n", "bad_rate"]
    sb.round(4).to_csv(OUT_DIR / "score_band_table.csv")
    psi_value = psi(r["oof"], r["p_test"])
    log(f"PSI (OOF Dev vs Test) = {psi_value:.4f}")

    # B9. SHAP tren LightGBM
    if lgb_models:
        log("B9: phan tich SHAP (LightGBM)")
        shap_analysis(lgb_models, X_test, groups)
        joblib.dump({"models": lgb_models, "isotonic": results["LightGBM"]["iso"], "features": list(X.columns)},
                    OUT_DIR / "lightgbm_models.joblib")

    # B10. Ablation
    log("B10: ablation theo nhom du lieu")
    ab = ablation(X_dev, y_dev, X_test, y_test, groups)
    ab.round(4).to_csv(OUT_DIR / "ablation.csv", index=False)

    summary = {
        "n_total": int(len(X)), "n_features": int(X.shape[1]),
        "default_rate": float(y.mean()), "best_model": best, "psi_oof_vs_test": psi_value,
        "metrics": {n: {k: float(v) for k, v in res["metrics"].items()} for n, res in results.items()},
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"Hoan tat. Moi ket qua nam trong thu muc: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
