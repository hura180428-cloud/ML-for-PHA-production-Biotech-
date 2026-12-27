"""
Data were collected from Professor Kim Beom Soo's papers
Strain: Paracoccus LL1
predict PHA content (% DCW) from initial C/N, carbon cource, and experimental mode ( flask/ fermnenter), and fermentation conditions
"""
import datetime
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.base import clone
from sklearn.linear_model import Ridge
USE_LAZYPREDICT = False        # False: skip LazyPredict, grid-search the fixed TOP3 directly | True: enable LazyPredict
TOP3 = ["ExtraTreesRegressor", "GradientBoostingRegressor", "RandomForestRegressor"]   # models used when LazyPredict is off
if USE_LAZYPREDICT:
    try:
        from lazypredict.Supervised import LazyRegressor
    except ImportError:
        raise SystemExit("Missing library: run  pip install lazypredict  and try again.")
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
XLSX = Path(r"D:\PHA_collection\PHA_data_collection.xlsx")
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# 1. DATA LOADING + CLEANING
# ----------------------------------------------------------------------------
SOURCE_MAP = {
    "(glucose:xylose:cellobiose = 7:1.5:1.5 w/w)": "mixed_sugar",
    "defatted Chlorella biomass": "chlorella",
    "Glucose": "glucose", "glucose": "glucose",
    "lignocellulosic biomass": "lignocellulose",
    "Cooking oil": "cooking_oil",
    "1-4 butanediol": "BDO", "Teraphtalic": "TPA", "Succinic": "succinic", "Adipic": "adipic",
}


# Carbon-source classes: by-products / waste (cheap, preferred) vs pure chemicals (expensive).
# COST_INDEX is a RELATIVE cost factor (assumption, not a market price) - adjust to your real costs.
WASTE = {"chlorella": "by-product (defatted Chlorella biomass)",
         "glycerol": "by-product (biodiesel)",
         "lignocellulose": "agricultural by-product (corn stover / corn cob)",
         "cooking_oil": "waste (used cooking oil)",
         "PLA": "plastic waste (hydrolysed PLA)", "PBS": "plastic waste (hydrolysed PBS)",
         "PBAT": "plastic waste (hydrolysed PBAT)"}
COST_INDEX = {s: 1.0 for s in WASTE}                       # by-products / waste
PURE_COST = 3.0                                            # pure chemicals: ~3x more expensive (assumption)


# Ordinal encoding of the carbon source: by-products / waste (preferred) get the lowest codes, pure chemicals follow.
# The order WITHIN each group is a provisional choice - change it if you have another criterion.
SOURCE_ORDER = {s: i for i, s in enumerate(
    ["lignocellulose", "chlorella", "glycerol", "cooking_oil", "PLA", "PBS", "PBAT",          # by-products / waste
     "glucose", "mixed_sugar", "succinic", "adipic", "LA", "BDO", "TPA", "S+B", "S+T+B"], 1)}  # pure chemicals


def source_cost(s):
    return COST_INDEX.get(s, PURE_COST)


def parse_ratio(v):
    """Initial C/N -> (C, N). Excel auto-converted some cells such as '20/1', '10:1', '50:1' into times / dates; decode them back:
       - datetime.time(h, m)        -> h : m                 (e.g. 10:01 -> 10:1)
       - datetime (format [h]:mm)   -> (days*24 + hours) : m (e.g. 1900-01-02 02:01 -> 50:1)
       - date serial number (> 1000)-> day / month           (e.g. 46042 = 20-Jan -> 20/1)
    """
    if isinstance(v, datetime.datetime):
        if v.year == 1900:
            return float(v.day * 24 + v.hour), float(v.minute)
        return float(v.day), float(v.month)
    if isinstance(v, datetime.time):
        return float(v.hour), float(v.minute)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 1000:
        d = datetime.datetime(1899, 12, 30) + datetime.timedelta(days=float(v))
        return float(d.day), float(d.month)
    s = str(v).strip().strip("()")
    if s == "20/0/5":                                   # typo for '20/0.5'
        return 20.0, 0.5
    m = re.fullmatch(r"([\d.]+)\s*[/:]\s*([\d.]+)", s)
    if m:
        return float(m[1]), float(m[2])
    if re.fullmatch(r"[\d.]+", s):          # a single number => C, N = 1
        return float(s), 1.0
    return np.nan, np.nan


def load_clean():
    raw = pd.read_excel(XLSX, header=0).iloc[1:]          # drop the sub-header row
    raw.columns = ["t", "source", "csw", "N", "CN", "DCW", "size", "vol", "rpm", "DO", "OD",
                   "PHA", "PHAc", "asta", "HV", "link"]
    num = lambda s: pd.to_numeric(s, errors="coerce")
    d = pd.DataFrame(index=raw.index)
    d["time_h"] = num(raw.t)
    d["source"] = raw.source.map(lambda x: SOURCE_MAP.get(str(x).strip(), str(x).strip()))   # strip stray whitespace
    cn = raw.CN.map(parse_ratio)
    ratio = cn.map(lambda x: x[0] / x[1])                  # C/N as written in the sheet
    d["N0"] = num(raw.N).fillna(cn.map(lambda x: x[1]))    # initial (NH4)2SO4, g/L
    d["C0"] = ratio * d.N0                                 # initial carbon, g/L
    d["CN"] = d.C0 / d.N0
    # experiment mode (ordinal): flask = 0, fermenter 2.5 L = 1, fermenter 5 L = 2
    d["mode"] = raw["size"].map(lambda s: np.nan if not isinstance(s, str) else (0 if "Flask" in s else (1 if "2.5" in s else 2)))
    d["volume_L"] = num(raw.vol)
    d["rpm"] = num(raw.rpm)                                # fermenters controlled by DO > 20%: rpm left blank
    d.loc[d.rpm.isna(), "rpm"] = 300.0                     # (all other fermenters run at 300 rpm)
    d["DCW"], d["PHA_gL"] = num(raw.DCW), num(raw.PHA)
    d["C_resid"] = num(raw.csw)                                    # residual carbon at time t (g/L)
    d["C_consumed"] = (d.C0 - d.C_resid).clip(lower=0)             # carbon consumed (g/L); NaN if not measured
    d["C_cons_frac"] = (d.C_consumed / d.C0).clip(upper=1)         # fraction consumed (0-1)
    # target: PHA content (% DCW) taken as-is from the file; missing / '-' cells stay blank and are dropped (never imputed)
    d["PHA_content"] = num(raw.PHAc)
    # experiment group = same carbon source, C0, N0, equipment => replicates + the time series
    d["group"] = (d.source + "|" + d.C0.round(2).astype(str) + "|" + d.N0.astype(str) + "|"
                  + d["mode"].astype(str) + "|" + d.volume_L.astype(str) + "|" + d.rpm.astype(str))
    d["source_code"] = d.source.map(SOURCE_ORDER)                  # ordinal: by-products first, pure chemicals after
    n0 = len(d)
    d = d.dropna(subset=["time_h", "C0", "N0", "PHA_content"])      # drop rows with unknown time / target
    d = d[d.time_h > 0]                                             # t = 0: just inoculated, no PHA yet
    # drop noisy rows: (1) negative PHA content; (2) PHA content > NOISE_THR % DCW at time < NOISE_TIME h
    # (an early high PHA content is implausible); (3) PHA(g/L)/DCW > 0.8 (PHA ~ DCW)
    NOISE_THR, NOISE_TIME = 30, 24
    ratio = d.PHA_gL / d.DCW
    bad_neg = d.PHA_content < 0
    bad_early = (d.PHA_content > NOISE_THR) & (d.time_h < NOISE_TIME)
    bad_ratio = ratio > 0.8
    bad_hi = bad_early | bad_ratio
    print(f"Noisy rows removed: negative PHA content = {int(bad_neg.sum())}, PHA content > {NOISE_THR}% at t < {NOISE_TIME} h = "
          f"{int((bad_early & ~bad_neg).sum())}, PHA/DCW > 0.8 = {int((bad_ratio & ~bad_neg & ~bad_early).sum())}")
    d = d[~(bad_neg | bad_hi)]
    unknown = d.loc[d.source_code.isna(), "source"].unique()
    if len(unknown):
        raise ValueError(f"Carbon source missing from SOURCE_MAP / SOURCE_ORDER: {list(unknown)}")
    print(f"Data: {n0} rows -> {len(d)} usable rows, {d.group.nunique()} experiment groups, "
          f"{d.source.nunique()} carbon sources")
    return d


# ----------------------------------------------------------------------------
# 2. FEATURES
#    mode: 0 flask, 1 fermenter 2.5 L, 2 fermenter 5 L | source_code: ordinal (by-products first, pure chemicals after)
# ----------------------------------------------------------------------------
NUM = ["log_time", "C0", "N0", "log_CN", "CN_x_time", "mode", "volume_L", "rpm", "source_code"]
CONS = ["C_consumed", "C_cons_frac"]          # carbon consumed (MEASURED, not predicted; NaN if not measured)


def design(d, cons=False):
    return d[NUM + (CONS if cons else [])].copy()


def poly_design(d):
    """Degree-2 features - can be written as an explicit formula."""
    X = pd.DataFrame({"t": d.time_h, "C0": d.C0, "N0": d.N0, "mode": d["mode"], "source_code": d.source_code})
    X["t^2"], X["C0^2"], X["N0^2"] = X.t ** 2, X.C0 ** 2, X.N0 ** 2
    X["t*C0"], X["t*N0"], X["C0*N0"] = X.t * X.C0, X.t * X.N0, X.C0 * X.N0
    return X


def metrics(y, p):
    return dict(R2=r2_score(y, p), RMSE=mean_squared_error(y, p) ** 0.5, MAE=mean_absolute_error(y, p))


def stratified_split(d, test_frac=0.1, seed=SEED):
    """Row-level split, stratified by carbon source, chosen at RANDOM (not based on time):
       every source contributes ~test_frac of its rows to the test set (at least 1, never all of them)
       => every carbon source is present in both train and test.
       Note: replicates at the same time point can fall into both train and test => the test score may be optimistic."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for s, g in d.groupby("source"):
        n = len(g)
        m = min(max(1, round(test_frac * n)), n - 1)
        test_idx.extend(rng.choice(g.index.to_numpy(), size=m, replace=False))
    test_mask = d.index.isin(test_idx)
    return d[~test_mask], d[test_mask]


# Hyperparameter grids for the models LazyPredict typically ranks highest (keyed by sklearn / xgboost / lightgbm class name)
_TREE = {"n_estimators": [200, 400], "max_depth": [None, 6, 10], "min_samples_leaf": [1, 2, 4],
         "max_features": [0.5, 1.0]}                                             # 36 combinations
GRIDS = {
    "ExtraTreesRegressor": _TREE,
    "RandomForestRegressor": _TREE,
    "GradientBoostingRegressor": {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "max_depth": [2, 3, 4],
                                  "min_samples_leaf": [1, 4], "subsample": [0.7, 1.0]},                  # 48
    "HistGradientBoostingRegressor": {"max_iter": [100, 300], "learning_rate": [0.03, 0.1], "max_depth": [3, None],
                                      "min_samples_leaf": [5, 20], "l2_regularization": [0, 1.0]},        # 32
    "XGBRegressor": {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "max_depth": [2, 4],
                     "subsample": [0.7, 1.0], "colsample_bytree": [0.7, 1.0]},                            # 32
    "LGBMRegressor": {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "num_leaves": [7, 15],
                      "min_child_samples": [5, 20], "subsample": [0.7, 1.0]},                             # 32
    "BaggingRegressor": {"n_estimators": [20, 50, 100], "max_samples": [0.6, 1.0], "max_features": [0.6, 1.0]},
    "KNeighborsRegressor": {"n_neighbors": [3, 5, 7, 11, 15], "weights": ["uniform", "distance"], "p": [1, 2]},
    "SVR": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1], "epsilon": [0.1, 1, 3]},
    "NuSVR": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1], "nu": [0.25, 0.5, 0.75]},
    "DecisionTreeRegressor": {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 6, 10]},
    "ExtraTreeRegressor": {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 6, 10]},
    "AdaBoostRegressor": {"n_estimators": [50, 100, 200], "learning_rate": [0.05, 0.1, 0.5, 1.0]},
}


def tune_top3(scores, fitted, Xa, ya, groups, Xb, yb, n=3, tag="base"):
    """Take the n best LazyPredict models (descending R2) that have a grid, tune their hyperparameters with
       GridSearchCV (exhaustive grid search) + GroupKFold(5) on TRAIN (rows duplicated by oversampling share a group
       => no leakage into the validation folds), then evaluate tuned vs default on TEST."""
    chosen = []
    for name in scores.sort_values("R-Squared", ascending=False).index:
        est = getattr(fitted[name], "named_steps", {}).get("regressor")
        if est is not None and type(est).__name__ in GRIDS:
            chosen.append((name, est))
        if len(chosen) == n:
            break
    return tune_models(chosen, Xa, ya, groups, Xb, yb, tag)


def plot_parity_grid(models, Xa, ya, Xb, yb, path, target="PHA content (% DCW)"):
    """Grid of actual-vs-predicted plots, one panel per model: train (green, small), test (red, large), dashed y = x line,
       metrics box (R2 train, R2 test, RMSE test); the last panel holds the Train / Test legend."""
    n = len(models)
    ncols = 2 if n + 1 <= 4 else 3
    nrows = int(np.ceil((n + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 5.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    ya, yb = np.asarray(ya), np.asarray(yb)
    lim = 1.05 * max(ya.max(), yb.max())
    for ax, (name, m) in zip(axes, models):
        p_tr, p_te = m.predict(Xa), m.predict(Xb)
        ax.scatter(ya, p_tr, s=14, c="#0b6e0b", alpha=0.5, linewidths=0)
        ax.scatter(yb, p_te, s=36, c="#b00000", alpha=0.8, linewidths=0)
        ax.plot([0, lim], [0, lim], "k--", lw=1.2)
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel=f"Actual {target}", ylabel=f"Predicted {target}")
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.04, 0.96, f"R² train = {r2_score(ya, p_tr):.3f}\nR² test = {r2_score(yb, p_te):.3f}\n"
                            f"RMSE test = {mean_squared_error(yb, p_te) ** 0.5:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc"))
    for ax in axes[n:]:                                   # remaining panel: legend
        ax.axis("off")
    axes[n].scatter([], [], s=70, c="#0b6e0b", alpha=0.5, label="Train")
    axes[n].scatter([], [], s=110, c="#b00000", alpha=0.8, label="Test")
    axes[n].legend(loc="center", fontsize=14, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_density_scatter(models, Xa, ya, Xb, yb, path, target="PHA content (% DCW)"):
    """Actual-vs-predicted scatter coloured by point DENSITY (2-D KDE): rows = models, columns = Train / Test.
       Dark / warm colours = regions where many points overlap; points are drawn in order of increasing density."""
    from scipy.stats import gaussian_kde
    ya, yb = np.asarray(ya, float), np.asarray(yb, float)
    lim = 1.05 * max(ya.max(), yb.max())
    fig, axes = plt.subplots(len(models), 2, figsize=(11, 5 * len(models)), squeeze=False)
    for r, (name, m) in enumerate(models):
        for c, (X, y, lab) in enumerate([(Xa, ya, "Train"), (Xb, yb, "Test")]):
            ax, p = axes[r, c], m.predict(X)
            try:
                z = gaussian_kde(np.vstack([y, p]))(np.vstack([y, p]))
            except Exception:                                  # too few points / degenerate -> KDE cannot be computed
                z = np.ones(len(y))
            o = np.argsort(z)
            sc = ax.scatter(y[o], p[o], c=z[o], s=22 if lab == "Train" else 45, cmap="jet", linewidths=0)
            ax.plot([0, lim], [0, lim], "k--", lw=1.2)
            ax.set(xlim=(0, lim), ylim=(0, lim), xlabel=f"Actual {target}", ylabel=f"Predicted {target}")
            ax.set_title(f"{name} - {lab} (R² = {r2_score(y, p):.3f})", fontsize=12, fontweight="bold")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            fig.colorbar(sc, ax=ax, label="Density")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_feature_importance(models, feature_names, path):
    """Feature importance (feature_importances_) of each model: one panel per model, sorted."""
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 5), squeeze=False)
    for ax, (name, m) in zip(axes[0], models):
        imp = pd.Series(m.feature_importances_, index=feature_names).sort_values()
        ax.barh(imp.index, imp.values, color="#0b6e0b")
        for i, v in enumerate(imp.values):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Feature importance")
        ax.set_xlim(0, imp.max() * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def tune_models(chosen, Xa, ya, groups, Xb, yb, tag="base", grids=None):
    """Grid search for a list of (name, estimator); results are sorted by tuned test R2, descending.
       grids: dict {class_name: grid}; if None, the default GRIDS are used."""
    grids = grids or GRIDS
    rows, tuned, test_pred = [], {}, {}
    for name, est in chosen:
        rs = GridSearchCV(clone(est), grids[type(est).__name__], cv=GroupKFold(n_splits=5), scoring="r2", n_jobs=-1)
        rs.fit(Xa, ya, groups=groups)
        before = metrics(yb, clone(est).fit(Xa, ya).predict(Xb))
        p_te = rs.best_estimator_.predict(Xb)
        after = metrics(yb, p_te)
        train = metrics(ya, rs.best_estimator_.predict(Xa))
        tuned[name] = rs.best_estimator_
        test_pred[name] = p_te
        rows.append({"model": name, "train_R2": round(train["R2"], 3), "CV_R2_train": round(rs.best_score_, 3),
                     "test_R2_default": round(before["R2"], 3), "test_R2_tuned": round(after["R2"], 3),
                     "test_RMSE_tuned": round(after["RMSE"], 3), "test_MAE_tuned": round(after["MAE"], 3),
                     "best_params": rs.best_params_})
    res = pd.DataFrame(rows).sort_values("test_R2_tuned", ascending=False)
    res.to_csv(OUT / f"tuning_top3_{tag}.csv", index=False)
    # export the Excel file: performance of the 3 models (descending R2) + each model's predictions on the test set
    perf = res.assign(best_params=res.best_params.astype(str))
    preds = pd.DataFrame({"PHA_actual": np.asarray(yb)}, index=Xb.index)
    for n_, p_ in test_pred.items():
        preds[n_] = p_
    with pd.ExcelWriter(OUT / f"top3_model_performance_{tag}.xlsx") as xw:
        perf.to_excel(xw, sheet_name="performance", index=False)
        preds.to_excel(xw, sheet_name="test_predictions")
    print(f"\nExported: {OUT / f'top3_model_performance_{tag}.xlsx'}")
    plot_parity_grid([(n_, tuned[n_]) for n_ in res.model], Xa, ya, Xb, yb, OUT / f"top3_parity_{tag}.png")
    print(f"Exported image: {OUT / f'top3_parity_{tag}.png'}")
    plot_density_scatter([(n_, tuned[n_]) for n_ in res.model], Xa, ya, Xb, yb, OUT / f"top3_density_scatter_{tag}.png")
    print(f"Exported image: {OUT / f'top3_density_scatter_{tag}.png'}")
    plot_feature_importance([(n_, tuned[n_]) for n_ in res.model], list(Xa.columns), OUT / f"top3_feature_importance_{tag}.png")
    print(f"Exported image: {OUT / f'top3_feature_importance_{tag}.png'}")
    print(f"\nHYPERPARAMETER TUNING - TOP 3 MODELS [{tag}] (sorted by tuned test R2, descending):")
    print(res.drop(columns="best_params").to_string(index=False))
    for _, r in res.iterrows():
        print(f"  {r.model}: {r.best_params}")
    return tuned, res


def oversample(train_df, seed=SEED):
    """Random oversampling on the TRAIN set only (after the split), by C/N level: the most frequent C/N level
       (usually 20/1) sets the reference; EVERY C/N level with fewer rows than half of that reference is resampled
       (with replacement) up to half the row count of the most frequent level. Levels that already have enough
       rows are left unchanged. The test set is never touched."""
    rng = np.random.default_rng(seed)
    level = train_df.CN.round(1)
    target = int(round(0.5 * level.value_counts().max()))          # half the row count of the most frequent level
    parts = [train_df]
    for lv, g in train_df.groupby(level):
        extra = target - len(g)
        if extra > 0:
            parts.append(g.iloc[rng.integers(0, len(g), size=extra)])
    return pd.concat(parts).sample(frac=1, random_state=seed)      # shuffle


def main():
    d = load_clean()
    d["log_time"] = np.log1p(d.time_h)                  # log(1 + time)
    d["log_CN"] = np.log(d.CN)                          # log(C/N)
    d["CN_x_time"] = d.CN * d.time_h                    # interaction: C/N x time
    d["cv_group"] = d.group + "|" + d.time_h.astype(str)          # CV group: same experiment + same time point
    nan_rows = d[NUM].isna().any(axis=1)                 # safety: models cannot take NaN in the features
    if nan_rows.any():
        print(f"Dropping {int(nan_rows.sum())} rows with missing features:", d.loc[nan_rows, NUM].isna().sum()[lambda s: s > 0].to_dict())
        d = d[~nan_rows]
    d.to_csv(OUT / "cleaned_data.csv", index=False)

    # ------------------------------------------------------------------------
    # 3. TRAIN / TEST SPLIT (stratified by carbon source)
    # ------------------------------------------------------------------------
    tr, te = stratified_split(d)
    yte = te.PHA_content.values
    print(f"Train/test split: {len(tr)} / {len(te)} rows (test = {100 * len(te) / len(d):.1f}%)")

    # ------------------------------------------------------------------------
    # 3b. STANDARDISATION (StandardScaler fitted on train ONLY) -> LazyPredict model comparison (optional)
    # ------------------------------------------------------------------------
    def standardize(train_df, test_df, cols):
        sc_ = StandardScaler().fit(train_df[cols])
        f = lambda x: pd.DataFrame(sc_.transform(x[cols]), columns=cols, index=x.index)
        return sc_, f(train_df), f(test_df)

    def run_lazy(train_df, test_df, cols, tag):
        """Standardise -> LazyPredict; print a single table sorted by descending R2."""
        _, Xa, Xb = standardize(train_df, test_df, cols)
        ya, yb = train_df.PHA_content.values, test_df.PHA_content.values
        lazy = LazyRegressor(verbose=0, ignore_warnings=True, random_state=SEED)
        scores, _ = lazy.fit(Xa, Xb, ya, yb)
        scores = scores.sort_values("R-Squared", ascending=False)
        scores.to_csv(OUT / f"lazy_metrics_{tag}.csv")
        print(f"\nLAZYPREDICT [{tag}] - sorted by descending R2:")
        print(scores.round(3).to_string())
        return Xa, Xb, lazy.provide_models(Xa, Xb, ya, yb), scores

    # condition features + carbon source (ordinal); oversampling on train only
    tr_os = oversample(tr)
    if USE_LAZYPREDICT:
        Xtr, Xte, fitted, scores = run_lazy(tr_os, te, NUM, "base")
        best = scores.index[0]
        tune_top3(scores, fitted, Xtr, tr_os.PHA_content.values, tr_os.cv_group.values, Xte, yte, n=3, tag="base")
        trc, tec = oversample(tr.dropna(subset=CONS)), te.dropna(subset=CONS)   # add measured carbon consumed
        if len(trc) >= 20 and len(tec) >= 5:
            run_lazy(trc, tec, NUM + CONS, "with_consumed")
        p_best = fitted[best].predict(Xte)
    else:
        # LazyPredict OFF: standardise (fitted on train) -> grid search directly for the 3 fixed models
        _, Xtr, Xte = standardize(tr_os, te, NUM)
        makers = {"ExtraTreesRegressor": lambda: ExtraTreesRegressor(random_state=SEED, n_jobs=-1),
                  "GradientBoostingRegressor": lambda: GradientBoostingRegressor(random_state=SEED),
                  "RandomForestRegressor": lambda: RandomForestRegressor(random_state=SEED, n_jobs=-1)}
        # HYPERPARAMETER grids scanned for each model - edit them right here
        param_grids = {
            "ExtraTreesRegressor": {"n_estimators": [200, 400], "max_depth": [None, 6, 10],
                                    "min_samples_leaf": [1, 2, 4], "max_features": [0.5, 1.0]},        # 36 combinations
            "RandomForestRegressor": {"n_estimators": [200, 400], "max_depth": [None, 6, 10],
                                      "min_samples_leaf": [1, 2, 4], "max_features": [0.5, 1.0]},      # 36 combinations
            "GradientBoostingRegressor": {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1],
                                          "max_depth": [2, 3, 4], "min_samples_leaf": [1, 4],
                                          "subsample": [0.7, 1.0]},                                    # 48 combinations
        }
        tuned, res = tune_models([(n, makers[n]()) for n in TOP3], Xtr, tr_os.PHA_content.values,
                                 tr_os.cv_group.values, Xte, yte, tag="base", grids=param_grids)
        best = res.iloc[0].model
        p_best = tuned[best].predict(Xte)
    print(f"\nBest model: {best} | test set:", {k: round(v, 3) for k, v in metrics(yte, p_best).items()})
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(yte, p_best, alpha=.7)
    ax.plot([0, 80], [0, 80], "k--", lw=1)
    ax.set(xlabel="Actual PHA content (% DCW)", ylabel="Predicted PHA content (% DCW)",
           title=f"Test set - {best} (R2={metrics(yte, p_best)['R2']:.2f})")
    fig.tight_layout(); fig.savefig(OUT / "test_parity.png", dpi=150)

    # ------------------------------------------------------------------------
    # 4. PRINT PREDICTIONS ON THE TEST SET (no optimisation is run)
    # ------------------------------------------------------------------------
    pred = te[["source", "mode", "time_h", "C0", "N0"]].copy()
    pred["PHA_actual"] = yte
    pred["PHA_predicted"] = p_best
    pred["error"] = pred.PHA_predicted - pred.PHA_actual
    pred.round(2).to_csv(OUT / "predictions_test.csv")
    print(f"\nPREDICTIONS ON THE TEST SET - {best} ({len(pred)} rows), saved to {OUT / 'predictions_test.csv'}")
    print(pred.round(2).to_string())


if __name__ == "__main__":
    main()
