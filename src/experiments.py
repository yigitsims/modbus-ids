"""Deneyler.

D1  Kapalı küme sınıflandırma (6 sınıf): LR, RF, XGBoost
D2  Anomali dedektörü seçimi: Isolation Forest vs. Local Outlier Factor
D3  Eğitimde görülmeyen saldırı (her saldırı sırayla eğitimden çıkarılır)
D4  Veri sızıntısı kontrolü: rastgele ayrım vs. zaman bazlı ayrım
D5  SHAP ile açıklanabilirlik
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor

from . import config as C
from . import preprocess as P
from .models import HybridDetector, LabeledClassifier, NoveltyDetector


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def inner_split(train: pd.DataFrame, frac: float = 0.8):
    """Eğitim dönemini de zamana göre böler: ilk %80 iç-eğitim, son %20 doğrulama.
    Hiperparametre ve dedektör seçimi test setine hiç bakmadan burada yapılır."""
    cut = train["t_baslangic"].quantile(frac)
    return train[train["t_baslangic"] < cut], train[train["t_baslangic"] >= cut]


def binary_fpr(y_true, y_pred) -> float:
    normal = y_true == C.NORMAL
    return float((y_pred[normal] != C.NORMAL).mean())


def summarize(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    attack = y_true != C.NORMAL
    return dict(dogruluk=accuracy_score(y_true, y_pred), kesinlik_macro=p, duyarlilik_macro=r,
                f1_macro=f, yanlis_pozitif_orani=binary_fpr(y_true, y_pred),
                tespit_orani=float((y_pred[attack] != C.NORMAL).mean()))


class LOFDetector(NoveltyDetector):
    """Isolation Forest ile aynı arayüz; yerel yoğunluğa dayalı yenilik tespiti."""

    def __init__(self, n_neighbors: int = 20, quantile: float = C.IF_NORMAL_QUANTILE):
        super().__init__(quantile)
        self.model = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True)


def make_novelty(kind: str, k: int | None = None):
    return NoveltyDetector() if kind == "IsolationForest" else LOFDetector(n_neighbors=k)


# ---------------------------------------------------------------------------
# Model seçimi (yalnızca eğitim dönemi içinde)
# ---------------------------------------------------------------------------

GRIDS = {
    "RandomForest": [dict(n_estimators=300, max_depth=None, min_samples_leaf=1),
                     dict(n_estimators=300, max_depth=12, min_samples_leaf=2)],
    "XGBoost": [dict(n_estimators=200, max_depth=4, learning_rate=0.1),
                dict(n_estimators=400, max_depth=6, learning_rate=0.05)],
    "LojistikRegresyon": [dict()],
}


def tune(name: str, train: pd.DataFrame) -> dict:
    tr, va = inner_split(train)
    Xtr, ytr = P.X_y(tr)
    Xva, yva = P.X_y(va)
    best, best_f1 = GRIDS[name][0], -1
    for params in GRIDS[name]:
        f1 = f1_score(yva, LabeledClassifier(name, **params).fit(Xtr, ytr).predict(Xva), average="macro")
        if f1 > best_f1:
            best, best_f1 = params, f1
    return best


NOVELTY_CANDIDATES = [("IsolationForest", None)] + [("LOF", k) for k in (10, 20, 35, 50)]


def select_novelty(train: pd.DataFrame, exclude: str | None = None):
    """Doğrulama döneminde normal trafiğe %1 yanlış alarm eşiğiyle en çok
    saldırı penceresini yakalayan dedektörü seçer. LOAO deneyinde gizlenen
    saldırı türü bu seçime de dahil edilmez."""
    tr, va = inner_split(train)
    if exclude:
        va = va[va["etiket"] != exclude]
    Xn = P.X_y(tr[tr["etiket"] == C.NORMAL])[0]
    Xva, yva = P.X_y(va)
    rows = []
    for kind, k in NOVELTY_CANDIDATES:
        det = make_novelty(kind, k).fit(Xn)
        a = det.is_anomaly(Xva)
        rows.append(dict(dedektor=kind if k is None else f"LOF (k={k})", kind=kind, k=k,
                         dogrulama_tespit=float(a[yva != C.NORMAL].mean()),
                         dogrulama_yanlis_alarm=float(a[yva == C.NORMAL].mean())))
    table = pd.DataFrame(rows)
    best = table.sort_values("dogrulama_tespit", ascending=False).iloc[0]
    return best["kind"], (None if pd.isna(best["k"]) else int(best["k"])), table


# ---------------------------------------------------------------------------
# Deneyler
# ---------------------------------------------------------------------------

def d1_closed_set(train, test):
    Xtr, ytr = P.X_y(train)
    Xte, yte = P.X_y(test)
    rows, fitted, preds = [], {}, {}
    for name in ("LojistikRegresyon", "RandomForest", "XGBoost"):
        params = tune(name, train)
        t0 = time.perf_counter()
        m = LabeledClassifier(name, **params).fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = m.predict(Xte)
        ms_per_window = 1000 * (time.perf_counter() - t0) / len(Xte)
        rows.append(dict(model=name, parametreler=json.dumps(params), **summarize(yte, p),
                         egitim_suresi_s=fit_s, tahmin_ms_pencere=ms_per_window))
        fitted[name], preds[name] = m, p
    per_class = {}
    for name, p in preds.items():
        _, _, f, _ = precision_recall_fscore_support(yte, p, labels=C.CLASSES, zero_division=0)
        per_class[name] = dict(zip(C.CLASSES, f))
    cm = confusion_matrix(yte, preds["XGBoost"], labels=C.CLASSES)
    return pd.DataFrame(rows), pd.DataFrame(per_class), cm, fitted


def d2_novelty(train, test):
    kind, k, val_table = select_novelty(train)
    Xn = P.X_y(train[train["etiket"] == C.NORMAL])[0]
    Xte, yte = P.X_y(test)
    rows = []
    for kk, kk_k in (("IsolationForest", None), ("LOF", k or 20)):
        det = make_novelty(kk, kk_k).fit(Xn)
        s = det.score(Xte)
        a = s > det.threshold
        per = {f"tespit_{c}": float(a[yte == c].mean()) for c in C.ATTACKS}
        rows.append(dict(dedektor=kk if kk_k is None else f"LOF (k={kk_k})",
                         roc_auc=roc_auc_score(yte != C.NORMAL, s),
                         tespit_orani=float(a[yte != C.NORMAL].mean()),
                         yanlis_alarm=float(a[yte == C.NORMAL].mean()), **per))
    return kind, k, val_table, pd.DataFrame(rows)


def d3_unseen_attack(train, test, clf_name: str, clf_params: dict):
    rows = []
    Xte, yte = P.X_y(test)
    for held in C.ATTACKS:
        tr = train[train["etiket"] != held]
        Xtr, ytr = P.X_y(tr)
        clf = LabeledClassifier(clf_name, **clf_params).fit(Xtr, ytr)
        kind, k, _ = select_novelty(tr, exclude=held)
        nov = make_novelty(kind, k).fit(P.X_y(tr[tr["etiket"] == C.NORMAL])[0])
        hyb = HybridDetector(clf, nov)
        p_clf = clf.predict(Xte)
        p_hyb = hyb.predict(Xte)
        a_nov = nov.is_anomaly(Xte)
        m = yte == held
        n = yte == C.NORMAL
        rows.append(dict(
            gizlenen_saldiri=held,
            secilen_dedektor=kind if k is None else f"LOF (k={k})",
            siniflandirici_tespit=float((p_clf[m] != C.NORMAL).mean()),
            anomali_dedektoru_tespit=float(a_nov[m].mean()),
            hibrit_tespit=float((p_hyb[m] != C.NORMAL).mean()),
            hibrit_bilinmeyen_etiketi=float((p_hyb[m] == C.UNKNOWN).mean()),
            hibrit_yanlis_alarm=float((p_hyb[n] != C.NORMAL).mean()),
            siniflandirici_yanlis_alarm=float((p_clf[n] != C.NORMAL).mean()),
            # Bilinen saldırıların doğru türle etiketlenme oranı bozuldu mu?
            bilinen_saldiri_f1=f1_score(yte[(yte != held)], p_hyb[(yte != held)],
                                        labels=[c for c in C.ATTACKS if c != held], average="macro"),
        ))
    return pd.DataFrame(rows)


def d4_leakage(df, clf_name: str, clf_params: dict):
    """Aynı model, iki farklı ayrımla: rastgele (sızıntılı) ve zaman bazlı."""
    tr_r, te_r = train_test_split(df, test_size=1 - C.TRAIN_FRACTION, stratify=df["etiket"],
                                  random_state=C.SEED)
    tr_t, te_t = P.temporal_split(df)
    out = []
    for split, (tr, te) in (("Rastgele ayrım", (tr_r, te_r)), ("Zaman bazlı ayrım", (tr_t, te_t))):
        m = LabeledClassifier(clf_name, **clf_params).fit(*P.X_y(tr))
        yte = te["etiket"].to_numpy()
        p = m.predict(P.X_y(te)[0])
        out.append(dict(ayrim=split, f1_macro=f1_score(yte, p, average="macro"),
                        dogruluk=accuracy_score(yte, p)))
    return pd.DataFrame(out)


def d5_shap(clf: LabeledClassifier, test, n: int = 1500):
    """SHAP değerleri XGBoost'un kendi TreeSHAP uygulamasıyla hesaplanır
    (pred_contribs=True). Sonuç shap.TreeExplainer ile aynı algoritmadır;
    ayrı shap paketi ile XGBoost sürümleri arasındaki uyumsuzlukları önler."""
    import xgboost as xgb
    pre = clf.pipe.named_steps["on_isleme"]
    model = clf.pipe.named_steps["model"]
    Xte, _ = P.X_y(test)
    sample = Xte.sample(min(n, len(Xte)), random_state=C.SEED)
    Z = pre.transform(sample)
    contrib = model.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)
    sv = np.moveaxis(contrib[:, :, :-1], 1, 2)        # (örnek, özellik, sınıf); son sütun sabit terim
    imp = np.abs(sv).mean(axis=(0, 2))
    names = P.feature_names(pre)
    per_class = pd.DataFrame(np.abs(sv).mean(axis=0), index=names, columns=clf.classes_)
    return pd.Series(imp, index=names).sort_values(ascending=False), per_class
