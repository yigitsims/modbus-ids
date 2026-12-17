"""Modeller ve hibrit karar mekanizması.

- Lojistik Regresyon: basit doğrusal karşılaştırma tabanı
- Random Forest ve XGBoost: bilinen saldırıları sınıflandıran denetimli modeller
- Isolation Forest: yalnızca normal trafikle eğitilen anomali dedektörü
- HybridDetector: denetimli model + Isolation Forest kararlarını birleştirir
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from . import config as C
from .preprocess import make_preprocessor


def make_classifier(name: str, **params) -> Pipeline:
    if name == "LojistikRegresyon":
        model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=C.SEED)
    elif name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth"),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight="balanced_subsample", n_jobs=-1, random_state=C.SEED)
    elif name == "XGBoost":
        model = XGBClassifier(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth", 6),
            learning_rate=params.get("learning_rate", 0.1),
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            eval_metric="mlogloss", n_jobs=2, random_state=C.SEED)
    else:
        raise ValueError(name)
    return Pipeline([("on_isleme", make_preprocessor()), ("model", model)])


class LabeledClassifier:
    """XGBoost sayısal etiket ister; bu sarmalayıcı metin etiketleri çevirir
    ve sınıf dengesizliği için örnek ağırlığı uygular."""

    def __init__(self, name: str, **params):
        self.name = name
        self.pipe = make_classifier(name, **params)
        self.le = LabelEncoder()

    def fit(self, X, y):
        y_enc = self.le.fit_transform(y)
        kw = {}
        if self.name == "XGBoost":
            kw["model__sample_weight"] = compute_sample_weight("balanced", y_enc)
        self.pipe.fit(X, y_enc, **kw)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)

    def predict(self, X):
        return self.le.inverse_transform(self.pipe.predict(X))

    @property
    def classes_(self):
        return self.le.classes_


class NoveltyDetector:
    """Isolation Forest yalnızca NORMAL eğitim pencereleriyle eğitilir.

    Eşik, normal eğitim skorlarının alt %1'lik dilimidir; yani normal
    trafikte hedeflenen yanlış alarm oranı yaklaşık %1'dir.
    """

    def __init__(self, quantile: float = C.IF_NORMAL_QUANTILE):
        self.quantile = quantile
        self.pre = make_preprocessor()
        self.model = IsolationForest(n_estimators=300, contamination="auto",
                                     random_state=C.SEED, n_jobs=-1)

    def fit(self, X_normal):
        Z = self.pre.fit_transform(X_normal)
        self.model.fit(Z)
        s = -self.model.score_samples(Z)           # büyük skor = daha anormal
        self.threshold = np.quantile(s, self.quantile)
        return self

    def score(self, X):
        return -self.model.score_samples(self.pre.transform(X))

    def is_anomaly(self, X):
        return self.score(X) > self.threshold


class HybridDetector:
    """Ortak karar mekanizması.

    Kural 1: Sınıflandırıcı bir saldırı türü söylüyor ve emin (olasılık >= tau)
             -> o saldırı türü (bilinen saldırı)
    Kural 2: Isolation Forest anormal diyor, sınıflandırıcı ise "Normal" diyor
             ya da kararsız (olasılık < tau) -> Bilinmeyen anomali
    Kural 3: Diğer durumlar -> sınıflandırıcının kararı
    """

    def __init__(self, clf: LabeledClassifier, nov: NoveltyDetector, tau: float = 0.6):
        self.clf, self.nov, self.tau = clf, nov, tau

    def predict(self, X):
        proba = self.clf.predict_proba(X)
        pred = self.clf.classes_[proba.argmax(1)]
        conf = proba.max(1)
        anom = self.nov.is_anomaly(X)
        out = pred.astype(object).copy()
        unsure = (pred == C.NORMAL) | (conf < self.tau)
        out[anom & unsure] = C.UNKNOWN
        return out
