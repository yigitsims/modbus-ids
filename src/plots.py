"""Rapor şekilleri (IEEE tek sütun genişliği ~3.5 inç, 300 dpi)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from . import config as C

# Doğrulanmış kategorik palet (açık zemin) - sabit sırayla kullanılır
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})

PRETTY = {
    "ort_cevap_boyu": "ort. cevap boyu", "sirasiz_tid_orani": "sırasız TID oranı",
    "ort_paketler_arasi_sure": "ort. paketler arası süre", "farkli_birim_sayisi": "farklı birim sayısı",
    "yazma_orani": "yazma oranı", "max_adres": "en büyük adres", "farkli_adres_sayisi": "farklı adres sayısı",
    "istek_sayisi": "istek sayısı", "std_paketler_arasi_sure": "std. paketler arası süre",
    "adres_araligi": "adres aralığı", "okuma_orani": "okuma oranı",
    "tekrarlanan_tid_orani": "tekrarlanan TID oranı", "istisna_orani": "istisna oranı",
    "fc_entropisi": "FC entropisi", "farkli_fc_sayisi": "farklı FC sayısı",
    "teshis_fc_orani": "teşhis FC oranı", "ort_istek_boyu": "ort. istek boyu",
    "ort_yazilan_deger": "ort. yazılan değer", "max_yazilan_deger": "en büyük yazılan değer",
    "aralik_disi_yazma_orani": "aralık dışı yazma oranı",
}


def pretty(n: str) -> str:
    if n.startswith("baskin_fc_"):
        return "baskın FC = " + n.rsplit("_", 1)[1]
    if n.startswith("eksik_"):
        return "eksik: " + PRETTY.get(n[6:], n[6:])
    return PRETTY.get(n, n)


SHORT = {"Normal": "Normal", "DoS": "DoS", "Kesif": "Keşif", "KomutEnjeksiyonu": "Komut enj.",
         "Tekrar": "Tekrar", "VeriManipulasyonu": "Veri man.", "BilinmeyenAnomali": "Bilinmeyen"}


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / name)
    plt.close(fig)


def class_distribution(df: pd.DataFrame):
    tr = df[df["t_baslangic"] < C.TRAIN_FRACTION * C.SIM_DURATION_S]["etiket"].value_counts()
    te = df[df["t_baslangic"] >= C.TRAIN_FRACTION * C.SIM_DURATION_S]["etiket"].value_counts()
    order = C.CLASSES
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    b1 = ax.bar(x - 0.2, [tr.get(c, 0) for c in order], 0.38, color=S1, label="Eğitim (ilk %70)")
    b2 = ax.bar(x + 0.2, [te.get(c, 0) for c in order], 0.38, color=S2, label="Test (son %30)")
    ax.set_yscale("log")
    ax.set_ylabel("Pencere sayısı (log)")
    ax.set_xticks(x, [SHORT[c] for c in order])
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() * 1.08, f"{int(r.get_height())}",
                    ha="center", va="bottom", fontsize=5, color=INK)
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(top=ax.get_ylim()[1] * 3)
    _save(fig, "sekil2_sinif_dagilimi.png")


def confusion(cm: np.ndarray):
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    ax.grid(False)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = [SHORT[c] for c in C.CLASSES]
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "sekil3_karisiklik_matrisi_xgboost.png")


def unseen_attack(d3: pd.DataFrame):
    x = np.arange(len(d3))
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    w = 0.27
    series = [("siniflandirici_tespit", "Yalnız XGBoost", S1),
              ("anomali_dedektoru_tespit", "Yalnız anomali dedektörü", S2),
              ("hibrit_tespit", "Hibrit", S3)]
    for i, (col, lab, colr) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, 100 * d3[col], w * 0.92, color=colr, label=lab)
        if col == "hibrit_tespit":
            for r in bars:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.0f}",
                        ha="center", va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(x, [SHORT[c] for c in d3["gizlenen_saldiri"]])
    ax.set_ylabel("Gizlenen saldırının\ntespit oranı (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1)
    _save(fig, "sekil4_gorulmeyen_saldiri.png")


def shap_bar(imp: pd.Series, top: int = 12):
    s = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.barh(range(len(s)), s.values, color=S1, height=0.7)
    ax.set_yticks(range(len(s)), [pretty(n) for n in s.index])
    ax.set_xlabel("Ortalama |SHAP değeri| (tüm sınıflar)")
    ax.grid(axis="y", visible=False)
    _save(fig, "sekil5_shap_onem.png")


def pipeline_diagram():
    """Tek sütuna sığan 2x3 akış şeması (yılan düzeni)."""
    steps = [
        ("1. Sanal tesis", "pymodbus PLC\n2 HMI, kayıt sun.,\nmüh. PC, saldırgan"),
        ("2. Paket kaydı", "151 bin istek\nTID, FC, adres,\ndeğer, cevap"),
        ("3. Pencereleme", "kaynak başına 2 sn\n20 sayısal +\n1 kategorik özellik"),
        ("4. Ön işleme", "zaman bazlı ayrım\nmedyan doldurma\none-hot, ölçekleme"),
        ("5. Modeller", "XGBoost:\nbilinen saldırı\nLOF: sapma"),
        ("6. Ortak karar", "normal /\nbilinen saldırı /\nbilinmeyen"),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.axis("off")
    pos = [(0, 1), (1, 1), (2, 1), (2, 0), (1, 0), (0, 0)]
    w, h = 0.86, 0.84
    for i, ((title, body), (cx, cy)) in enumerate(zip(steps, pos)):
        x0, y0 = cx + 0.07, cy + 0.08
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                             linewidth=0.7, edgecolor=INK2, facecolor="#f4f8fe")
        ax.add_patch(box)
        ax.text(x0 + w / 2, y0 + h - 0.15, title, ha="center", va="center", fontsize=6,
                weight="bold", color=INK)
        ax.text(x0 + w / 2, y0 + 0.33, body, ha="center", va="center", fontsize=5.2,
                color=INK, linespacing=1.3)
    arrow = dict(arrowstyle="-|>", color=INK2, lw=0.8)
    ax.annotate("", xy=(1.07, 1.5), xytext=(0.93, 1.5), arrowprops=arrow)
    ax.annotate("", xy=(2.07, 1.5), xytext=(1.93, 1.5), arrowprops=arrow)
    ax.annotate("", xy=(2.5, 0.92), xytext=(2.5, 1.08), arrowprops=arrow)
    ax.annotate("", xy=(1.93, 0.5), xytext=(2.07, 0.5), arrowprops=arrow)
    ax.annotate("", xy=(0.93, 0.5), xytext=(1.07, 0.5), arrowprops=arrow)
    _save(fig, "sekil1_mimari.png")
