"""Paket kayıtlarından pencere özelliklerinin çıkarılması.

Her kaynak cihaz için trafik 2 saniyelik pencerelere bölünür. Her pencere
tek bir örnek olur ve 20 özellikle temsil edilir. Pencerenin etiketi, içindeki
isteklerin etiketidir (bir kaynağın aynı pencerede tek etiketi vardır).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

READ_FC = {1, 2, 3, 4}
WRITE_FC = {5, 6, 15, 16}
DIAG_FC = {8, 17, 43}

NUMERIC_FEATURES = [
    "istek_sayisi", "ort_paketler_arasi_sure", "std_paketler_arasi_sure",
    "okuma_orani", "yazma_orani", "teshis_fc_orani", "farkli_fc_sayisi", "fc_entropisi",
    "farkli_adres_sayisi", "max_adres", "adres_araligi", "farkli_birim_sayisi",
    "istisna_orani", "ort_istek_boyu", "ort_cevap_boyu",
    "tekrarlanan_tid_orani", "sirasiz_tid_orani",
    "ort_yazilan_deger", "max_yazilan_deger", "aralik_disi_yazma_orani",
]
CATEGORICAL_FEATURES = ["baskin_fc"]


def _entropy(values: pd.Series) -> float:
    p = values.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def add_packet_level_flags(df: pd.DataFrame) -> pd.DataFrame:
    """İşlem kimliği (TID) davranışını kaynak bazında işaretler.

    - tid_tekrar: aynı kaynaktan son 30 sn içinde aynı TID görüldü mü?
      (Tekrar saldırısında yakalanan paketler aynı TID ile yeniden gelir.)
    - tid_sirasiz: TID bir önceki TID + 1 değil mi?
    """
    df = df.sort_values(["src", "t"]).reset_index(drop=True)
    tid_rep = np.zeros(len(df), dtype=np.int8)
    tid_ooo = np.zeros(len(df), dtype=np.int8)
    last_seen: dict[tuple[str, int], float] = {}
    prev_tid: dict[str, int] = {}
    for i, (src, t, tid) in enumerate(zip(df["src"].to_numpy(), df["t"].to_numpy(), df["tid"].to_numpy())):
        key = (src, tid)
        if key in last_seen and t - last_seen[key] <= 30:
            tid_rep[i] = 1
        last_seen[key] = t
        if src in prev_tid and tid != prev_tid[src] % 65535 + 1:
            tid_ooo[i] = 1
        prev_tid[src] = tid
    df["tid_tekrar"] = tid_rep
    df["tid_sirasiz"] = tid_ooo
    return df


def build_windows(df: pd.DataFrame, window_s: float = C.WINDOW_S) -> pd.DataFrame:
    df = add_packet_level_flags(df)
    df["pencere"] = (df["t"] // window_s).astype(int)
    df["is_read"] = df["fc"].isin(READ_FC)
    df["is_write"] = df["fc"].isin(WRITE_FC)
    df["is_diag"] = df["fc"].isin(DIAG_FC)
    df["is_exc"] = df["exc_code"] > 0
    w_val = df["value"].where(df["fc"].isin({6, 16}))
    df["w_val"] = w_val
    lo, hi = C.SETPOINT_RANGE
    df["w_oor"] = ((w_val < lo) | (w_val > hi)).where(w_val.notna())

    rows = []
    for (src, win), g in df.groupby(["src", "pencere"], sort=False):
        iat = np.diff(g["t"].to_numpy())
        addr = g.loc[g["addr"] >= 0, "addr"]
        rows.append({
            "src": src,
            "pencere": win,
            "t_baslangic": win * window_s,
            "istek_sayisi": len(g),
            # Tek istekli pencerede süre hesaplanamaz -> eksik veri (NaN)
            "ort_paketler_arasi_sure": iat.mean() if len(iat) >= 1 else np.nan,
            "std_paketler_arasi_sure": iat.std() if len(iat) >= 2 else np.nan,
            "okuma_orani": g["is_read"].mean(),
            "yazma_orani": g["is_write"].mean(),
            "teshis_fc_orani": g["is_diag"].mean(),
            "farkli_fc_sayisi": g["fc"].nunique(),
            "fc_entropisi": _entropy(g["fc"]),
            "farkli_adres_sayisi": addr.nunique(),
            "max_adres": addr.max() if len(addr) else np.nan,
            "adres_araligi": (addr.max() - addr.min()) if len(addr) else np.nan,
            "farkli_birim_sayisi": g["unit"].nunique(),
            "istisna_orani": g["is_exc"].mean(),
            "ort_istek_boyu": g["req_len"].mean(),
            "ort_cevap_boyu": g["resp_len"].mean(),
            "tekrarlanan_tid_orani": g["tid_tekrar"].mean(),
            "sirasiz_tid_orani": g["tid_sirasiz"].mean(),
            # Yazma yoksa değer istatistiği yoktur -> eksik veri (NaN)
            "ort_yazilan_deger": g["w_val"].mean(),
            "max_yazilan_deger": g["w_val"].max(),
            "aralik_disi_yazma_orani": g["w_oor"].astype(float).mean(),
            "baskin_fc": str(g["fc"].mode().iloc[0]),
            "etiket": g["label"].mode().iloc[0],
        })
    out = pd.DataFrame(rows).sort_values(["t_baslangic", "src"]).reset_index(drop=True)
    return out


def run(raw_csv=C.RAW_LOG, out_csv=C.FEATURES) -> pd.DataFrame:
    df = pd.read_csv(raw_csv)
    feats = build_windows(df)
    feats.to_csv(out_csv, index=False)
    return feats
