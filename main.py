"""Uçtan uca çalıştırma: veri üretimi -> özellikler -> deneyler -> tablolar ve şekiller.

Kullanım:
    python main.py              # her şeyi baştan üretir (~3-5 dk)
    python main.py --veriyi-kullan   # mevcut data/ dosyalarıyla yalnızca deneyleri çalıştırır
"""
import argparse
import json
import warnings

import pandas as pd

from src import config as C
from src import experiments as E
from src import features, plots, simulator
from src import preprocess as P

warnings.filterwarnings("ignore")


def main(reuse: bool):
    C.RESULTS_DIR.mkdir(exist_ok=True)
    if not reuse or not C.RAW_LOG.exists():
        print("[1/6] Sanal tesis trafiği üretiliyor...")
        info = simulator.run()
        json.dump(info["episodes"], open(C.DATA_DIR / "saldiri_bolumleri.json", "w"), indent=1)
        print(f"      {info['n_requests']} istek, {info['wall_seconds']} sn")
    if not reuse or not C.FEATURES.exists():
        print("[2/6] Pencere özellikleri çıkarılıyor...")
        features.run()

    df = pd.read_csv(C.FEATURES)
    train, test = P.temporal_split(df)
    print(f"      eğitim {len(train)} pencere, test {len(test)} pencere")

    print("[3/6] D1: bilinen saldırıların sınıflandırılması")
    d1, per_class, cm, fitted = E.d1_closed_set(train, test)
    d1.to_csv(C.RESULTS_DIR / "d1_model_karsilastirma.csv", index=False)
    per_class.to_csv(C.RESULTS_DIR / "d1_sinif_bazli_f1.csv")
    pd.DataFrame(cm, index=C.CLASSES, columns=C.CLASSES).to_csv(C.RESULTS_DIR / "d1_karisiklik_xgboost.csv")
    print(d1[["model", "f1_macro", "yanlis_pozitif_orani", "tahmin_ms_pencere"]].round(4).to_string(index=False))

    print("[4/6] D2: anomali dedektörü seçimi")
    kind, k, val_table, d2 = E.d2_novelty(train, test)
    val_table.to_csv(C.RESULTS_DIR / "d2_dogrulama_secimi.csv", index=False)
    d2.to_csv(C.RESULTS_DIR / "d2_anomali_dedektorleri.csv", index=False)
    print(d2.round(3).to_string(index=False))

    print("[5/6] D3: eğitimde görülmeyen saldırı + D4: sızıntı kontrolü")
    xgb_params = json.loads(d1.set_index("model").loc["XGBoost", "parametreler"])
    d3 = E.d3_unseen_attack(train, test, "XGBoost", xgb_params)
    d3.to_csv(C.RESULTS_DIR / "d3_gorulmeyen_saldiri.csv", index=False)
    print(d3.round(3).to_string(index=False))
    d4 = E.d4_leakage(df, "XGBoost", xgb_params)
    d4.to_csv(C.RESULTS_DIR / "d4_sizinti_kontrolu.csv", index=False)
    print(d4.round(4).to_string(index=False))

    print("[6/6] D5: SHAP ve şekiller")
    imp, per_cls = E.d5_shap(fitted["XGBoost"], test)
    imp.to_csv(C.RESULTS_DIR / "d5_shap_onem.csv", header=["ortalama_abs_shap"])
    per_cls.to_csv(C.RESULTS_DIR / "d5_shap_sinif_bazli.csv")
    plots.pipeline_diagram()
    plots.class_distribution(df)
    plots.confusion(cm)
    plots.unseen_attack(d3)
    plots.shap_bar(imp)
    print("Bitti. Sonuçlar:", C.RESULTS_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--veriyi-kullan", action="store_true", help="mevcut veri dosyalarını yeniden kullan")
    main(ap.parse_args().veriyi_kullan)
