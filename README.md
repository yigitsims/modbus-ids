# Modbus/TCP Trafiğinde Hibrit Saldırı Tespiti

YZL-405 dönem projesi, 2. aşama. Yiğit Şimşek (230206027), OSTİM Teknik Üniversitesi.

Sanal bir PLC'ye gönderilen gerçek Modbus/TCP paketlerinden saldırı tespiti yapılır:

- **XGBoost / Random Forest** bilinen 5 saldırı türünü (DoS, keşif, komut enjeksiyonu, tekrar, veri manipülasyonu) sınıflandırır.
- **Local Outlier Factor** (Isolation Forest ile karşılaştırılarak seçildi) yalnızca normal trafikle eğitilir ve normalden sapmayı yakalar.
- **Ortak karar mekanizması** bu ikisini birleştirir: sonuç *Normal*, *bilinen saldırı* ya da *bilinmeyen anomali* olur.

## Kurulum ve çalıştırma

Python 3.10 – 3.13 ile test edildi. Rapordaki sayılar requirements.txt içindeki sürümlerle üretildi.

```bash
pip install -r requirements.txt
python main.py                  # veri üretimi + tüm deneyler (~1-2 dk)
python main.py --veriyi-kullan  # mevcut data/ dosyalarıyla yalnızca deneyler
```

Simülatör, `127.0.0.1:5020` portunda bir Modbus sunucusu açar. Port doluysa `src/config.py` içindeki `PLC_PORT` değerini değiştirin.

## Klasör yapısı

```
main.py              uçtan uca çalıştırma
src/config.py        tüm ayarlar (seed, süreler, eşikler)
src/simulator.py     sanal PLC + normal cihazlar + saldırganlar, paket kaydı
src/features.py      2 sn'lik pencerelerden 21 özellik
src/preprocess.py    zaman bazlı ayrım, doldurma, one-hot, ölçekleme (Pipeline)
src/models.py        LR, RF, XGBoost, Isolation Forest, LOF, hibrit karar
src/experiments.py   D1-D5 deneyleri
src/plots.py         rapor şekilleri
rapor/               2. aşama raporu (IEEE formatı, .docx)
data/                üretilen ham kayıt ve pencere özellikleri
results/             CSV tabloları ve figures/ altındaki şekiller
CONTEXT.md           terimler sözlüğü
```

## Deneyler

| Kod | Soru |
|---|---|
| D1 | Bilinen saldırılar ne kadar doğru sınıflandırılıyor? (LR, RF, XGBoost) |
| D2 | Hangi anomali dedektörü normalden sapmayı daha iyi yakalıyor? (IF, LOF) |
| D3 | Eğitimde hiç görülmeyen saldırı türü yakalanabiliyor mu? (her tür sırayla gizlenir) |
| D4 | Rastgele ayrım sonuçları ne kadar şişiriyor? (veri sızıntısı kontrolü) |
| D5 | Model hangi özelliklere bakıyor? (SHAP) |

## Veri sızıntısına karşı alınan önlemler

1. Eğitim/test ayrımı zamana göre yapılır (ilk %70 / son %30). Bir saldırı bölümünün tüm pencereleri tek tarafta kalır.
2. Doldurma, ölçekleme ve kodlama bir `sklearn.Pipeline` içindedir; parametreler yalnızca eğitim verisinden öğrenilir.
3. Hiperparametre ve dedektör seçimi, eğitim döneminin son %20'si doğrulama olarak ayrılarak yapılır; test setine bakılmaz.
4. D3'te gizlenen saldırı türü, dedektör seçimine de dahil edilmez.
5. Kaynak cihaz kimliği modele özellik olarak verilmez.

## Tekrar üretilebilirlik

Bütün rastgelelik `config.SEED = 42` ile sabittir. Aynı paket sürümleriyle `python main.py` aynı tabloları üretir.

macOS'ta XGBoost `libomp` bulunamadı hatası verirse: `brew install libomp`.
