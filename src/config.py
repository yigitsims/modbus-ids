"""Projenin tüm ayarları tek yerde.

Bir deneyi tekrar üretmek için yalnızca bu dosyadaki değerlerin
aynı kalması yeterlidir (rastgelelik SEED ile sabitlenir).
"""
from pathlib import Path

SEED = 42

# --- Klasörler ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_LOG = DATA_DIR / "modbus_trafik_log.csv"        # paket düzeyinde ham kayıt
FEATURES = DATA_DIR / "pencere_ozellikleri.csv"     # pencere düzeyinde özellikler
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# --- Sanal PLC (Modbus/TCP sunucusu) ------------------------------------
PLC_HOST = "127.0.0.1"
PLC_PORT = 5020
REGISTER_COUNT = 100        # 0..99 geçerli; dışı "Illegal Data Address" döner
COIL_COUNT = 32
SETPOINT_RANGE = (20, 80)   # operatörün normalde kullandığı ayar değeri aralığı

# --- Simülasyon zaman ekseni ---------------------------------------------
SIM_DURATION_S = 7200       # 2 saatlik tesis trafiği
EPISODES_PER_ATTACK = 8     # her saldırı türünden kaç bölüm
EPISODE_LEN_S = (50, 110)   # bir saldırı bölümünün süresi (saniye aralığı)

# --- Pencereleme ---------------------------------------------------------
WINDOW_S = 2.0              # her kaynak için 2 saniyelik pencere

# --- Etiketler -----------------------------------------------------------
NORMAL = "Normal"
ATTACKS = ["DoS", "Kesif", "KomutEnjeksiyonu", "Tekrar", "VeriManipulasyonu"]
UNKNOWN = "BilinmeyenAnomali"
CLASSES = [NORMAL] + ATTACKS

# --- Değerlendirme -------------------------------------------------------
TRAIN_FRACTION = 0.70       # zaman ekseninde ilk %70 eğitim, son %30 test
IF_NORMAL_QUANTILE = 0.99   # Isolation Forest eşiği: normal eğitim skorlarının %99'u
