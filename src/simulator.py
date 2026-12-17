"""Sanal fabrika: Modbus/TCP trafiği üretimi.

Ne yapar?
  1. pymodbus ile gerçek bir Modbus/TCP sunucusu (sanal PLC) başlatır.
  2. Normal cihazlar (2 HMI, veri kayıt sunucusu, mühendislik bilgisayarı) ve
     saldırganlar için bir olay takvimi hazırlar.
  3. Her olayı byte düzeyinde bir Modbus/TCP paketine çevirip TCP soketi
     üzerinden PLC'ye gönderir, cevabı okur ve her isteği CSV'ye yazar.

Zaman ekseni bir "simülasyon saatidir": 2 saatlik tesis trafiği, gerçekte
yaklaşık bir dakikada üretilir. Paketler ve PLC cevapları ise gerçektir
(istisna kodları, cevap boyları PLC'nin kendisinden gelir).
"""
from __future__ import annotations

import asyncio
import csv
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import config as C

# ---------------------------------------------------------------------------
# 1) Sanal PLC
# ---------------------------------------------------------------------------

def start_plc() -> None:
    """pymodbus sunucusunu arka planda (daemon thread) başlatır."""
    logging.getLogger("pymodbus").setLevel(logging.ERROR)
    from pymodbus.datastore import (ModbusDeviceContext, ModbusSequentialDataBlock,
                                    ModbusServerContext)
    from pymodbus.server import StartAsyncTcpServer

    # pymodbus adresleri 1'den başlatır; 0..N-1 geçerli olsun diye +1 kaydırıyoruz.
    device = ModbusDeviceContext(
        co=ModbusSequentialDataBlock(1, [0] * C.COIL_COUNT),
        di=ModbusSequentialDataBlock(1, [0] * C.COIL_COUNT),
        hr=ModbusSequentialDataBlock(1, [50] * C.REGISTER_COUNT),
        ir=ModbusSequentialDataBlock(1, [500] * C.REGISTER_COUNT),
    )
    context = ModbusServerContext(devices=device, single=True)

    def _run():
        asyncio.run(StartAsyncTcpServer(context=context,
                                        address=(C.PLC_HOST, C.PLC_PORT)))

    threading.Thread(target=_run, daemon=True).start()
    # Sunucu port açana kadar bekle
    for _ in range(100):
        try:
            socket.create_connection((C.PLC_HOST, C.PLC_PORT), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("Sanal PLC başlatılamadı")


# ---------------------------------------------------------------------------
# 2) Modbus/TCP paket oluşturma (MBAP başlığı + PDU)
# ---------------------------------------------------------------------------

def build_pdu(fc: int, addr: int = 0, qty: int = 1, values=None) -> bytes:
    """Fonksiyon koduna göre PDU (fonksiyon kodu + veri) üretir."""
    values = values or []
    if fc in (1, 2, 3, 4):                       # okuma istekleri
        return struct.pack(">BHH", fc, addr, qty)
    if fc == 5:                                  # tek bobin yaz
        return struct.pack(">BHH", fc, addr, 0xFF00 if values and values[0] else 0)
    if fc == 6:                                  # tek register yaz
        return struct.pack(">BHH", fc, addr, int(values[0]) & 0xFFFF)
    if fc == 15:                                 # çoklu bobin yaz
        nbytes = (qty + 7) // 8
        bits = 0
        for i, v in enumerate(values[:qty]):
            bits |= (1 if v else 0) << i
        return struct.pack(">BHHB", fc, addr, qty, nbytes) + bits.to_bytes(nbytes, "little")
    if fc == 16:                                 # çoklu register yaz
        body = b"".join(struct.pack(">H", int(v) & 0xFFFF) for v in values[:qty])
        return struct.pack(">BHHB", fc, addr, qty, 2 * qty) + body
    if fc == 8:                                  # teşhis (diagnostics)
        return struct.pack(">BHH", fc, 0, 0)
    if fc == 17:                                 # cihaz kimliği raporla
        return struct.pack(">B", fc)
    if fc == 43:                                 # cihaz bilgisi oku (MEI)
        return struct.pack(">BBBB", fc, 0x0E, 0x01, 0x00)
    raise ValueError(f"Desteklenmeyen fonksiyon kodu: {fc}")


def build_adu(tid: int, unit: int, pdu: bytes) -> bytes:
    """MBAP başlığı: işlem kimliği, protokol kimliği (0), uzunluk, birim kimliği."""
    return struct.pack(">HHHB", tid & 0xFFFF, 0, len(pdu) + 1, unit) + pdu


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("PLC bağlantıyı kapattı")
        buf += chunk
    return buf


# ---------------------------------------------------------------------------
# 3) Olay takvimi
# ---------------------------------------------------------------------------

@dataclass
class Event:
    t: float                 # simülasyon zamanı (s)
    src: str                 # kaynak cihaz
    fc: int
    addr: int = 0
    qty: int = 1
    values: tuple = ()
    unit: int = 1
    label: str = C.NORMAL
    raw: bytes | None = None  # tekrar saldırısında yakalanmış paketin aynısı


class Schedule:
    """Tüm aktörlerin olaylarını üretir."""

    def __init__(self, seed: int = C.SEED):
        self.rng = np.random.default_rng(seed)
        self.events: list[Event] = []
        self.episodes: list[dict] = []

    # ---- normal cihazlar ---------------------------------------------------
    def _periodic(self, start, end, period, jitter):
        t = start + self.rng.uniform(0, period)
        while t < end:
            yield t
            t += period + self.rng.normal(0, jitter)

    def add_normal_traffic(self, T: float):
        r = self.rng
        for hmi in ("HMI-1", "HMI-2"):
            for t in self._periodic(0, T, 0.5, 0.03):          # proses değerleri
                self.events.append(Event(t, hmi, 3, 0, 10))
            for t in self._periodic(0, T, 1.0, 0.05):          # pompa/vana durumları
                self.events.append(Event(t, hmi, 1, 0, 16))
            # Operatör ayar değeri değişiklikleri (meşru yazma işlemleri)
            t = r.exponential(90)
            while t < T:
                self.events.append(Event(t, hmi, 6, 20, 1, (int(r.integers(*C.SETPOINT_RANGE)),)))
                if r.random() < 0.15:                           # bakım: kısa yazma serisi
                    for k in range(int(r.integers(3, 7))):
                        fc = int(r.choice([5, 6]))
                        val = (int(r.integers(0, 2)),) if fc == 5 else (int(r.integers(*C.SETPOINT_RANGE)),)
                        self.events.append(Event(t + 0.4 * (k + 1), hmi, fc,
                                                 int(r.integers(0, 10)), 1, val))
                t += r.exponential(90)

        for t in self._periodic(0, T, 2.0, 0.1):               # veri kayıt sunucusu
            if r.random() < 0.003:                              # nadir yapılandırma hatası
                self.events.append(Event(t, "Historian", 4, 120, 20))
            else:
                self.events.append(Event(t, "Historian", 4, 0, 20))

        t = r.exponential(600)                                  # mühendislik bilgisayarı
        while t < T:
            k = 0
            for _ in range(int(r.integers(4, 12))):
                fc = int(r.choice([3, 16, 43], p=[0.6, 0.3, 0.1]))
                if fc == 16:
                    ev = Event(t + k, "EWS", 16, 30, 5, tuple(int(v) for v in r.integers(20, 80, 5)))
                else:
                    ev = Event(t + k, "EWS", fc, 30, 10)
                self.events.append(ev)
                k += r.uniform(0.5, 3.0)
            t += r.exponential(600)

    # ---- saldırılar ---------------------------------------------------------
    def _dos(self, src, t0, t1):
        rate = self.rng.uniform(25, 350)                        # istek/sn
        t = t0
        while t < t1:
            self.events.append(Event(t, src, 3, int(self.rng.integers(0, 50)), 50, label="DoS"))
            t += self.rng.exponential(1 / rate)

    def _recon(self, src, t0, t1):
        r = self.rng
        rate = r.uniform(2, 20)
        probes = [(fc, a) for fc in (1, 2, 3, 4) for a in range(0, 300, int(r.integers(5, 25)))]
        r.shuffle(probes)
        t, i = t0, 0
        while t < t1:
            if r.random() < 0.12:                               # cihaz parmak izi
                ev = Event(t, src, int(r.choice([8, 17, 43])), unit=int(r.integers(1, 248)), label="Kesif")
            else:
                fc, a = probes[i % len(probes)]
                i += 1
                ev = Event(t, src, fc, a, int(r.integers(1, 10)), unit=int(r.integers(1, 5)), label="Kesif")
            self.events.append(ev)
            t += r.exponential(1 / rate)

    def _blend_polling(self, src, t0, t1, label):
        """Saldırganın HMI gibi görünmek için yaptığı düzenli okumalar."""
        for t in self._periodic(t0, t1, 0.5, 0.03):
            self.events.append(Event(t, src, 3, 0, 10, label=label))

    def _injection(self, src, t0, t1):
        r = self.rng
        self._blend_polling(src, t0, t1, "KomutEnjeksiyonu")
        rate = r.uniform(0.3, 2.0)
        t = t0 + r.uniform(0, 2)
        while t < t1:
            if r.random() < 0.6:                                # pompa/vana komutu
                if r.random() < 0.5:
                    ev = Event(t, src, 5, int(r.integers(0, 16)), 1, (int(r.integers(0, 2)),))
                else:
                    ev = Event(t, src, 15, 0, 8, tuple(int(v) for v in r.integers(0, 2, 8)))
            else:                                               # kontrol register'ı
                ev = Event(t, src, 6, int(r.integers(0, 10)), 1, (int(r.integers(0, 100)),))
            ev.label = "KomutEnjeksiyonu"
            self.events.append(ev)
            t += r.exponential(1 / rate)

    def _replay(self, src, t0, t1, captured: list[bytes]):
        r = self.rng
        rate = r.uniform(1.5, 6.0)
        t, i = t0, 0
        while t < t1:
            self.events.append(Event(t, src, captured[i % len(captured)][7], raw=captured[i % len(captured)],
                                     label="Tekrar"))
            i += 1
            t += r.exponential(1 / rate)

    def _fdi(self, src, t0, t1):
        r = self.rng
        self._blend_polling(src, t0, t1, "VeriManipulasyonu")
        rate = r.uniform(0.2, 1.0)
        drift = r.uniform(0.3, 1.5)                             # yavaş kayan sahte değer
        base = r.integers(*C.SETPOINT_RANGE)
        t = t0 + r.uniform(0, 2)
        while t < t1:
            val = int(base + drift * (t - t0))
            if r.random() < 0.5:
                ev = Event(t, src, 6, 20, 1, (val,))
            else:
                ev = Event(t, src, 16, 40, 4, tuple(val + int(v) for v in r.integers(-3, 4, 4)))
            ev.label = "VeriManipulasyonu"
            self.events.append(ev)
            t += r.exponential(1 / rate)

    def add_attacks(self, T: float):
        """Saldırı bölümlerini zaman eksenine yerleştirir.

        Her saldırı türünün bölümleri hem eğitim (ilk %70) hem test (son %30)
        dönemine düşecek şekilde dağıtılır; böylece zaman bazlı ayrımda
        test setinde her sınıf bulunur.
        """
        r = self.rng
        split = C.TRAIN_FRACTION * T
        n_train = int(round(C.EPISODES_PER_ATTACK * C.TRAIN_FRACTION))   # 6
        n_test = C.EPISODES_PER_ATTACK - n_train                         # 2 (en az)
        for period, (lo, hi), n in (("train", (0, split), n_train), ("test", (split, T), n_test)):
            types = [a for a in C.ATTACKS for _ in range(n)]
            r.shuffle(types)
            slot = (hi - lo) / len(types)
            for k, atk in enumerate(types):
                dur = r.uniform(*C.EPISODE_LEN_S)
                dur = min(dur, slot - 5)
                t0 = lo + k * slot + r.uniform(0, slot - dur)
                t1 = t0 + dur
                src = f"ATK-{len(self.episodes):02d}"
                self.episodes.append(dict(src=src, attack=atk, t0=t0, t1=t1, period=period))
                if atk == "DoS":
                    self._dos(src, t0, t1)
                elif atk == "Kesif":
                    self._recon(src, t0, t1)
                elif atk == "KomutEnjeksiyonu":
                    self._injection(src, t0, t1)
                elif atk == "VeriManipulasyonu":
                    self._fdi(src, t0, t1)
                elif atk == "Tekrar":
                    self.episodes[-1]["needs_capture"] = True

    def finalize(self):
        self.events.sort(key=lambda e: e.t)


# ---------------------------------------------------------------------------
# 4) Trafiği gerçek PLC'ye gönderme ve kaydetme
# ---------------------------------------------------------------------------

FIELDS = ["t", "src", "tid", "unit", "fc", "addr", "qty", "value", "req_len",
          "resp_len", "resp_fc", "exc_code", "label"]


def run(out_csv=C.RAW_LOG, T: float = C.SIM_DURATION_S, seed: int = C.SEED) -> dict:
    start_plc()
    sch = Schedule(seed)
    sch.add_normal_traffic(T)
    sch.add_attacks(T)

    # Tekrar saldırısı: saldırgan, bölümden önceki 60 sn'deki HMI paketlerini
    # "dinleyip" aynı byte dizisiyle yeniden gönderir. Bunun için normal HMI
    # paketlerinin işlem kimliklerini önceden hesaplıyoruz.
    sch.finalize()
    tids: dict[str, int] = {}
    reconnect_rng = np.random.default_rng(seed + 1)
    adu_of: dict[int, bytes] = {}
    for i, ev in enumerate(sch.events):
        if ev.src.startswith("HMI"):
            # HMI bazen yeniden bağlanır; işlem kimliği 1'den yeniden başlar
            if reconnect_rng.random() < 1 / 2000:
                tids[ev.src] = 0
            tids[ev.src] = tids.get(ev.src, 0) % 65535 + 1
            adu_of[i] = build_adu(tids[ev.src], ev.unit, build_pdu(ev.fc, ev.addr, ev.qty, list(ev.values)))
    hmi_idx = [i for i in adu_of]
    hmi_t = np.array([sch.events[i].t for i in hmi_idx])
    for ep in sch.episodes:
        if ep.get("needs_capture"):
            lo = np.searchsorted(hmi_t, ep["t0"] - 60)
            hi = np.searchsorted(hmi_t, ep["t0"])
            cand = [adu_of[hmi_idx[j]] for j in range(lo, hi)]
            # yazma paketlerini tercih et (asıl zarar veren onlar), yoksa okumalar
            writes = [c for c in cand if c[7] in (5, 6, 15, 16)]
            captured = (writes + cand)[: int(sch.rng.integers(8, 25))]
            sch._replay(ep["src"], ep["t0"], ep["t1"], captured)
    sch.finalize()

    # Her kaynak için ayrı TCP bağlantısı
    socks: dict[str, socket.socket] = {}
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    n = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        tids = {}
        reconnect_rng = np.random.default_rng(seed + 1)
        for ev in sch.events:
            if ev.src not in socks:
                s = socket.create_connection((C.PLC_HOST, C.PLC_PORT))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                socks[ev.src] = s
            if ev.raw is not None:
                adu = ev.raw
            else:
                if ev.src.startswith("HMI") and reconnect_rng.random() < 1 / 2000:
                    tids[ev.src] = 0
                tids[ev.src] = tids.get(ev.src, 0) % 65535 + 1
                adu = build_adu(tids[ev.src], ev.unit, build_pdu(ev.fc, ev.addr, ev.qty, list(ev.values)))
            sock = socks[ev.src]
            sock.sendall(adu)
            head = _recv_exact(sock, 7)
            length = struct.unpack(">H", head[4:6])[0]
            body = _recv_exact(sock, length - 1)
            resp_fc = body[0]
            exc = body[1] if resp_fc & 0x80 else 0
            tid, _, _, unit = struct.unpack(">HHHB", adu[:7])
            fc = adu[7]
            addr = struct.unpack(">H", adu[8:10])[0] if len(adu) >= 10 and fc not in (8, 17, 43) else -1
            if fc in (5, 6):
                qty, value = 1, struct.unpack(">H", adu[10:12])[0]
            elif fc in (15, 16, 1, 2, 3, 4):
                qty = struct.unpack(">H", adu[10:12])[0]
                value = struct.unpack(">H", adu[13:15])[0] if fc == 16 else -1
            else:
                qty, value = 0, -1
            w.writerow([f"{ev.t:.4f}", ev.src, tid, unit, fc, addr, qty, value, len(adu),
                        7 + len(body), resp_fc, exc, ev.label])
            n += 1
    for s in socks.values():
        s.close()
    return dict(n_requests=n, wall_seconds=round(time.time() - t_start, 1),
                episodes=sch.episodes)


if __name__ == "__main__":
    info = run()
    print(info["n_requests"], "istek,", info["wall_seconds"], "sn")
