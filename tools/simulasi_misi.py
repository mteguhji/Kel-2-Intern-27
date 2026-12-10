"""Simulator closed-loop misi tanpa kapal, kamera, maupun SITL.

Kamera virtual memproyeksikan bola/box di dunia 2D menjadi bounding box, lalu kode misi
yang SAMA dengan di kapal (BuoyTracker -> GateEstimator -> MissionController) mengemudikan
kapal virtual sederhana. Dipakai untuk memastikan perubahan logika/parameter tidak membuat
misi gagal atau crash sebelum dicoba di air.

Contoh:
    python3 tools/simulasi_misi.py                     # 1 kali, 30 Hz, tanpa noise
    python3 tools/simulasi_misi.py --hz 12 --seed 5    # dengan noise deteksi (seed != 0)
    python3 tools/simulasi_misi.py --banyak 20         # 20 seed sekaligus, ringkasan hasil

Model dunia sengaja sederhana (bukan pengganti SITL/uji lapangan): kamera pinhole HFOV 70°,
tinggi 0,6 m, kapal orde-1 (kecepatan & laju belok langsung mengikuti perintah dengan lag).
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kapal.config import Config  # noqa: E402
from kapal.detector import buat_deteksi  # noqa: E402
from kapal.mission import MissionController  # noqa: E402
from kapal.models import Detection, State, VehicleState  # noqa: E402
from kapal.tracker import BuoyTracker, GateEstimator  # noqa: E402

LEBAR, TINGGI = 640, 480
FOKUS = (LEBAR / 2) / math.tan(math.radians(70.0) / 2)
TINGGI_KAMERA = 0.6
JARAK_PANDANG = 25.0

# (kelas, x timur [m], y utara [m], lebar [m], tinggi [m]); kapal mulai di (0, 0) menghadap utara.
DUNIA = [
    ("hijau", -2.0, 8.0, 0.4, 0.4), ("merah", 2.0, 8.0, 0.4, 0.4),
    ("hijau", -1.5, 18.0, 0.4, 0.4), ("merah", 2.5, 18.0, 0.4, 0.4),
    ("hijau", -2.0, 28.0, 0.4, 0.4), ("merah", 2.0, 28.0, 0.4, 0.4),
    ("hitam", -1.3, 37.0, 0.4, 0.4),
    ("kuning", -9.0, 35.5, 0.6, 0.6),
    ("biru", -13.3, 27.0, 0.5, 0.5),
]


def kamera_virtual(x: float, y: float, heading: float, rng: random.Random, noise: bool, min_area: float) -> list[Detection]:
    """Proyeksikan objek dunia ke bounding box di frame 640x480."""
    h = math.radians(heading)
    depan = (math.sin(h), math.cos(h))
    kanan = (math.cos(h), -math.sin(h))
    hasil: list[Detection] = []
    for kelas, ox, oy, lebar_m, tinggi_m in DUNIA:
        dx, dy = ox - x, oy - y
        jarak = dx * depan[0] + dy * depan[1]
        samping = dx * kanan[0] + dy * kanan[1]
        if jarak < 0.4 or math.hypot(dx, dy) > JARAK_PANDANG:
            continue
        cx = LEBAR / 2 + FOKUS * samping / jarak
        setengah = FOKUS * lebar_m / 2 / jarak
        y2 = TINGGI / 2 + FOKUS * TINGGI_KAMERA / jarak
        y1 = TINGGI / 2 + FOKUS * (TINGGI_KAMERA - tinggi_m) / jarak
        if noise:
            cx += rng.uniform(-2, 2)
            if rng.random() < 0.05:  # 5% deteksi hilang
                continue
        x1, x2 = cx - setengah, cx + setengah
        if x2 < 0 or x1 > LEBAR or y1 > TINGGI:
            continue
        x1, x2 = max(0.0, x1), min(float(LEBAR), x2)
        y1, y2 = max(0.0, y1), min(float(TINGGI), y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        det = buat_deteksi(kelas, 0.85, x1, y1, x2, y2, LEBAR, TINGGI)
        if det.area_ratio >= min_area:
            hasil.append(det)
    return hasil


def simulasi(hz: float, seed: int, durasi_maks: float = 240.0, verbose: bool = False) -> dict:
    cfg = Config()
    tracker, estimator, misi = BuoyTracker(cfg), GateEstimator(cfg), MissionController(cfg)
    rng = random.Random(seed)
    x = y = heading = v = yaw_rate = 0.0
    dt = 1.0 / hz
    foto = 0
    status = None
    t = 0.0
    prev_state = None
    for i in range(int(durasi_maks * hz)):
        t = 100.0 + i * dt
        dets = tracker.update(kamera_virtual(x, y, heading, rng, seed != 0, cfg.min_area), t)
        scene = estimator.bangun_scene(dets, t, kunci_pasangan=misi.locked_pair, abaikan_ids=misi.passed_ids)
        lat = -7.0 + y / 111_320.0
        lon = 112.0 + x / (111_320.0 * math.cos(math.radians(-7.0)))
        veh = VehicleState(t, "GUIDED", True, lat, lon, heading % 360.0, v, yaw_rate, 3, True, 0.1)
        cmd, status = misi.step(scene, veh, t)
        if cmd.ambil_foto:
            foto += 1
            misi.konfirmasi_foto(True)
        if verbose and status.state != prev_state:
            print(f"  t={t - 100:6.2f}s  {status.state.value:<18} gerbang={status.gerbang_dilewati}  "
                  f"pos=({x:5.1f},{y:5.1f})  heading={heading % 360:5.0f}  | {status.catatan}")
            prev_state = status.state
        if status.state in (State.SELESAI, State.FAILSAFE_BERHENTI):
            break
        v += (cmd.maju - v) * min(1.0, dt / 0.5)
        yaw_rate += (cmd.belok - yaw_rate) * min(1.0, dt / 0.3)
        heading += yaw_rate * dt
        x += v * math.sin(math.radians(heading)) * dt
        y += v * math.cos(math.radians(heading)) * dt

    biru = next(o for o in DUNIA if o[0] == "biru")
    return {
        "state": status.state.value if status else "?",
        "gerbang": status.gerbang_dilewati if status else 0,
        "foto": foto,
        "durasi": t - 100.0,
        "jarak_biru": math.hypot(biru[1] - x, biru[2] - y),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Simulasi closed-loop misi Kel-2-Intern-27")
    p.add_argument("--hz", type=float, default=30.0, help="FPS loop yang disimulasikan")
    p.add_argument("--seed", type=int, default=0, help="0 = tanpa noise; selain 0 = jitter & deteksi hilang")
    p.add_argument("--banyak", type=int, default=0, help="Jalankan seed 1..N dan tampilkan ringkasan")
    args = p.parse_args()

    if args.banyak > 0:
        hasil = [simulasi(args.hz, s) for s in range(1, args.banyak + 1)]
        ringkas = Counter((r["state"], r["foto"] > 0) for r in hasil)
        print(f"{args.banyak} simulasi @ {args.hz:g} Hz:")
        for (state, ada_foto), n in sorted(ringkas.items()):
            print(f"  {state:<18} foto={'ya' if ada_foto else 'tidak':<6} : {n}x")
        sukses = sum(1 for r in hasil if r["state"] == "SELESAI" and r["foto"] > 0)
        print(f"Sukses penuh: {sukses}/{args.banyak}")
        return 0 if sukses == args.banyak else 1

    print(f"Simulasi @ {args.hz:g} Hz, seed={args.seed}:")
    r = simulasi(args.hz, args.seed, verbose=True)
    print(f"Hasil: {r['state']} | gerbang {r['gerbang']} | foto {r['foto']} | durasi {r['durasi']:.1f} s | "
          f"jarak akhir ke bola biru {r['jarak_biru']:.2f} m")
    return 0 if r["state"] == "SELESAI" else 1


if __name__ == "__main__":
    raise SystemExit(main())
