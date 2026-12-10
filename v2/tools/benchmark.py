"""Ukur kecepatan inferensi per device dan FPS webcam nyata. Jalankan langsung di NUC.

Contoh:
    python3 tools/benchmark.py                       # bandingkan CPU vs iGPU (xpu)
    python3 tools/benchmark.py --camera 0            # + ukur FPS webcam sebenarnya
    python3 tools/benchmark.py --video lomba.mp4     # pakai frame video asli, bukan frame acak

Hasilnya menunjukkan device mana yang lebih cepat dan berapa FPS maksimum yang bisa dicapai.
Pakai device tercepat lewat `python3 main.py --device cpu` atau `--device xpu`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kapal.camera import ThreadedCamera  # noqa: E402
from kapal.config import Config  # noqa: E402
from kapal.detector import FastDetector  # noqa: E402


def siapkan_frame(video: str | None, n: int, lebar: int, tinggi: int) -> list[np.ndarray]:
    if video:
        cap = cv2.VideoCapture(video)
        frames = []
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(f, (lebar, tinggi)))
        cap.release()
        if frames:
            return frames
        print(f"Video {video} tidak terbaca, memakai frame acak.")
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (tinggi, lebar, 3), dtype=np.uint8) for _ in range(n)]


def ukur_device(cfg: Config, frames: list[np.ndarray], putaran: int) -> tuple[str, list[float]]:
    det = FastDetector(cfg, warmup_frames=5)
    latensi: list[float] = []
    for _ in range(putaran):
        for f in frames:
            det.detect(f)
            latensi.append(det.last_latency_ms)
    return det.backend_name, latensi


def ukur_webcam(source: str, durasi: float, cfg: Config) -> None:
    kamera = int(source) if source.isdigit() else source
    cam = ThreadedCamera(kamera, cfg.lebar, cfg.tinggi, cfg.fourcc)
    try:
        cam.read(wait_timeout=2.0)
        n = 0
        t0 = time.monotonic()
        while time.monotonic() - t0 < durasi:
            ok, _, _ = cam.read(wait_timeout=1.0)
            n += int(ok)
        fps = n / (time.monotonic() - t0)
        print(f"\nWebcam {source}: {fps:.1f} FPS nyata (dilaporkan driver: {cam.fps:.0f} FPS)")
        if fps < 25:
            print(
                "  -> Webcam membatasi FPS. Di Linux coba matikan auto-exposure dinamis:\n"
                "     v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0  (atau exposure_auto_priority=0)\n"
                "     dan cek format: v4l2-ctl -d /dev/video0 --list-formats-ext"
            )
    finally:
        cam.release()


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark inferensi & webcam Kel-2-Intern-27")
    p.add_argument("--devices", default="cpu,xpu", help="Daftar device dipisah koma (default cpu,xpu)")
    p.add_argument("--video", default=None, help="File video untuk frame uji (default frame acak)")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--putaran", type=int, default=3)
    p.add_argument("--camera", default=None, help="Index/path webcam untuk diukur FPS-nya")
    p.add_argument("--durasi-kamera", type=float, default=5.0)
    args = p.parse_args()

    cfg0 = Config()
    frames = siapkan_frame(args.video, args.frames, cfg0.lebar, cfg0.tinggi)
    print(f"Frame uji: {len(frames)} x {args.putaran} putaran, ukuran {cfg0.lebar}x{cfg0.tinggi}")
    print(f"{'device':<10}{'backend':<26}{'median':>10}{'p90':>10}{'maks FPS':>10}")

    hasil: list[tuple[float, str]] = []
    for dev in [d.strip() for d in args.devices.split(",") if d.strip()]:
        try:
            nama, lat = ukur_device(Config(device=dev), frames, args.putaran)
        except Exception as exc:  # device tidak tersedia/driver belum terpasang
            print(f"{dev:<10}GAGAL: {exc}")
            continue
        med = statistics.median(lat)
        p90 = sorted(lat)[int(len(lat) * 0.9)]
        print(f"{dev:<10}{nama:<26}{med:>8.1f}ms{p90:>8.1f}ms{1000.0 / med:>10.1f}")
        hasil.append((med, dev))

    if hasil:
        med, dev = min(hasil)
        print(f"\nTercepat: --device {dev} (~{1000.0 / med:.0f} FPS inferensi).")
        print("Catatan: angka dari device yang fallback ke backend sama (mis. xpu -> CPU) akan serupa;")
        print("lihat kolom backend untuk device yang benar-benar dipakai.")

    if args.camera is not None:
        ukur_webcam(args.camera, args.durasi_kamera, cfg0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
