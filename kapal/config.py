"""Semua pengaturan program sistem otonom kapal (Kel-2-Intern-27).

Ubah nilai pada bagian konstanta di atas, simpan, lalu jalankan `python3 main.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- koneksi
# SITL di device lain  : "tcp:192.168.1.20:5762"  (isi dengan IP Device B)
# SITL di device ini   : "tcp:127.0.0.1:5762"
# Pixhawk lewat USB    : "/dev/ttyACM0" (Linux) atau "COM5" (Windows)
ALAMAT = "tcp:127.0.0.1:5762"
BAUD = 115200  # hanya untuk port serial, radio telemetri biasanya 57600

ID_PROGRAM = 254  # jangan 255, itu ID Mission Planner
BATAS_HEARTBEAT = 5.0  # detik tanpa heartbeat sebelum dianggap putus

# -------------------------------------------------------------- batas aman
# Naikkan hanya setelah kapal terbukti stabil.
BATAS_KECEPATAN = 2.0  # m/s
BATAS_BELOK = 45.0  # derajat/detik (positif = kanan, negatif = kiri)
BATAS_JARAK = 200.0  # meter, batas jarak maksimum dari posisi awal

# ------------------------------------------------------ acuan gerak & jarak
LAJU_WAYPOINT = 1.5  # m/s
RADIUS_SAMPAI = 3.0  # meter

# ----------------------------------------------------------- model & kamera
MODEL_PATH = ROOT_DIR / "best_openvino_model"
FOTO_DIR = ROOT_DIR / "foto"
KAMERA: int | str = 0
DEVICE = "xpu"  # xpu (Intel UHD iGPU NUC) / cpu / 0 (NVIDIA CUDA)


def _default_kelas_map() -> dict[str, str]:
    """Pemetaan nama kelas model YOLO (termasuk variasi spasi/underscore) ke grup warna."""
    return {
        "Ball_Green": "hijau",
        "Ball Green": "hijau",
        "Ball_Red": "merah",
        "Ball Red": "merah",
        "Ball_Black": "hitam",
        "Ball Black": "hitam",
        "Black_Ball": "hitam",
        "Black_Box": "hitam",
        "Yellow_Box": "kuning",
        "Yellow Box": "kuning",
        "Ball_Blue": "biru",
        "Ball Blue": "biru",
        "Blue_Box": "biru_box",
        "Blue Box": "biru_box",
    }


@dataclass(slots=True)
class Config:
    """Seluruh parameter runtime, keselamatan, kamera, deteksi, dan misi."""

    # ------------------------------------------------------------ Path & Output
    model_path: Path = field(default_factory=lambda: MODEL_PATH)
    foto_dir: Path = field(default_factory=lambda: FOTO_DIR)

    # ---------------------------------------------------------- Koneksi MAVLink
    alamat: str = ALAMAT
    baud: int = BAUD
    id_program: int = ID_PROGRAM
    telemetri_hz: float = 10.0
    batas_heartbeat: float = BATAS_HEARTBEAT
    konfirmasi_gerak: bool = True

    # -------------------------------------------------------- Batas Keselamatan
    batas_kecepatan: float = BATAS_KECEPATAN  # m/s
    batas_belok: float = BATAS_BELOK          # deg/s (+ = kanan, - = kiri)
    batas_jarak: float = BATAS_JARAK          # meter
    laju_waypoint: float = LAJU_WAYPOINT      # m/s
    radius_sampai: float = RADIUS_SAMPAI      # meter
    loop_hz: float = 12.0
    deadman_timeout: float = 0.5              # detik tanpa command baru -> berhenti

    # ------------------------------------------------------- Kamera & Webcam
    kamera: int | str = KAMERA
    lebar: int = 640
    tinggi: int = 480
    fourcc: str = "MJPG"
    mirror: bool = False
    enhance_webcam: bool = False  # aktifkan jika webcam sangat gelap/pudar
    video_start_sec: float = 0.0
    video_speed: float = 1.0      # 1.0 = real-time untuk file video, 0 = tanpa skip

    # ------------------------------------------------------ Detektor & Tracker
    device: str = DEVICE          # xpu (Intel UHD iGPU) / cpu / 0 (CUDA)
    imgsz: int = 512
    min_conf: float = 0.45        # sedikit lebih toleran untuk webcam agak buram
    iou_nms: float = 0.45
    min_area: float = 0.0005
    track_max_dist_px: float = 95.0
    track_max_hilang: float = 0.85
    kelas_map: dict[str, str] = field(default_factory=_default_kelas_map)

    # ------------------------------------------------------------ Kontrol Gerak
    kp_belok: float = 35.0
    faktor_min: float = 0.4
    ema_steering: float = 0.65    # 0..1, semakin kecil semakin halus (redam jitter webcam)
    deadzone_error_x: float = 0.03
    laju_scan: float = 15.0
    laju_maju_scan: float = 0.3   # Ackermann butuh dorongan maju pelan agar servo dapat membelokkan kapal
    laju_nudge: float = 0.45
    belok_nudge: float = 12.0
    kp_heading: float = 1.2

    # ------------------------------------------------------------- Fase Gerbang
    gerbang_hijau_kiri: bool = True
    n_gerbang: int = 3
    river_only: bool = False
    laju_gerbang: float = 1.0
    rasio_area_maks: float = 4.0
    lebar_gerbang_min: float = 0.03
    beda_y2_maks: float = 0.30
    kemiringan_gerbang_maks: float = 0.30  # maks |dy/dx| garis hijau-merah (30%)
    y_batas: float = 0.70
    lebar_dekat: float = 0.55
    debounce_hilang: float = 0.4
    jendela_lewat: float = 2.5
    cooldown_gerbang: float = 2.5
    jarak_min_gerbang: float = 3.0
    area_drop_ratio: float = 0.5
    timeout_hilang: float = 3.0
    fallback_hitam_frames: int = 3

    # -------------------------------------------------- Fase Hitam & Belok Kiri
    target_x_hitam: float = -0.5
    kp_hitam: float = 30.0
    laju_hitam: float = 0.8
    y_batas_hitam: float = 0.65
    jeda_aman_hitam: float = 1.0
    laju_belok_kiri: float = 25.0
    laju_saat_belok: float = 0.6
    sudut_belok_min: float = 70.0
    sudut_belok_maks: float = 120.0
    ambang_biru_tengah_belok: float = 0.35

    # --------------------------------------------------------- Fase Foto Kuning
    mode_foto: str = "tengah"     # "tengah" atau "sambil_jalan"
    tol_tengah: float = 0.08
    n_stabil: int = 3
    kp_kuning: float = 25.0
    laju_cari_kuning: float = 20.0
    laju_maju_arahkan_kuning: float = 0.2   # speed kecil (bukan 0) agar kapal Ackermann tetap bisa belok
    sudut_cari_kuning_maks: float = 90.0
    timeout_kuning: float = 10.0
    conf_foto: float = 0.60
    area_foto: float = 0.015
    maks_percobaan_foto: int = 3

    # --------------------------------------------------------- Fase Tabrak Biru
    tol_heading_biru: float = 10.0
    laju_kembali_biru: float = 0.4
    laju_dekat: float = 0.8
    ambang_dekat_biru: float = 0.014
    y_batas_biru: float = 0.80
    ambang_lurus: float = 0.20
    laju_tabrak: float = 1.2
    durasi_tabrak: float = 2.0

    # ------------------------------------------------------------------ Timeout
    timeout_cari: float = 30.0
    timeout_cari_hitam: float = 30.0
    timeout_biru: float = 30.0
