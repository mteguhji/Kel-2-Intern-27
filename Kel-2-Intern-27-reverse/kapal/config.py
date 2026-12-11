"""Semua pengaturan program sistem otonom kapal (Kel-2-Intern-27).

Panduan cepat:
  - Pengaturan yang paling sering diubah di lapangan ada di bagian ATAS file ini.
  - Simpan file lalu jalankan `python3 main.py`.
  - Nilai di bawah ini juga bisa ditimpa sementara lewat argumen CLI (lihat `python3 main.py --help`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# ================================================================ 1. KONEKSI
# SITL di device lain  : "tcp:192.168.1.20:5762"  (isi dengan IP Device B)
# SITL di device ini   : "tcp:127.0.0.1:5762"
# Pixhawk lewat USB    : "/dev/ttyACM0" (Linux) atau "COM5" (Windows)
ALAMAT = "tcp:127.0.0.1:5762"
BAUD = 115200  # hanya untuk port serial; radio telemetri biasanya 57600

ID_PROGRAM = 254  # jangan 255 (itu ID Mission Planner)
BATAS_HEARTBEAT = 5.0  # detik tanpa heartbeat sebelum dianggap putus

# ============================================================== 2. BATAS AMAN
# Naikkan hanya setelah kapal terbukti stabil di air.
BATAS_KECEPATAN = 2.0  # m/s
BATAS_BELOK = 45.0     # derajat/detik (+ = kanan, - = kiri)
BATAS_JARAK = 200.0    # meter, batas jarak maksimum dari posisi awal

# ====================================================== 3. ACUAN GERAK & RATE
LAJU_WAYPOINT = 1.5  # m/s
RADIUS_SAMPAI = 3.0  # meter

# Laju loop visi dan laju kirim MAVLink sengaja DIPISAH:
# - LOOP_HZ    : batas FPS kamera+YOLO (30.0 = ikuti webcam 30 FPS; 0.0 = tanpa batas/benchmark)
# - MAVLINK_HZ : laju kirim perintah ke Pixhawk (tetap stabil 12 Hz agar serial/USB tidak jenuh)
LOOP_HZ = 30.0
MAVLINK_HZ = 12.0

# ========================================================== 4. MODEL & KAMERA
MODEL_PATH = ROOT_DIR / "best_openvino_model"
FOTO_DIR = ROOT_DIR / "foto"
KAMERA: int | str = 0
FPS_KAMERA = 30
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
    telemetri_hz: float = 10.0         # frekuensi request telemetri dari Pixhawk (Hz)
    mavlink_hz: float = MAVLINK_HZ     # frekuensi kirim perintah gerak ke Pixhawk (Hz)
    batas_heartbeat: float = BATAS_HEARTBEAT
    konfirmasi_gerak: bool = True

    # -------------------------------------------------------- Batas Keselamatan
    batas_kecepatan: float = BATAS_KECEPATAN  # m/s
    batas_belok: float = BATAS_BELOK          # deg/s (+ = kanan, - = kiri)
    batas_jarak: float = BATAS_JARAK          # meter
    laju_waypoint: float = LAJU_WAYPOINT      # m/s
    radius_sampai: float = RADIUS_SAMPAI      # meter
    loop_hz: float = LOOP_HZ                  # target FPS visi (0 = tanpa batas/sleep)
    deadman_timeout: float = 0.5              # detik tanpa command baru -> kapal berhenti

    # ------------------------------------------------------- Kamera & Webcam
    kamera: int | str = KAMERA
    lebar: int = 640
    tinggi: int = 480
    fps_kamera: int = FPS_KAMERA
    fourcc: str = "MJPG"
    mirror: bool = False
    enhance_webcam: bool = False  # aktifkan hanya jika webcam sangat gelap/pudar
    video_start_sec: float = 0.0
    video_speed: float = 1.0      # 1.0 = real-time untuk file video, 0 = tanpa skip

    # ------------------------------------------------------ Detektor & Tracker
    device: str = DEVICE          # xpu (Intel UHD iGPU) / cpu / 0 (CUDA)
    imgsz: int = 512
    min_conf: float = 0.45        # ambang confidence deteksi
    iou_nms: float = 0.45
    min_area: float = 0.0005      # luas minimum kotak terhadap luas frame
    track_max_dist_px: float = 95.0
    track_max_hilang: float = 0.85
    kelas_map: dict[str, str] = field(default_factory=_default_kelas_map)

    # ------------------------------------------------------------ Kontrol Gerak
    # Catatan: `ema_steering` otomatis dikonversi berbasis dt terhadap `ema_ref_hz`,
    # sehingga respons kemudi tetap sama di 12 FPS, 20 FPS, maupun 30+ FPS.
    kp_belok: float = 35.0
    faktor_min: float = 0.4
    ema_steering: float = 0.65    # 0..1 pada ema_ref_hz (semakin kecil semakin halus)
    ema_ref_hz: float = 12.0      # frekuensi acuan kalibrasi EMA
    deadzone_error_x: float = 0.03
    laju_scan: float = 15.0       # deg/s saat memindai target
    laju_maju_scan: float = 0.3   # Ackermann butuh maju pelan agar servo dapat membelok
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
    durasi_fallback_hitam: float = 0.16    # detik minimum bola hitam konsisten (tahan FPS tinggi)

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
    mode_foto: str = "tengah"              # "tengah" atau "sambil_jalan"
    tol_tengah: float = 0.08
    n_stabil: int = 3
    durasi_stabil_kuning: float = 0.16     # detik minimum kuning stabil di tengah (tahan FPS tinggi)
    durasi_tahan_kuning: float = 0.40      # detik menahan arah saat kuning berkedip hilang
    kp_kuning: float = 25.0
    laju_cari_kuning: float = 20.0
    laju_maju_arahkan_kuning: float = 0.2  # speed kecil (bukan 0) agar Ackermann tetap bisa belok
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

    # ---------------------------------------------------- Mode Reverse (Eksperimen)
    reverse_mission: bool = False          # --reverse: pulang-pergi penuh setelah tabrak biru
    reverse_only: bool = False             # --reverse-only: langsung pulang dari posisi bola biru
    rev_opsi: str = "auto"                 # "auto" (opsi 1+2 aktif), "1" (mundur cari biru), "2" (skip/hindari ke kuning)
    laju_mundur_biru: float = 0.55         # m/s saat mundur menjauhi / mencari bola biru
    durasi_mundur_min: float = 1.2         # detik minimum mundur setelah bola biru terlihat
    durasi_mundur_maks: float = 2.8        # detik maksimum mundur setelah bola biru terlihat
    timeout_mundur_biru: float = 20.0      # detik maksimum mundur terus jika bola biru belum terdeteksi (15-30 dtk)
    area_aman_mundur: float = 0.008        # area_ratio biru dianggap cukup aman untuk mulai orbit
    laju_orbit_biru: float = 0.60          # m/s saat memutari / menghindari bola biru
    laju_belok_orbit: float = 28.0         # deg/s saat manuver mengitari / menghindari bola biru
    sudut_buka_orbit: float = 50.0         # derajat buka haluan kiri agar tidak menyenggol biru
    sudut_putar_orbit_min: float = 195.0   # derajat putar kanan minimal mengitari belakang biru
    sudut_putar_orbit_maks: float = 245.0  # derajat putar kanan maksimal orbit
    sudut_melambung_kanan: float = 45.0    # derajat buka haluan kanan saat hindari biru di depan box kuning
    durasi_melambung_biru: float = 3.2     # detik melambung di sisi kanan bola biru sebelum masuk kiri sejajar kuning
    jeda_aman_hitam_rev: float = 2.6       # detik maju ke Timur melewati hitam sebelum belok kanan
    durasi_selesai_river1: float = 1.6     # detik setelah bola River 1 (pulang) hilang -> langsung SELESAI (1-2 dtk)

    # ------------------------------------------------------------------ Timeout
    timeout_cari: float = 30.0
    timeout_cari_hitam: float = 30.0
    timeout_biru: float = 30.0
