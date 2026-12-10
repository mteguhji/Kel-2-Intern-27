# Kel-2-Intern-27

Sistem otonom kapal ArduPilot Rover (kemudi servo + thruster / Ackermann) berbasis **Direct OpenVINO Runtime (`YOLO26n` 6 kelas)** dengan arsitektur **OOP modular**, dioptimalkan penuh untuk **Intel NUC Gen 10 (Core i3-10110U)** dan webcam USB.

---

## 1. Mulai Cepat (1x Clone di NUC)

```bash
git clone https://github.com/mteguhji/Kel-2-Intern-27.git
cd Kel-2-Intern-27

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Mode Lomba di NUC (Intel UHD iGPU, headless tanpa GUI)
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0
```

*(Di Ubuntu NUC, pastikan driver OpenCL Intel & izin serial/kamera sudah aktif: `sudo apt install intel-opencl-icd v4l-utils` dan `sudo usermod -aG dialout,video $USER`.)*

---

## 2. Lintasan Misi

```mermaid
flowchart LR
    S(["Start"]) --> G1["Gerbang 1 (Hijau Kiri, Merah Kanan)"]
    G1 --> G2["Gerbang 2 (Zig-Zag)"]
    G2 --> G3["Gerbang 3"]
    G3 --> H["Lewati Bola Hitam (Posisi di Kiri Kapal)"]
    H --> B["Belok Kiri (70-120 deg)"]
    B --> K["Foto Box Kuning (Simpan JPG)"]
    K --> BB["Lurus & Tabrak Bola Biru"]
    BB --> E(["SELESAI (HOLD + Disarm)"])
```

---

## 3. Struktur Proyek & Arsitektur OOP

```mermaid
flowchart LR
    CAM["ThreadedCamera (kapal/camera.py)"] --> DET["FastDetector Direct OpenVINO (kapal/detector.py)"]
    DET --> TRK["BuoyTracker ID per Bola (kapal/tracker.py)"]
    TRK --> EST["GateEstimator & GateCounter (kapal/tracker.py)"]
    EST --> MIS["MissionController State Machine (kapal/mission.py)"]
    VEH["VehicleController MAVLink (kapal/vehicle.py)"] -- "VehicleState (10 Hz)" --> MIS
    MIS -- "Command (maju, belok)" --> VEH
    VEH -- "SET_POSITION_TARGET_LOCAL_NED" --> FC["Pixhawk / SITL ArduRover"]
```

| File | Class Utama | Peran |
|---|---|---|
| [main.py](main.py) | `AutonomousBoatRunner` | Entry point, orkestrator utama, & CLI |
| [kapal/config.py](kapal/config.py) | `Config` | Pusat seluruh parameter koneksi, batas aman, kamera, deteksi, & misi |
| [kapal/models.py](kapal/models.py) | `State`, `Detection`, `Gate`, `Scene`, `VehicleState`, `Command`, `MissionStatus` | Kontrak data ringan (`@dataclass(slots=True)`) |
| [kapal/camera.py](kapal/camera.py) | `ThreadedCamera`, `FrameEnhancer` | Grabber thread zero-lag untuk webcam live, sinkronisasi `--speed` untuk video, & CLAHE ringan opsional (`--enhance`) |
| [kapal/detector.py](kapal/detector.py) | `FastDetector`, `gambar_deteksi_minimal()` | **Direct OpenVINO** tanpa PyTorch/Ultralytics + tampilan minimal (hanya kotak deteksi & FPS) |
| [kapal/tracker.py](kapal/tracker.py) | `BuoyTracker`, `GateEstimator`, `GateCounter` | Pelabelan ID bola berbasis `last_pixel`, filter kemiringan `<= 30%`, penguncian pasangan `(hijau#id, merah#id)`, & penghitung 3 gerbang |
| [kapal/mission.py](kapal/mission.py) | `MissionController` | State machine lengkap + kontroler proporsional dengan EMA smoothing & deadzone |
| [kapal/laju.py](kapal/laju.py) | `PenyetaraFrame` | Menyetarakan parameter "per frame" (EMA, `n_stabil`, dll.) ke 12 Hz agar perilaku kapal sama di FPS berapa pun |
| [kapal/vehicle.py](kapal/vehicle.py) | `VehicleController` | Komunikasi MAVLink non-blocking (reader thread, sender `kirim_hz` 12 Hz, GCS heartbeat, deadman `0,5 s`, `amankan()`) |
| [tools/benchmark.py](tools/benchmark.py) | — | Ukur latensi inferensi CPU vs iGPU dan FPS webcam nyata (jalankan di NUC) |
| [tools/simulasi_misi.py](tools/simulasi_misi.py) | — | Simulasi closed-loop misi tanpa kapal/SITL untuk cek logika sebelum turun ke air |
| [best_openvino_model/](best_openvino_model/) | `YOLO26n` (6 kelas) | Model OpenVINO IR (`best.xml`, `best.bin` 9,2 MB, `metadata.yaml`: `Ball Black`, `Ball_Blue`, `Ball_Green`, `Ball_Red`, `Blue_Box`, `Yellow_Box`) |
| [requirements.txt](requirements.txt) | — | 5 paket ringan untuk NUC (tanpa PyTorch/Ultralytics) |

---

## 4. State Machine & Keselamatan

```mermaid
stateDiagram-v2
    [*] --> CARI_GERBANG
    CARI_GERBANG --> LEWATI_GERBANG : Pasangan hijau-merah valid
    CARI_GERBANG --> FAILSAFE_BERHENTI : Timeout 30 s

    LEWATI_GERBANG --> CARI_GERBANG : Gerbang 1 atau 2 terlewati
    LEWATI_GERBANG --> CARI_HITAM : Gerbang ke-3 terlewati
    LEWATI_GERBANG --> SELESAI : Gerbang ke-3 (mode river-only)

    CARI_HITAM --> LEWATI_HITAM : Bola hitam terlihat
    CARI_HITAM --> FAILSAFE_BERHENTI : Timeout 30 s

    LEWATI_HITAM --> BELOK_KIRI : Hitam di kiri sudah dekat, hilang, dan buritan aman

    BELOK_KIRI --> DEKATI_BIRU : Belok cukup dan kuning sudah terfoto sambil belok
    BELOK_KIRI --> ARAHKAN_KUNING : Belok cukup dan kuning belum terfoto

    ARAHKAN_KUNING --> FOTO_KUNING : Kuning stabil di tengah layar
    ARAHKAN_KUNING --> KEMBALI_KE_BIRU : Timeout / batas sudut cari kuning

    FOTO_KUNING --> KEMBALI_KE_BIRU : Foto JPG tersimpan
    KEMBALI_KE_BIRU --> DEKATI_BIRU : Bola biru terlihat
    KEMBALI_KE_BIRU --> CARI_BIRU : Heading kembali ke jalur biru

    CARI_BIRU --> DEKATI_BIRU : Bola biru terlihat
    CARI_BIRU --> FAILSAFE_BERHENTI : Timeout 30 s

    DEKATI_BIRU --> TABRAK_BIRU : Bola biru dekat dan lurus
    DEKATI_BIRU --> CARI_BIRU : Bola biru hilang lebih dari 3 s

    TABRAK_BIRU --> SELESAI : Durasi dorong 2 s selesai
    FAILSAFE_BERHENTI --> [*]
    SELESAI --> [*]
```

- **Kendali Ackermann (servo + thruster):** Python mengirim `(maju m/s, belok deg/s)` ke Pixhawk (`MAV_FRAME_BODY_NED`); ArduRover menerjemahkannya ke `SERVO1_FUNCTION = 26` (`GroundSteering`) dan `SERVO3_FUNCTION = 70` (`Throttle`). Saat menengahkan box kuning dan scan tetap diberi dorongan maju kecil (`0,2–0,3 m/s`).
- **Deadman Watchdog (`0,5 s`):** jika deteksi/misi macet > 0,5 detik, thread pengirim langsung mengirim `maju=0, belok=0`.
- **Operator Selalu Menang:** jika mode diubah dari RC/Mission Planner (`!= GUIDED`) atau di-disarm, program langsung berhenti tanpa melawan.
- **Otomatis Aman:** selesai / error / `Ctrl+C` otomatis mengirim `HOLD` dan `disarm`.

---

## 5. Perintah Pengujian

```bash
# 1. Mode Lomba di NUC (Direct OpenVINO Intel UHD iGPU, headless)
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0

# 2. Tambah --enhance jika webcam gelap/pudar
python3 main.py --camera /dev/v4l/by-id/<kamera> --device xpu --alamat /dev/ttyACM0 --enhance

# 3. Tes di SITL + preview minimal (hanya kotak deteksi + FPS)
python3 main.py --camera 0 --mirror --river-only --show

# 4. Tes koneksi Pixhawk tanpa arm/gerak
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0 --dry-run

# 5. Tes kamera & deteksi murni tanpa SITL/Pixhawk
python3 main.py --camera 0 --no-mavlink --show

# 6. Benchmark di NUC: device mana yang tercepat + FPS webcam sebenarnya
python3 tools/benchmark.py --camera 0

# 7. Simulasi misi tanpa kapal (cek logika setelah mengubah parameter/kode)
python3 tools/simulasi_misi.py --banyak 20
```

---

## 6. Performa & FPS

- **Batas FPS loop** diatur `loop_hz` di [kapal/config.py](kapal/config.py) (default 30) atau `--loop-hz`. FPS nyata = yang paling kecil di antara `loop_hz`, FPS webcam, dan `1000 / latensi inferensi`.
- Program mencetak `[STAT] FPS loop ... | inferensi rata-rata ... ms` tiap 10 detik (`--stat 0` untuk mematikan), jadi FPS tetap terlihat walau headless.
- **Pilih device tercepat** dengan `tools/benchmark.py`. Di i3-10110U, CPU bisa lebih cepat daripada UHD 620; pakai `--device cpu` jika begitu.
- **Webcam** bisa menurunkan FPS sendiri di tempat gelap (auto-exposure). Cek dengan `tools/benchmark.py --camera 0`, lalu matikan: `v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0`.
- **Perilaku kapal tidak berubah saat FPS naik**: parameter per-frame (`ema_steering`, `n_stabil`, `fallback_hitam_frames`, `frame_tahan_kuning`) disetarakan otomatis ke `hz_referensi` = 12 Hz oleh [kapal/laju.py](kapal/laju.py). Perintah ke Pixhawk tetap dikirim `kirim_hz` = 12 Hz.
- Throttling: chip 15 W berbagi daya CPU & iGPU. Set governor `performance` (`sudo cpupower frequency-set -g performance`) dan pastikan pendinginan baik; tes minimal 5–10 menit.
