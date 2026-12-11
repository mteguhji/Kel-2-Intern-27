```bash
cd Kel-2-Intern-27-reverse

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Mode Normal (sama seperti misi utama)
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0 --loop-hz 0

# 2. Mode Pulang-Pergi penuh (--reverse):
#    River 1-2-3 -> Hitam -> Belok Kiri -> Kuning -> Tabrak Biru
#    -> Mundur -> Putari Biru -> Kuning Kiri -> Hitam (kanan) -> Belok Kanan -> River 3-2-1 -> SELESAI
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0 --loop-hz 0 --reverse

# 3. Mode Langsung Pulang dari dekat Bola Biru (--reverse-only):
#    Cocok jika misi utama sudah selesai di ujung dekat bola biru lalu program dimatikan
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0 --loop-hz 0 --reverse-only

# 4. Tes preview kamera minimal (kotak deteksi + FPS + Speed & Arah)
python3 main.py --camera 0 --device xpu --loop-hz 0 --reverse --show

# 5. Mode Visual Debugging lengkap (garis 320px, garis kuning y_batas, koneksi waypoint gerbang, error_x)
python3 main.py --camera 0 --device xpu --loop-hz 0 --reverse --debug
```
