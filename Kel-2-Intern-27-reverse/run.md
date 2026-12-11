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
#    Default --rev-option auto mengaktifkan Opsi 1 & Opsi 2 sekaligus:
#    - Opsi 1: biru belum ke-detect -> mundur terus s/d 20 dtk (begitu ke-detect langsung lanjut)
#    - Opsi 2: kuning ke-detect -> skip mundur & orbit biru (kecuali biru di depan kuning -> melambung kanan lalu masuk kiri sejajar kuning)
#    - River 1: 1.6 dtk setelah bola River 1 hilang -> langsung SELESAI
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0 --loop-hz 0 --reverse-only

# Pilih eksplisit Opsi 1 saja atau Opsi 2 saja bila diperlukan:
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0 --loop-hz 0 --reverse-only --rev-option 1 --rev-mundur-timeout 20
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0 --loop-hz 0 --reverse-only --rev-option 2 --rev-river1-delay 1.5

# 4. Tes preview kamera minimal (kotak deteksi + FPS + Speed & Arah)
python3 main.py --camera 0 --device xpu --loop-hz 0 --reverse --show

# 5. Mode Visual Debugging lengkap (garis 320px, garis kuning y_batas, koneksi waypoint gerbang, error_x)
python3 main.py --camera 0 --device xpu --loop-hz 0 --reverse --debug
```
