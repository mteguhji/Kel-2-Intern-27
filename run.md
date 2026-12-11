```bash
git clone https://github.com/mteguhji/Kel-2-Intern-27.git
cd Kel-2-Intern-27

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Di NUC kapal (Direct OpenVINO Intel UHD iGPU, Pixhawk USB, headless)
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0 --loop-hz 0 --show

# 2. Ukur FPS & latensi inferensi maksimum tanpa sleep (--loop-hz 0)
python3 main.py --camera 0 --device xpu --loop-hz 0 --no-mavlink --show

# 3. Bandingkan iGPU vs CPU di NUC
python3 main.py --camera 0 --device cpu --loop-hz 0 --no-mavlink --show

# 4. Mode Visual Debugging lengkap (garis 320px, garis kuning y_batas, koneksi waypoint gerbang, error_x)
python3 main.py --camera 0 --device xpu --loop-hz 0 --debug
```
