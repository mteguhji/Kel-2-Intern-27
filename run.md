```bash
git clone https://github.com/mteguhji/Kel-2-Intern-27.git
cd Kel-2-Intern-27

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Di NUC kapal (Direct OpenVINO Intel UHD iGPU, Pixhawk USB, headless)
python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0

# Cek device tercepat & FPS webcam (jalankan sekali di NUC)
python3 tools/benchmark.py --camera 0
# lalu pakai hasilnya, misalnya:
python3 main.py --camera 0 --device cpu --alamat /dev/ttyACM0
```
