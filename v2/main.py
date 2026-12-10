"""Entry point sistem otonom kapal Kel-2-Intern-27 (ringan, siap Intel NUC i3 Gen 10).

Contoh pemakaian:
    # Di NUC kapal (headless, tanpa tampilan GUI agar FPS maksimal)
    python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0

    # Tes di SITL + tampilkan hanya hasil deteksi & FPS
    python3 main.py --camera 0 --show

    # Fokus 3 gerbang river saja
    python3 main.py --camera 0 --mirror --river-only --show

    # Tes deteksi + misi murni tanpa menyambungkan SITL/Pixhawk
    python3 main.py --camera 0 --no-mavlink --show

Alur satu iterasi loop:
    cek keselamatan MAVLink -> baca frame -> deteksi -> tracker -> scene -> misi
    -> (foto) -> kirim perintah -> log/tampilan -> tidur sampai periode 1/loop_hz
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2
import numpy as np

# Pastikan folder root repo selalu ada di sys.path saat dijalankan dari mana saja
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kapal.camera import ThreadedCamera  # noqa: E402
from kapal.config import Config  # noqa: E402
from kapal.detector import FastDetector, gambar_deteksi_minimal  # noqa: E402
from kapal.mission import MissionController  # noqa: E402
from kapal.models import Command, Detection, MissionStatus, State, VehicleState  # noqa: E402
from kapal.tracker import BuoyTracker, GateEstimator  # noqa: E402
from kapal.vehicle import VehicleController, VehicleError  # noqa: E402


class _BerhentiAman(Exception):
    """Loop dihentikan dengan sengaja (operator ambil alih, tombol Q, video habis, misi berakhir)."""


class FpsMeter:
    """Mengukur FPS loop (EMA untuk tampilan) dan rata-rata per jendela untuk laporan berkala."""

    def __init__(self, interval_laporan: float) -> None:
        self.interval_laporan = interval_laporan
        self.fps_halus = 0.0
        self._prev = time.perf_counter()
        self._jendela_mulai = self._prev
        self._jendela_frame = 0
        self._jendela_latensi = 0.0

    def tick(self, latensi_ms: float) -> None:
        now = time.perf_counter()
        fps_inst = 1.0 / max(now - self._prev, 1e-6)
        self._prev = now
        self.fps_halus = fps_inst if self.fps_halus == 0.0 else (0.9 * self.fps_halus + 0.1 * fps_inst)
        self._jendela_frame += 1
        self._jendela_latensi += latensi_ms

    def laporan(self) -> str | None:
        """Ringkasan FPS & latensi bila jendela laporan sudah lewat, selain itu None."""
        if self.interval_laporan <= 0:
            return None
        now = time.perf_counter()
        durasi = now - self._jendela_mulai
        if durasi < self.interval_laporan or self._jendela_frame == 0:
            return None
        fps = self._jendela_frame / durasi
        latensi = self._jendela_latensi / self._jendela_frame
        self._jendela_mulai, self._jendela_frame, self._jendela_latensi = now, 0, 0.0
        return f"FPS loop {fps:.1f} | inferensi rata-rata {latensi:.1f} ms (maks ~{1000.0 / max(latensi, 1e-3):.0f} FPS)"


class AutonomousBoatRunner:
    """Orkestrator utama yang menghubungkan kamera, detektor, tracker, misi, dan MAVLink."""

    def __init__(
        self,
        cfg: Config,
        show: bool = False,
        dry_run: bool = False,
        no_mavlink: bool = False,
        no_confirm: bool = False,
        interval_stat: float = 10.0,
    ) -> None:
        self.cfg = cfg
        self.show = bool(show)
        self.dry_run = bool(dry_run) or bool(no_mavlink)
        self.no_mavlink = bool(no_mavlink)
        self.no_confirm = bool(no_confirm)
        self.interval_stat = float(interval_stat)

        self.camera: ThreadedCamera | None = None
        self.detector: FastDetector | None = None
        self.vehicle: VehicleController | None = None
        self.tracker = BuoyTracker(cfg)
        self.estimator = GateEstimator(cfg)
        self.mission = MissionController(cfg)

        self._prev_log_key: tuple[State, int] | None = None

    # ------------------------------------------------------------ Persiapan

    def _konfirmasi_kapal_asli(self) -> None:
        if self.no_confirm or not self.cfg.konfirmasi_gerak or self.cfg.alamat.startswith("tcp:"):
            return
        print("PERINGATAN: thruster kapal asli bisa berputar.")
        if input("Area aman dan RC siap? Ketik YA: ").strip() != "YA":
            raise VehicleError("Dibatalkan operator sebelum arm.")

    def _setup(self) -> None:
        self.detector = FastDetector(self.cfg, warmup_frames=2)
        print(f"Detektor siap: {self.detector.backend_name}")

        self.camera = ThreadedCamera(
            source=self.cfg.kamera,
            width=self.cfg.lebar,
            height=self.cfg.tinggi,
            fourcc=self.cfg.fourcc,
            mirror=self.cfg.mirror,
            enhance=self.cfg.enhance_webcam,
            start_time_sec=self.cfg.video_start_sec,
            video_speed=self.cfg.video_speed,
        )
        # Pastikan kamera mampu membaca frame awal sebelum arm
        for _ in range(3):
            ok, frame, _ = self.camera.read(wait_timeout=1.5)
            if not ok or frame is None:
                raise RuntimeError("Kamera gagal membaca frame awal.")
        print(
            f"Kamera siap: source={self.camera.source}, live={self.camera.is_live}, "
            f"fps_kamera={self.camera.fps:.0f} | loop maks {self.cfg.loop_hz:.0f} Hz"
        )

        if not self.no_mavlink:
            self.vehicle = VehicleController(self.cfg)
            self.vehicle.start(timeout=15.0)
            st = self.vehicle.get_state()
            print(f"MAVLink siap: mode={st.mode}, armed={st.armed}, gps_fix={st.gps_fix}")
            if not self.dry_run:
                self._konfirmasi_kapal_asli()
                self.vehicle.set_mode("GUIDED", timeout=5.0)
                self.vehicle.pastikan_armed(timeout=60.0)
                print("Kapal ARMED di mode GUIDED. Misi berjalan (Ctrl+C untuk berhenti).")

    # ------------------------------------------------------------ Satu iterasi

    def _dummy_vehicle(self, t: float) -> VehicleState:
        """Telemetri palsu untuk mode --no-mavlink (kapal diam di GUIDED)."""
        return VehicleState(
            t=t,
            mode="GUIDED",
            armed=True,
            lat=0.0,
            lon=0.0,
            heading=0.0,
            groundspeed=0.0,
            yaw_rate=0.0,
            gps_fix=0,
            ekf_ok=True,
            umur_heartbeat=0.0,
        )

    def _baca_vehicle(self, t_mulai: float) -> VehicleState:
        """Ambil telemetri terbaru dan hentikan program bila operator ambil alih atau link putus."""
        if self.vehicle is None:
            return self._dummy_vehicle(t_mulai)
        veh = self.vehicle.get_state()
        if not self.dry_run and (self.vehicle.operator_ambil_alih or veh.mode != "GUIDED" or not veh.armed):
            raise _BerhentiAman(f"Operator ambil alih / disarm (mode={veh.mode}). Program berhenti.")
        if self.vehicle.terputus or veh.umur_heartbeat > self.cfg.batas_heartbeat:
            raise VehicleError(self.vehicle.alasan_putus or "Heartbeat autopilot putus.")
        return veh

    def _kirim(self, cmd: Command) -> None:
        if self.vehicle is not None and not self.dry_run:
            self.vehicle.set_cmd(cmd)

    def _simpan_foto_kuning(self, frame: np.ndarray) -> Path | None:
        self.cfg.foto_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.cfg.foto_dir / f"kuning_{stamp}.jpg"
        return path if cv2.imwrite(str(path), frame) else None

    def _proses_frame(
        self, frame: np.ndarray, t_frame: float, veh: VehicleState
    ) -> tuple[list[Detection], MissionStatus]:
        """Deteksi -> tracker -> scene -> misi -> (foto) -> kirim perintah."""
        assert self.detector is not None
        raw_dets = self.detector.detect(frame)
        dets = self.tracker.update(raw_dets, t_frame)
        scene = self.estimator.bangun_scene(
            dets,
            t_frame,
            kunci_pasangan=self.mission.locked_pair,
            abaikan_ids=self.mission.passed_ids,
        )
        cmd, status = self.mission.step(scene, veh, t_frame)

        if cmd.ambil_foto:
            foto_path = self._simpan_foto_kuning(frame)
            self.mission.konfirmasi_foto(foto_path is not None)
            if foto_path is not None:
                print(f"Foto box kuning tersimpan: {foto_path}")

        self._kirim(cmd)
        return dets, status

    def _log_status(self, status: MissionStatus) -> None:
        """Cetak log ringkas hanya ketika state atau progres gerbang berubah."""
        log_key = (status.state, status.gerbang_dilewati)
        if log_key != self._prev_log_key:
            print(f"[{status.state.value}] gerbang={status.gerbang_dilewati}/{self.cfg.n_gerbang} | {status.catatan}")
            self._prev_log_key = log_key

    def _tampilkan(self, frame: np.ndarray, dets: list[Detection], fps: float) -> None:
        """Preview minimal (hanya jika --show): kotak deteksi + FPS + latensi inferensi."""
        assert self.detector is not None
        tampilan = gambar_deteksi_minimal(frame, dets, fps, self.detector.last_latency_ms)
        cv2.imshow("Kel-2-Intern-27", tampilan)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise _BerhentiAman("Dihentikan lewat tombol Q.")

    # ------------------------------------------------------------ Loop utama

    def _loop(self) -> None:
        assert self.camera is not None and self.detector is not None
        periode = 1.0 / max(self.cfg.loop_hz, 1.0)
        meter = FpsMeter(self.interval_stat)
        self.camera.reset_clock()

        while True:
            t_mulai = time.monotonic()
            veh = self._baca_vehicle(t_mulai)

            ok, frame, t_frame = self.camera.read()
            if not ok or frame is None:
                self._kirim(Command(t_frame, 0.0, 0.0, "Frame kamera kosong"))
                if not self.camera.is_live:
                    raise _BerhentiAman("Video selesai.")
                time.sleep(0.02)
                continue

            dets, status = self._proses_frame(frame, t_frame, veh)
            self._log_status(status)

            meter.tick(self.detector.last_latency_ms)
            laporan = meter.laporan()
            if laporan:
                print(f"[STAT] {laporan} | {self.detector.backend_name}")
            if self.show:
                self._tampilkan(frame, dets, meter.fps_halus)

            if status.state in (State.SELESAI, State.FAILSAFE_BERHENTI):
                raise _BerhentiAman(f"Misi berakhir: {status.state.value} ({status.catatan})")

            sisa = periode - (time.monotonic() - t_mulai)
            if sisa > 0:
                time.sleep(sisa)

    def run(self) -> int:
        exit_code = 0
        try:
            self._setup()
            self._loop()
        except _BerhentiAman as info:
            print(info)
        except KeyboardInterrupt:
            print("\nDihentikan dengan Ctrl+C.")
            exit_code = 130
        except (VehicleError, RuntimeError, FileNotFoundError, OSError) as exc:
            print(f"GAGAL: {exc}")
            exit_code = 1
        finally:
            # Selalu dijalankan, termasuk saat error tak terduga: hentikan kapal & lepas perangkat.
            if self.vehicle is not None:
                if not self.dry_run:
                    self.vehicle.amankan()
                self.vehicle.stop()
            if self.camera is not None:
                self.camera.release()
            if self.show:
                cv2.destroyAllWindows()
        return exit_code


def _build_parser() -> argparse.ArgumentParser:
    cfg = Config()
    p = argparse.ArgumentParser(description="Runner sistem otonom kapal Kel-2-Intern-27 (teroptimasi NUC i3).")
    p.add_argument("--camera", default=str(cfg.kamera), help="Index webcam (0), /dev/v4l/by-id, atau file video")
    p.add_argument("--model", default=str(cfg.model_path), help="Folder OpenVINO atau file .pt/.onnx/.engine")
    p.add_argument("--device", default=cfg.device, help="Device inferensi: xpu (Intel UHD), cpu, atau 0 (CUDA)")
    p.add_argument("--alamat", default=cfg.alamat, help="Alamat MAVLink (tcp:... atau /dev/ttyACM0)")
    p.add_argument("--baud", type=int, default=cfg.baud, help="Baudrate serial Pixhawk")
    p.add_argument("--conf", type=float, default=cfg.min_conf, help="Ambang confidence deteksi (default 0.45)")
    p.add_argument("--loop-hz", type=float, default=cfg.loop_hz, help="Batas atas FPS loop visi (default 30)")
    p.add_argument("--stat", type=float, default=10.0, help="Cetak FPS & latensi tiap N detik (0 = mati)")
    p.add_argument("--mirror", action="store_true", help="Balik frame horizontal (tes webcam laptop)")
    p.add_argument("--enhance", action="store_true", help="Aktifkan perbaikan kontras CLAHE untuk webcam gelap/buram")
    p.add_argument("--river-only", action="store_true", help="Selesai otomatis setelah 3 gerbang river")
    p.add_argument("--start", type=float, default=cfg.video_start_sec, help="Detik awal bila memakai video")
    p.add_argument("--speed", type=float, default=cfg.video_speed, help="Kecepatan video (1.0=real-time, 0=tanpa skip)")
    p.add_argument("--show", action="store_true", help="Tampilkan preview minimal (kotak deteksi + FPS)")
    p.add_argument("--dry-run", action="store_true", help="Hubungkan MAVLink tanpa arm/gerak")
    p.add_argument("--no-mavlink", action="store_true", help="Jalankan tanpa koneksi MAVLink/SITL")
    p.add_argument("--no-confirm", action="store_true", help="Lewati konfirmasi YA untuk serial Pixhawk")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    cfg = Config(
        model_path=Path(args.model),
        alamat=args.alamat,
        baud=args.baud,
        kamera=int(args.camera) if str(args.camera).isdigit() else args.camera,
        mirror=args.mirror,
        enhance_webcam=args.enhance,
        video_start_sec=args.start,
        video_speed=args.speed,
        device=args.device,
        min_conf=args.conf,
        loop_hz=args.loop_hz,
        river_only=args.river_only,
    )
    runner = AutonomousBoatRunner(
        cfg=cfg,
        show=args.show,
        dry_run=args.dry_run,
        no_mavlink=args.no_mavlink,
        no_confirm=args.no_confirm,
        interval_stat=args.stat,
    )
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
