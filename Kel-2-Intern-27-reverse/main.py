"""Entry point sistem otonom kapal Kel-2-Intern-27 (ringan, OOP, siap Intel NUC i3 Gen 10).

Alur eksekusi per iterasi:
  1. Cek keselamatan MAVLink (operator ambil alih / disarm / heartbeat putus).
  2. Baca frame terbaru dari kamera (`ThreadedCamera`).
  3. Deteksi objek dengan OpenVINO (`FastDetector`) + beri ID (`BuoyTracker`).
  4. Bentuk `Scene` gerbang & target (`GateEstimator`) -> hitung perintah (`MissionController`).
  5. Simpan foto box kuning bila diminta, kirim perintah ke `VehicleController` (laju tetap
     `mavlink_hz`), lalu tampilkan preview minimal bila `--show` aktif.

Contoh pemakaian:
    # Di NUC kapal (headless, tanpa GUI agar FPS maksimal)
    python3 main.py --camera 0 --device xpu --alamat /dev/ttyACM0

    # Benchmark FPS & latensi inferensi OpenVINO tanpa batas sleep (`--loop-hz 0`)
    python3 main.py --camera 0 --device xpu --loop-hz 0 --no-mavlink --show

    # Tes di SITL + preview minimal (hanya kotak deteksi & FPS)
    python3 main.py --camera 0 --show

    # Mode visual debugging lengkap (garis tengah 320px, garis kuning y_batas, koneksi waypoint gerbang, error_x)
    python3 main.py --camera 0 --reverse --debug
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Sequence

import cv2
import numpy as np

# Pastikan folder root repo selalu ada di sys.path saat dijalankan dari folder mana saja
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kapal.camera import ThreadedCamera  # noqa: E402
from kapal.config import Config  # noqa: E402
from kapal.detector import FastDetector, gambar_debug_overlay, gambar_deteksi_minimal  # noqa: E402
from kapal.mission import MissionController  # noqa: E402
from kapal.models import Command, Detection, MissionStatus, Scene, State, VehicleState  # noqa: E402
from kapal.tracker import BuoyTracker, GateEstimator  # noqa: E402
from kapal.vehicle import VehicleController, VehicleError  # noqa: E402


class AutonomousBoatRunner:
    """Orkestrator utama yang menghubungkan kamera, detektor, tracker, misi, dan MAVLink."""

    def __init__(
        self,
        cfg: Config,
        show: bool = False,
        debug: bool = False,
        dry_run: bool = False,
        no_mavlink: bool = False,
        no_confirm: bool = False,
    ) -> None:
        self.cfg = cfg
        self.debug = bool(debug)
        self.show = bool(show) or self.debug
        self.dry_run = bool(dry_run) or bool(no_mavlink)
        self.no_mavlink = bool(no_mavlink)
        self.no_confirm = bool(no_confirm)

        self.camera: ThreadedCamera | None = None
        self.detector: FastDetector | None = None
        self.vehicle: VehicleController | None = None
        self.tracker = BuoyTracker(cfg)
        self.estimator = GateEstimator(cfg)
        self.mission = MissionController(cfg)

        # Statistik performa loop & inferensi
        self._frame_count = 0
        self._total_infer_ms = 0.0
        self._fps_smooth = 0.0
        self._infer_ms_smooth = 0.0
        self._prev_perf = 0.0
        self._last_perf_log_t = 0.0
        self._run_t0 = 0.0
        self._prev_log_key: tuple[State, int] | None = None

    # --------------------------------------------------------- Setup & Helper

    def _konfirmasi_kapal_asli(self) -> None:
        if self.no_confirm or not self.cfg.konfirmasi_gerak or self.cfg.alamat.startswith("tcp:"):
            return
        print("PERINGATAN: thruster kapal asli bisa berputar.")
        if input("Area aman dan RC siap? Ketik YA: ").strip() != "YA":
            raise VehicleError("Dibatalkan operator sebelum arm.")

    def _simpan_foto_kuning(self, frame: np.ndarray) -> Path | None:
        self.cfg.foto_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "kuning_rev" if self.mission.state.value.startswith("REV_") else "kuning"
        path = self.cfg.foto_dir / f"{prefix}_{stamp}.jpg"
        return path if cv2.imwrite(str(path), frame) else None

    @staticmethod
    def _dummy_vehicle(t: float) -> VehicleState:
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

    def _setup(self) -> None:
        self.detector = FastDetector(self.cfg, warmup_frames=2)
        loop_info = "tanpa batas" if self.cfg.loop_hz <= 0 else f"{self.cfg.loop_hz:.0f} Hz"
        print(
            f"Detektor siap: {self.detector.backend_name} "
            f"| loop visi={loop_info} | MAVLink={self.cfg.mavlink_hz:.0f} Hz"
        )

        self.camera = ThreadedCamera(
            source=self.cfg.kamera,
            width=self.cfg.lebar,
            height=self.cfg.tinggi,
            fps=self.cfg.fps_kamera,
            fourcc=self.cfg.fourcc,
            mirror=self.cfg.mirror,
            enhance=self.cfg.enhance_webcam,
            start_time_sec=self.cfg.video_start_sec,
            video_speed=self.cfg.video_speed,
        )
        # Pastikan kamera mampu membaca frame awal sebelum arming kapal
        for _ in range(3):
            ok, frame, _ = self.camera.read(wait_timeout=1.5)
            if not ok or frame is None:
                raise RuntimeError("Kamera gagal membaca frame awal.")
        print(f"Kamera siap: source={self.camera.source}, live={self.camera.is_live}, fps={self.camera.fps:.0f}")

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

    # ------------------------------------------------------ Tahapan Per Frame

    def _cek_kendali_kapal(self, t_now: float) -> tuple[bool, VehicleState]:
        """Ambil state MAVLink & pastikan program masih boleh mengendalikan kapal."""
        if self.vehicle is None:
            return True, self._dummy_vehicle(t_now)

        veh = self.vehicle.get_state()
        if not self.dry_run and (
            self.vehicle.operator_ambil_alih or veh.mode != "GUIDED" or not veh.armed
        ):
            print(f"Operator ambil alih / disarm (mode={veh.mode}). Program berhenti.")
            return False, veh

        if self.vehicle.terputus or veh.umur_heartbeat > self.cfg.batas_heartbeat:
            raise VehicleError(self.vehicle.alasan_putus or "Heartbeat autopilot putus.")
        return True, veh

    def _proses_frame(
        self,
        frame: np.ndarray,
        t_frame: float,
        veh: VehicleState,
    ) -> tuple[list[Detection], Scene, Command, MissionStatus]:
        """Jalankan pipeline visi -> tracker -> estimator gerbang -> state machine misi."""
        assert self.detector is not None
        raw_dets = self.detector.detect(frame)
        dets = self.tracker.update(raw_dets, t_frame)
        scene = self.estimator.bangun_scene(
            dets,
            t_frame,
            kunci_pasangan=self.mission.locked_pair,
            abaikan_ids=self.mission.passed_ids,
            hijau_kiri=self.mission.hijau_kiri_aktif,
        )
        cmd, status = self.mission.step(scene, veh, t_frame)

        # Catat metrik latensi inferensi
        lat_ms = self.detector.last_latency_ms
        self._frame_count += 1
        self._total_infer_ms += lat_ms
        self._infer_ms_smooth = lat_ms if self._infer_ms_smooth == 0.0 else (0.9 * self._infer_ms_smooth + 0.1 * lat_ms)
        return dets, scene, cmd, status

    def _cetak_status_bila_berubah(self, status: MissionStatus) -> None:
        log_key = (status.state, status.gerbang_dilewati)
        if log_key != self._prev_log_key:
            print(f"[{status.state.value}] gerbang={status.gerbang_dilewati}/{self.cfg.n_gerbang} | {status.catatan}")
            self._prev_log_key = log_key

    def _tampilkan_preview(
        self,
        frame: np.ndarray,
        dets: Sequence[Detection],
        scene: Scene,
        cmd: Command,
        status: MissionStatus,
        veh: VehicleState,
    ) -> bool:
        """Tampilkan jendela minimal (`--show`) atau overlay visual lengkap (`--debug`) tanpa drop FPS."""
        now_perf = time.perf_counter()
        dt = max(now_perf - self._prev_perf, 1e-6)
        self._prev_perf = now_perf
        fps_inst = 1.0 / dt
        self._fps_smooth = fps_inst if self._fps_smooth == 0.0 else (0.9 * self._fps_smooth + 0.1 * fps_inst)

        if (now_perf - self._last_perf_log_t) >= 1.0 and self._infer_ms_smooth > 0.0:
            self._last_perf_log_t = now_perf
            maks_fps = 1000.0 / self._infer_ms_smooth
            print(
                f"[PERF] loop={self._fps_smooth:.1f} FPS | "
                f"inferensi={self._infer_ms_smooth:.1f} ms (maks ~{maks_fps:.0f} FPS)"
            )

        if self.debug:
            tampilan = gambar_debug_overlay(
                frame,
                dets,
                self._fps_smooth,
                cfg=self.cfg,
                latency_ms=self._infer_ms_smooth,
                scene=scene,
                cmd=cmd,
                status=status,
                veh=veh,
                locked_pair=self.mission.locked_pair,
                gate_armed=self.mission.gate_armed,
                reverse_leg=self.mission.reverse_leg,
                hijau_kiri_aktif=self.mission.hijau_kiri_aktif,
            )
        else:
            tampilan = gambar_deteksi_minimal(
                frame, dets, self._fps_smooth, latency_ms=self._infer_ms_smooth, cmd=cmd
            )
        cv2.imshow("Kel-2-Intern-27", tampilan)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Dihentikan lewat tombol Q.")
            return False
        return True

    def _cetak_ringkasan(self) -> None:
        if self._frame_count <= 0:
            return
        durasi = max(time.perf_counter() - self._run_t0, 1e-6)
        avg_loop_fps = self._frame_count / durasi
        avg_infer_ms = self._total_infer_ms / self._frame_count
        maks_infer_fps = 1000.0 / max(avg_infer_ms, 1e-3)
        print(
            f"Ringkasan: {self._frame_count} frame dalam {durasi:.1f} dtk | "
            f"loop={avg_loop_fps:.1f} FPS | inferensi={avg_infer_ms:.1f} ms (maks ~{maks_infer_fps:.0f} FPS)"
        )

    # ------------------------------------------------------------ Loop Utama

    def run(self) -> int:
        exit_code = 0
        try:
            self._setup()
            assert self.camera is not None and self.detector is not None

            periode = (1.0 / self.cfg.loop_hz) if self.cfg.loop_hz > 0.0 else 0.0
            self._prev_perf = time.perf_counter()
            self._last_perf_log_t = self._prev_perf
            self._run_t0 = self._prev_perf
            self.camera.reset_clock()

            while True:
                t_mulai = time.monotonic()

                lanjut, veh = self._cek_kendali_kapal(t_mulai)
                if not lanjut:
                    break

                ok, frame, t_frame = self.camera.read()
                if not ok or frame is None:
                    if self.vehicle is not None and not self.dry_run:
                        self.vehicle.set_cmd(Command(t_frame, 0.0, 0.0, "Frame kamera kosong"))
                    if not self.camera.is_live:
                        print("Video selesai.")
                        break
                    time.sleep(0.02)
                    continue

                dets, scene, cmd, status = self._proses_frame(frame, t_frame, veh)

                if cmd.ambil_foto:
                    foto_path = self._simpan_foto_kuning(frame)
                    self.mission.konfirmasi_foto(foto_path is not None)
                    if foto_path is not None:
                        print(f"Foto box kuning tersimpan: {foto_path}")

                if self.vehicle is not None and not self.dry_run:
                    self.vehicle.set_cmd(cmd)

                self._cetak_status_bila_berubah(status)

                if self.show and not self._tampilkan_preview(frame, dets, scene, cmd, status, veh):
                    break

                if status.state in (State.SELESAI, State.FAILSAFE_BERHENTI):
                    print(f"Misi berakhir: {status.state.value} ({status.catatan})")
                    break

                if periode > 0.0:
                    sisa = periode - (time.monotonic() - t_mulai)
                    if sisa > 0.0:
                        time.sleep(sisa)

        except KeyboardInterrupt:
            print("\nDihentikan dengan Ctrl+C.")
            exit_code = 130
        except (VehicleError, RuntimeError, FileNotFoundError, OSError) as exc:
            print(f"GAGAL: {exc}")
            exit_code = 1
        finally:
            self._cetak_ringkasan()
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
    p.add_argument("--loop-hz", type=float, default=cfg.loop_hz, help="Target FPS loop visi (0 = tanpa batas/sleep)")
    p.add_argument("--mavlink-hz", type=float, default=cfg.mavlink_hz, help="Frekuensi kirim perintah MAVLink (Hz)")
    p.add_argument("--conf", type=float, default=cfg.min_conf, help="Ambang confidence deteksi (default 0.45)")
    p.add_argument("--mirror", action="store_true", help="Balik frame horizontal (tes webcam laptop)")
    p.add_argument("--enhance", action="store_true", help="Aktifkan perbaikan kontras CLAHE untuk webcam gelap/buram")
    p.add_argument("--river-only", action="store_true", help="Selesai otomatis setelah 3 gerbang river")
    p.add_argument("--reverse", action="store_true", help="Setelah tabrak bola biru, mundur + putari biru + pulang lewat river 3-2-1")
    p.add_argument("--reverse-only", action="store_true", help="Langsung mulai fase pulang dari dekat bola biru menuju river 3-2-1")
    p.add_argument(
        "--rev-option",
        choices=["auto", "1", "2"],
        default=cfg.rev_opsi,
        help="Opsi reverse: auto (opsi 1+2 aktif), 1 (mundur cari biru s/d timeout), 2 (skip/hindari biru ke kuning)",
    )
    p.add_argument(
        "--rev-mundur-timeout",
        type=float,
        default=cfg.timeout_mundur_biru,
        help="Timeout mundur terus (detik) saat bola biru belum terdeteksi (default 20, rentang 15-30)",
    )
    p.add_argument(
        "--rev-river1-delay",
        type=float,
        default=cfg.durasi_selesai_river1,
        help="Waktu (detik) setelah bola River 1 hilang sebelum misi langsung SELESAI (default 1.6)",
    )
    p.add_argument("--start", type=float, default=cfg.video_start_sec, help="Detik awal bila memakai video")
    p.add_argument("--speed", type=float, default=cfg.video_speed, help="Kecepatan video (1.0=real-time, 0=tanpa skip)")
    p.add_argument("--show", action="store_true", help="Tampilkan preview minimal (kotak deteksi, FPS/ms, speed & arah gerak)")
    p.add_argument(
        "--debug",
        action="store_true",
        help="Tampilkan GUI debug lengkap (garis 320px, garis kuning y_batas, koneksi waypoint gerbang, error_x, HUD)",
    )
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
        loop_hz=max(0.0, float(args.loop_hz)),
        mavlink_hz=max(1.0, float(args.mavlink_hz)),
        kamera=int(args.camera) if str(args.camera).isdigit() else args.camera,
        mirror=args.mirror,
        enhance_webcam=args.enhance,
        video_start_sec=args.start,
        video_speed=args.speed,
        device=args.device,
        min_conf=args.conf,
        river_only=args.river_only,
        reverse_mission=args.reverse,
        reverse_only=args.reverse_only,
        rev_opsi=args.rev_option,
        timeout_mundur_biru=max(3.0, float(args.rev_mundur_timeout)),
        durasi_selesai_river1=max(0.5, float(args.rev_river1_delay)),
    )
    runner = AutonomousBoatRunner(
        cfg=cfg,
        show=args.show,
        debug=args.debug,
        dry_run=args.dry_run,
        no_mavlink=args.no_mavlink,
        no_confirm=args.no_confirm,
    )
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
