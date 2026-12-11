"""Pengendali komunikasi MAVLink non-blocking (reader thread, sender `mavlink_hz`, deadman 0,5 s).

Tanggung jawab modul ini:
  1. Membaca telemetri ArduPilot (heartbeat, posisi, heading, GPS, EKF) di thread terpisah.
  2. Mengirim heartbeat GCS (1 Hz) dan perintah kecepatan + yaw_rate di thread terpisah
     pada laju tetap `cfg.mavlink_hz` (tidak ikut naik saat FPS kamera/YOLO dinaikkan).
  3. Menghentikan kapal otomatis jika perintah baru terlambat > `deadman_timeout`
     atau jika operator mengambil alih lewat RC (mode keluar dari GUIDED / disarm).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable

from pymavlink import mavutil

from .config import Config
from .models import Command, VehicleState

mavlink = mavutil.mavlink
# Bitmask MAVLink: hanya aktifkan vx (maju) dan yaw_rate (kecepatan belok) pada BODY_NED.
MASK_KECEPATAN_DAN_YAW_RATE = 1511


class VehicleError(Exception):
    """Error komunikasi MAVLink atau pelanggaran keselamatan kapal."""


class VehicleController:
    """Antarmuka OOP aman antara loop misi dan ArduPilot Rover (SITL / Pixhawk)."""

    def __init__(self, cfg: Config, mav: Any = None) -> None:
        self.cfg = cfg
        self._external_mav = mav
        self.mav: Any = None
        self.sysid = 1
        self.compid = 1

        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._ack_cond = threading.Condition(self._lock)
        self._acks: dict[int, tuple[int, float]] = {}

        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._sender_thread: threading.Thread | None = None

        self._started = False
        self._terputus = False
        self._alasan_putus = ""
        self._armed_oleh_program = False
        self._kendali_aktif = False
        self._operator_ambil_alih = False

        now = time.monotonic()
        self._mode = "UNKNOWN"
        self._armed = False
        self._lat = 0.0
        self._lon = 0.0
        self._heading = 0.0
        self._ada_attitude = False
        self._groundspeed = 0.0
        self._yaw_rate = 0.0
        self._gps_fix = 0
        self._ekf_ok = False
        self._heartbeat_terakhir = now
        self._gcs_hb_terakhir = 0.0

        self._last_cmd: Command | None = None
        self._last_cmd_rx_t = 0.0

    @property
    def operator_ambil_alih(self) -> bool:
        with self._lock:
            return self._operator_ambil_alih

    @property
    def terputus(self) -> bool:
        with self._lock:
            return self._terputus

    @property
    def alasan_putus(self) -> str:
        with self._lock:
            return self._alasan_putus

    # -------------------------------------------------------------- Siklus Hidup

    def start(self, timeout: float = 15.0) -> None:
        """Buka koneksi MAVLink, tunggu heartbeat ArduPilot, lalu jalankan thread I/O."""
        if self._started:
            return

        if self._external_mav is not None:
            self.mav = self._external_mav
        else:
            try:
                self.mav = mavutil.mavlink_connection(
                    self.cfg.alamat,
                    baud=self.cfg.baud,
                    source_system=self.cfg.id_program,
                )
            except Exception as exc:
                raise VehicleError(f"Tidak bisa membuka {self.cfg.alamat}: {exc}") from exc

        self.mav.handle_eof = self._tandai_terputus
        self.mav.handle_disconnect = self._tandai_terputus

        self._tunggu_heartbeat(timeout)
        self._stop_event.clear()
        self._started = True

        self._reader_thread = threading.Thread(target=self._reader_loop, name="MavReader", daemon=True)
        self._sender_thread = threading.Thread(target=self._sender_loop, name="MavSender", daemon=True)
        self._reader_thread.start()
        self._sender_thread.start()

        self._minta_telemetri(self.cfg.telemetri_hz)

    def stop(self) -> None:
        """Hentikan thread I/O dan tutup koneksi MAVLink dengan rapi."""
        self._stop_event.set()
        if self._sender_thread and self._sender_thread.is_alive():
            self._sender_thread.join(timeout=1.5)
        if self._reader_thread and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.5)
        self._started = False
        if self.mav is not None:
            try:
                self.mav.close()
            except Exception:
                pass

    def _tandai_terputus(self, *_: Any) -> None:
        with self._lock:
            self._terputus = True
            if not self._alasan_putus:
                self._alasan_putus = "Koneksi MAVLink terputus."
            self._ack_cond.notify_all()

    def _tunggu_heartbeat(self, timeout: float) -> None:
        batas = time.monotonic() + timeout
        while time.monotonic() < batas:
            msg = self.mav.recv_match(type="HEARTBEAT", blocking=True, timeout=0.5)
            if msg and getattr(msg, "autopilot", None) == mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA:
                self.sysid = msg.get_srcSystem()
                self.compid = msg.get_srcComponent()
                self.mav.target_system = self.sysid
                self.mav.target_component = self.compid
                if msg.type not in (mavlink.MAV_TYPE_SURFACE_BOAT, mavlink.MAV_TYPE_GROUND_ROVER):
                    raise VehicleError(f"Kendaraan bertipe {msg.type}, bukan Rover/Boat.")
                with self._lock:
                    self._catat_heartbeat(msg)
                return
        raise VehicleError("Tidak ada heartbeat dari ArduPilot. Cek alamat/port.")

    # --------------------------------------------------------- Thread MAVLink

    def _catat_heartbeat(self, msg: Any) -> None:
        mode = mavutil.mode_string_v10(msg)
        armed = bool(msg.base_mode & mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        self._mode = mode
        self._armed = armed
        self._heartbeat_terakhir = time.monotonic()
        if self._kendali_aktif and (mode != "GUIDED" or not armed):
            self._operator_ambil_alih = True
            self._kendali_aktif = False

    def _proses_pesan(self, msg: Any) -> None:
        if msg is None or msg.get_srcSystem() != self.sysid:
            return
        nama = msg.get_type()
        with self._lock:
            if nama == "HEARTBEAT" and msg.get_srcComponent() == self.compid:
                self._catat_heartbeat(msg)
            elif nama == "ATTITUDE":
                # Prioritaskan heading halus (float) dari ATTITUDE
                self._heading = math.degrees(float(msg.yaw)) % 360.0
                self._yaw_rate = math.degrees(float(msg.yawspeed))
                self._ada_attitude = True
            elif nama == "GLOBAL_POSITION_INT":
                self._lat = msg.lat / 1e7
                self._lon = msg.lon / 1e7
                if not self._ada_attitude and hasattr(msg, "hdg") and msg.hdg != 65535:
                    self._heading = (msg.hdg / 100.0) % 360.0
            elif nama == "VFR_HUD":
                self._groundspeed = float(msg.groundspeed)
                if not self._ada_attitude:
                    self._heading = float(msg.heading) % 360.0
            elif nama == "GPS_RAW_INT":
                self._gps_fix = int(msg.fix_type)
            elif nama == "EKF_STATUS_REPORT":
                self._ekf_ok = bool(int(msg.flags) & 0x01)
            elif nama == "COMMAND_ACK":
                self._acks[int(msg.command)] = (int(msg.result), time.monotonic())
                self._ack_cond.notify_all()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                msg = self.mav.recv_match(blocking=True, timeout=0.1)
            except Exception as exc:
                with self._lock:
                    self._terputus = True
                    self._alasan_putus = f"Error baca MAVLink: {exc}"
                    self._ack_cond.notify_all()
                break
            if msg is not None:
                self._proses_pesan(msg)
            with self._lock:
                if (time.monotonic() - self._heartbeat_terakhir) > self.cfg.batas_heartbeat:
                    self._terputus = True
                    self._alasan_putus = "Heartbeat autopilot berhenti."
                    self._ack_cond.notify_all()

    def _kirim_gcs_heartbeat(self) -> None:
        with self._send_lock:
            self.mav.mav.heartbeat_send(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)

    def _kirim_kecepatan(self, maju: float, belok: float) -> None:
        m = max(-self.cfg.batas_kecepatan, min(self.cfg.batas_kecepatan, float(maju)))
        b = max(-self.cfg.batas_belok, min(self.cfg.batas_belok, float(belok)))
        with self._send_lock:
            self.mav.mav.set_position_target_local_ned_send(
                0,
                self.sysid,
                self.compid,
                mavlink.MAV_FRAME_BODY_NED,
                MASK_KECEPATAN_DAN_YAW_RATE,
                0, 0, 0,
                m, 0.0, 0.0,
                0, 0, 0,
                0.0,
                math.radians(b),
            )

    def _sender_loop(self) -> None:
        """Kirim heartbeat GCS (1 Hz) & setpoint kecepatan pada laju tetap `mavlink_hz`."""
        periode = 1.0 / max(self.cfg.mavlink_hz, 1.0)
        while not self._stop_event.is_set():
            now = time.monotonic()
            with self._lock:
                if self._terputus:
                    break
                if self._kendali_aktif and (self._mode != "GUIDED" or not self._armed):
                    self._operator_ambil_alih = True
                    self._kendali_aktif = False

                kirim_hb = (now - self._gcs_hb_terakhir) >= 1.0
                if kirim_hb:
                    self._gcs_hb_terakhir = now

                boleh_gerak = self._kendali_aktif and not self._operator_ambil_alih
                cmd = self._last_cmd
                umur = now - self._last_cmd_rx_t if cmd is not None else math.inf

            if kirim_hb:
                try:
                    self._kirim_gcs_heartbeat()
                except Exception:
                    self._tandai_terputus()
                    break

            if boleh_gerak:
                try:
                    if cmd is not None and umur <= self.cfg.deadman_timeout:
                        self._kirim_kecepatan(cmd.maju, cmd.belok)
                    else:
                        # Deadman switch: perintah basi atau belum ada -> kirim 0 agar kapal berhenti
                        self._kirim_kecepatan(0.0, 0.0)
                except Exception:
                    self._tandai_terputus()
                    break

            sisa = max(0.002, periode - (time.monotonic() - now))
            self._stop_event.wait(sisa)

    # ------------------------------------------------------------ API Publik

    def get_state(self) -> VehicleState:
        """Ambil snapshot telemetri terbaru secara instan (non-blocking)."""
        now = time.monotonic()
        with self._lock:
            return VehicleState(
                t=now,
                mode=self._mode,
                armed=self._armed,
                lat=self._lat,
                lon=self._lon,
                heading=self._heading,
                groundspeed=self._groundspeed,
                yaw_rate=self._yaw_rate,
                gps_fix=self._gps_fix,
                ekf_ok=self._ekf_ok,
                umur_heartbeat=max(0.0, now - self._heartbeat_terakhir),
            )

    def set_cmd(self, cmd: Command) -> None:
        """Perbarui perintah gerak terbaru; divalidasi dari NaN/Inf."""
        if not math.isfinite(cmd.maju) or not math.isfinite(cmd.belok):
            raise VehicleError(f"Command tidak valid: {cmd}")
        with self._lock:
            self._last_cmd = cmd
            self._last_cmd_rx_t = time.monotonic()

    def _perintah(self, perintah: int, *param: float, percobaan: int = 5) -> None:
        params = [float(p) for p in param] + [0.0] * (7 - len(param))
        for ke in range(percobaan):
            t_kirim = time.monotonic()
            with self._send_lock:
                self.mav.mav.command_long_send(self.sysid, self.compid, perintah, ke, *params)
            batas = t_kirim + 1.0
            with self._lock:
                while True:
                    if self._terputus:
                        raise VehicleError(self._alasan_putus or "Koneksi putus saat menunggu ACK.")
                    ack = self._acks.get(perintah)
                    if ack is not None and ack[1] >= t_kirim:
                        if ack[0] != mavlink.MAV_RESULT_ACCEPTED:
                            raise VehicleError(f"Perintah {perintah} ditolak (kode={ack[0]}).")
                        return
                    sisa = batas - time.monotonic()
                    if sisa <= 0:
                        break
                    self._ack_cond.wait(timeout=sisa)
        raise VehicleError(f"Perintah {perintah} tidak dijawab.")

    def _minta_telemetri(self, hz: float) -> None:
        interval_us = 1e6 / max(hz, 1.0)
        for msg_id in (
            mavlink.MAVLINK_MSG_ID_ATTITUDE,
            mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
            mavlink.MAVLINK_MSG_ID_VFR_HUD,
            mavlink.MAVLINK_MSG_ID_GPS_RAW_INT,
            mavlink.MAVLINK_MSG_ID_EKF_STATUS_REPORT,
        ):
            try:
                self._perintah(mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, interval_us, percobaan=2)
            except VehicleError:
                continue

    def _tunggu(self, syarat: Callable[[], bool], timeout: float, pesan: str) -> None:
        batas = time.monotonic() + timeout
        while time.monotonic() < batas:
            with self._lock:
                if syarat():
                    return
                if self._terputus:
                    raise VehicleError(self._alasan_putus or "Koneksi putus.")
            time.sleep(0.05)
        raise VehicleError(pesan)

    def set_mode(self, nama: str, timeout: float = 5.0) -> None:
        """Ubah mode ArduPilot (misalnya 'GUIDED' atau 'HOLD') dan tunggu konfirmasi."""
        mapping = self.mav.mode_mapping() or {}
        nomor = mapping.get(nama)
        if nomor is None:
            raise VehicleError(f"Mode {nama} tidak dikenal.")
        self._perintah(mavlink.MAV_CMD_DO_SET_MODE, mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, nomor)
        self._tunggu(lambda: self._mode == nama, timeout, f"Gagal pindah mode {nama}.")

    def pastikan_armed(self, timeout: float = 60.0) -> None:
        """Arm kapal dan aktifkan pengiriman setpoint bila sedang di mode GUIDED."""
        if self.get_state().armed:
            with self._lock:
                self._armed_oleh_program = True
                self._kendali_aktif = (self._mode == "GUIDED")
                self._operator_ambil_alih = False
            return

        batas = time.monotonic() + timeout
        while True:
            if self.terputus:
                raise VehicleError(self.alasan_putus or "Koneksi putus saat arming.")
            try:
                self._perintah(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
                break
            except VehicleError:
                if time.monotonic() > batas:
                    raise VehicleError("Gagal arm sebelum timeout.") from None
                time.sleep(1.0)
        self._tunggu(lambda: self._armed, 5.0, "Status ARMED tidak terkonfirmasi.")
        with self._lock:
            self._armed_oleh_program = True
            self._kendali_aktif = (self._mode == "GUIDED")
            self._operator_ambil_alih = False

    def amankan(self) -> None:
        """Hentikan kapal (kecepatan 0 -> HOLD -> disarm) bila program masih memegang kendali."""
        with self._lock:
            berhenti = (
                self._terputus
                or self._operator_ambil_alih
                or not self._armed_oleh_program
                or not self._armed
            )
            mode_skrg = self._mode
            self._kendali_aktif = False

        if berhenti or mode_skrg != "GUIDED":
            return
        try:
            self._kirim_kecepatan(0.0, 0.0)
        except Exception:
            pass
        try:
            self.set_mode("HOLD", timeout=3.0)
        except VehicleError:
            pass
        try:
            self._perintah(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0)
            self._tunggu(lambda: not self._armed, 3.0, "Gagal disarm.")
        except VehicleError:
            pass
