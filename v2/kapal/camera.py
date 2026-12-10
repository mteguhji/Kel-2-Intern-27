"""Kamera threaded zero-lag untuk webcam live + sinkronisasi real-time untuk file video."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

FrameHasil = tuple[bool, np.ndarray | None, float]  # (ok, frame BGR, timestamp monotonic)


def _normalisasi_source(source: int | str | Path | None) -> int | str:
    """Ubah input kamera menjadi index webcam (int) atau path/URL (str)."""
    if source is None:
        return 0
    if isinstance(source, int):
        return source
    s = str(source).strip()
    if s.lower() in ("webcam", "laptop", "default", ""):
        return 0
    if s.isdigit():
        return int(s)
    return s


def _is_live_source(source: int | str) -> bool:
    if isinstance(source, int):
        return True
    return source.startswith("/dev/video") or source.startswith("/dev/v4l/")


def _buka_capture_live(cap_source: int | str) -> cv2.VideoCapture:
    """Buka webcam dengan backend native OS (V4L2 di Linux, DirectShow di Windows) bila ada."""
    backends: list[int] = []
    if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
        backends.append(cv2.CAP_V4L2)
    elif sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
        backends.append(cv2.CAP_DSHOW)

    for backend in backends:
        cap = cv2.VideoCapture(cap_source, backend)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(cap_source)


def cari_webcam(maks_index: int = 6) -> list[int]:
    """Deteksi daftar index webcam yang dapat dibuka dan membaca frame."""
    tersedia: list[int] = []
    for idx in range(maks_index):
        if sys.platform.startswith("linux") and not Path(f"/dev/video{idx}").exists():
            continue
        cap = _buka_capture_live(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                tersedia.append(idx)
        cap.release()
    return tersedia


class FrameEnhancer:
    """Perbaikan kontras ringan opsional untuk webcam gelap/pudar/berkabut."""

    def __init__(self) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def proses(self, frame: np.ndarray) -> np.ndarray:
        """Terapkan CLAHE ringan pada luminance (LAB) agar warna bola lebih tegas."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class ThreadedCamera:
    """Pembaca kamera/video.

    - Kamera live: thread khusus terus membaca webcam dan hanya menyimpan 1 frame terbaru,
      sehingga loop utama tidak pernah memproses frame basi (latency rendah di NUC i3).
      `read()` menunggu frame *baru*, jadi FPS loop tidak bisa melebihi FPS webcam.
    - File video: `video_speed` > 0 melompati frame tertinggal agar sinkron dengan waktu nyata.
    """

    def __init__(
        self,
        source: int | str | Path | None = 0,
        width: int = 640,
        height: int = 480,
        fourcc: str = "MJPG",
        mirror: bool = False,
        enhance: bool = False,
        start_time_sec: float = 0.0,
        video_speed: float = 1.0,
    ) -> None:
        normalized = _normalisasi_source(source)
        self.source: int | str = normalized
        self.is_live = _is_live_source(normalized)
        self.mirror = bool(mirror)
        self.video_speed = max(0.0, float(video_speed))
        self._enhancer = FrameEnhancer() if enhance else None

        self.cap = self._buka_live(normalized) if self.is_live else self._buka_video(normalized)
        if not self.cap.isOpened():
            raise RuntimeError(f"Tidak bisa membuka sumber kamera/video: {self.source}")

        if self.is_live:
            self._atur_webcam(width, height, fourcc)
        elif start_time_sec > 0:
            self._lompat_ke_detik(start_time_sec)

        # Posisi & jam untuk sinkronisasi file video
        self._video_frame_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0) if not self.is_live else 0
        self._clock_t0: float | None = None
        self._clock_frame0 = self._video_frame_pos

        # State thread kamera live (selalu simpan 1 frame terbaru)
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_ok = False
        self._latest_frame: np.ndarray | None = None
        self._latest_t = 0.0
        self._latest_seq = 0
        self._last_read_seq = 0

        if self.is_live:
            self._thread = threading.Thread(target=self._grab_loop, name="CameraGrabber", daemon=True)
            self._thread.start()

    # ---------------------------------------------------------------- Pembukaan

    def _buka_live(self, source: int | str) -> cv2.VideoCapture:
        cap = _buka_capture_live(source)
        if cap.isOpened() or not isinstance(source, int):
            return cap
        # Index yang diminta gagal: coba webcam lain yang tersedia.
        for alt_idx in cari_webcam():
            if alt_idx == source:
                continue
            cap_alt = _buka_capture_live(alt_idx)
            if cap_alt.isOpened():
                self.source = alt_idx
                return cap_alt
            cap_alt.release()
        return cap

    def _buka_video(self, source: int | str) -> cv2.VideoCapture:
        s = str(source)
        if not s.startswith(("http://", "https://", "rtsp://")) and not Path(s).exists():
            raise FileNotFoundError(f"Sumber video tidak ditemukan: {s}")
        return cv2.VideoCapture(s)

    def _atur_webcam(self, width: int, height: int, fourcc: str) -> None:
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if width > 0:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _lompat_ke_detik(self, start_time_sec: float) -> None:
        target_ms = float(start_time_sec) * 1000.0
        self.cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
        if self.cap.get(cv2.CAP_PROP_POS_MSEC) < target_ms * 0.5:
            fps_vid = self.cap.get(cv2.CAP_PROP_FPS)
            if fps_vid > 0:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_time_sec * fps_vid))

    # ---------------------------------------------------------------- Thread live

    def _grab_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self.cap.read()
            now = time.monotonic()
            with self._cond:
                if not ok:
                    self._latest_ok = False
                else:
                    self._latest_ok = True
                    self._latest_frame = frame
                    self._latest_t = now
                    self._latest_seq += 1
                    self._cond.notify_all()
            if not ok:
                time.sleep(0.01)

    # ---------------------------------------------------------------- API publik

    @property
    def fps(self) -> float:
        val = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return val if val > 0 else 30.0

    def reset_clock(self) -> None:
        """Setel ulang jam real-time untuk file video tepat sebelum loop misi mulai."""
        if not self.is_live:
            self._clock_t0 = time.monotonic()
            self._clock_frame0 = self._video_frame_pos

    def _post_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.mirror:
            frame = cv2.flip(frame, 1)
        if self._enhancer is not None:
            frame = self._enhancer.proses(frame)
        return frame

    def read(self, wait_timeout: float = 0.5) -> FrameHasil:
        """Kembalikan `(ok, frame, timestamp_monotonic)` paling terbaru."""
        if self.is_live:
            return self._read_live(wait_timeout)
        return self._read_video()

    def _read_live(self, wait_timeout: float) -> FrameHasil:
        with self._cond:
            ada_baru = self._cond.wait_for(
                lambda: self._latest_seq != self._last_read_seq and self._latest_ok and self._latest_frame is not None,
                timeout=wait_timeout,
            )
            if ada_baru:
                self._last_read_seq = self._latest_seq
            # Tidak ada frame baru dalam batas waktu: pakai frame terakhir bila masih valid.
            if not (self._latest_ok and self._latest_frame is not None):
                return False, None, time.monotonic()
            frame, ts = self._latest_frame, self._latest_t
        return True, self._post_frame(frame), ts

    def _read_video(self) -> FrameHasil:
        # Lompati frame tertinggal bila video_speed > 0 agar sinkron dengan waktu nyata.
        if self.video_speed > 0.0:
            now = time.monotonic()
            if self._clock_t0 is None:
                self._clock_t0 = now
                self._clock_frame0 = self._video_frame_pos
            else:
                target_frame = self._clock_frame0 + int((now - self._clock_t0) * self.fps * self.video_speed)
                delta = target_frame - self._video_frame_pos
                if delta > 15:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    self._video_frame_pos = target_frame
                elif delta > 1:
                    for _ in range(delta - 1):
                        if not self.cap.grab():
                            break
                        self._video_frame_pos += 1
                elif delta < 0:
                    tunggu = (-delta) / max(self.fps * self.video_speed, 1.0)
                    if tunggu > 0.0:
                        time.sleep(min(tunggu, 0.1))

        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None, time.monotonic()
        self._video_frame_pos += 1
        return True, self._post_frame(frame), time.monotonic()

    def release(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()

    def __enter__(self) -> ThreadedCamera:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
