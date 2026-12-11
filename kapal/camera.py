"""Kamera threaded zero-lag untuk webcam live + sinkronisasi real-time untuk file video.

Optimasi utama:
  - Memakai `threading.Condition` (bukan polling sleep) agar frame baru langsung
    diteruskan ke detektor dengan jitter ~0 ms dan CPU idle ~0%.
  - Meminta format MJPG + resolusi + target FPS ke driver webcam secara eksplisit.
  - Mode file video mendukung `video_speed` untuk auto-skip agar cocok dengan waktu nyata.
"""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np


def _normalisasi_source(source: int | str | Path | None) -> int | str:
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
    """Deteksi daftar index webcam yang dapat dibuka dan berhasil membaca frame."""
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
        """Terapkan CLAHE ringan pada kanal luminance (LAB) tanpa alokasi split/merge."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR, dst=lab)


class ThreadedCamera:
    """Pembaca kamera/video OOP dengan latensi rendah untuk Intel NUC."""

    def __init__(
        self,
        source: int | str | Path | None = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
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

        if not self.is_live:
            s = str(normalized)
            if not s.startswith(("http://", "https://", "rtsp://")):
                path = Path(s)
                if not path.exists():
                    raise FileNotFoundError(f"Sumber video tidak ditemukan: {path}")
            self.cap = cv2.VideoCapture(s)
        else:
            self.cap = _buka_capture_live(normalized)
            if not self.cap.isOpened() and isinstance(normalized, int):
                for alt_idx in cari_webcam():
                    if alt_idx == normalized:
                        continue
                    cap_alt = _buka_capture_live(alt_idx)
                    if cap_alt.isOpened():
                        self.cap = cap_alt
                        self.source = alt_idx
                        break
                    cap_alt.release()

        if not self.cap.isOpened():
            raise RuntimeError(f"Tidak bisa membuka sumber kamera/video: {self.source}")

        if self.is_live:
            # Urutan setting V4L2 penting: FOURCC -> WIDTH -> HEIGHT -> FPS -> BUFFERSIZE
            if fourcc:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            if width > 0:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height > 0:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps > 0:
                self.cap.set(cv2.CAP_PROP_FPS, float(fps))
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif start_time_sec > 0:
            target_ms = float(start_time_sec) * 1000.0
            self.cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
            if self.cap.get(cv2.CAP_PROP_POS_MSEC) < target_ms * 0.5:
                fps_vid = self.cap.get(cv2.CAP_PROP_FPS)
                if fps_vid > 0:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_time_sec * fps_vid))

        self._video_frame_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0) if not self.is_live else 0
        self._clock_t0: float | None = None
        self._clock_frame0 = self._video_frame_pos

        # Sinkronisasi thread kamera live memakai Condition (tanpa polling sleep)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_ok = False
        self._latest_frame: Any = None
        self._latest_t = 0.0
        self._latest_seq = 0
        self._last_read_seq = 0

        if self.is_live:
            self._mulai_thread_live()

    def _mulai_thread_live(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._grab_loop, name="CameraGrabber", daemon=True)
        self._thread.start()

    def _grab_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self.cap.read()
            now = time.monotonic()
            if not ok or frame is None:
                with self._cond:
                    self._latest_ok = False
                    self._cond.notify_all()
                time.sleep(0.01)
                continue
            # Jalankan mirror/CLAHE di thread kamera agar paralel dengan inferensi OpenVINO
            frame = self._post_frame(frame)
            with self._cond:
                self._latest_ok = True
                self._latest_frame = frame
                self._latest_t = now
                self._latest_seq += 1
                self._cond.notify_all()

    @property
    def fps(self) -> float:
        val = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return val if val > 0 else 30.0

    def reset_clock(self) -> None:
        """Setel ulang jam real-time untuk file video tepat sebelum loop misi dimulai."""
        if not self.is_live:
            self._clock_t0 = time.monotonic()
            self._clock_frame0 = self._video_frame_pos

    def _post_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.mirror:
            frame = cv2.flip(frame, 1)
        if self._enhancer is not None:
            frame = self._enhancer.proses(frame)
        return frame

    def read(self, wait_timeout: float = 0.5) -> tuple[bool, np.ndarray | None, float]:
        """Kembalikan `(ok, frame, timestamp_monotonic)` paling terbaru."""
        if self.is_live:
            batas = time.monotonic() + wait_timeout
            frame: Any = None
            ts = 0.0
            with self._cond:
                while not self._stop_event.is_set():
                    if (
                        self._latest_seq != self._last_read_seq
                        and self._latest_ok
                        and self._latest_frame is not None
                    ):
                        self._last_read_seq = self._latest_seq
                        frame = self._latest_frame
                        ts = self._latest_t
                        break
                    sisa = batas - time.monotonic()
                    if sisa <= 0:
                        if self._latest_ok and self._latest_frame is not None:
                            frame = self._latest_frame
                            ts = self._latest_t
                        break
                    self._cond.wait(timeout=sisa)

            if frame is None:
                return False, None, time.monotonic()
            return True, frame, ts

        # Mode file video: lompati frame tertinggal bila video_speed > 0.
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
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()

    def __enter__(self) -> ThreadedCamera:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
