"""Detektor YOLO teroptimasi (Direct OpenVINO tanpa PyTorch + fallback Ultralytics)
serta tampilan preview minimal (hanya kotak deteksi dan FPS).

Optimasi untuk Intel NUC i3 Gen 10:
  - Tanpa import PyTorch/Ultralytics bila memakai model OpenVINO IR (.xml/.bin).
  - Pre-alokasi buffer letterbox & tulis langsung ke input tensor OpenVINO (zero-copy).
  - Aktifkan `CACHE_DIR` OpenVINO agar startup Intel UHD GPU berikutnya < 1 detik.
  - Filter confidence lebih dulu sebelum argmax sehingga NMS jauh lebih ringan.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np

from .config import Config
from .models import Detection

_WARNA_KELAS: dict[str, tuple[int, int, int]] = {
    "hijau": (0, 210, 0),
    "merah": (0, 0, 240),
    "hitam": (50, 50, 50),
    "kuning": (0, 220, 255),
    "biru": (255, 140, 0),
    "biru_box": (255, 80, 0),
}


def buat_deteksi(
    kelas: str,
    conf: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    lebar: int,
    tinggi: int,
) -> Detection:
    """Bangun `Detection` dengan fitur posisi dan ukuran yang dinormalisasi terhadap frame."""
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_w = 0.5 * lebar
    error_x = (cx - half_w) / half_w
    w_box = max(0.0, x2 - x1)
    h_box = max(0.0, y2 - y1)
    area_ratio = (w_box * h_box) / float(lebar * tinggi)
    y2_ratio = y2 / float(tinggi)
    return Detection(
        kelas=kelas,
        conf=float(conf),
        x1=float(x1),
        y1=float(y1),
        x2=float(x2),
        y2=float(y2),
        cx=float(cx),
        cy=float(cy),
        error_x=float(error_x),
        area_ratio=float(area_ratio),
        y2_ratio=float(y2_ratio),
    )


def _baca_names_yaml(metadata_path: Path) -> dict[int, str]:
    """Parser ringan `names:` dari metadata.yaml OpenVINO tanpa butuh PyYAML."""
    if not metadata_path.exists():
        return {}
    names: dict[int, str] = {}
    dalam_names = False
    for line in metadata_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line.startswith(" "):
            dalam_names = stripped == "names:"
            continue
        if dalam_names and ":" in stripped:
            k_str, v_str = stripped.split(":", 1)
            k_str = k_str.strip()
            v_str = v_str.strip().strip("'\"")
            if k_str.isdigit():
                names[int(k_str)] = v_str
    return names


class _DirectOpenVINOEngine:
    """Mesin inferensi OpenVINO murni (hemat RAM, cepat, dan siap iGPU/CPU Intel NUC)."""

    def __init__(
        self,
        model_path: Path,
        device: str,
        conf: float,
        iou: float,
    ) -> None:
        import openvino as ov

        if model_path.is_file():
            xml_path = model_path
        else:
            xml_path = next(model_path.glob("*.xml"), None)
            if xml_path is None:
                raise FileNotFoundError(f"File .xml OpenVINO tidak ditemukan di: {model_path}")
        bin_path = xml_path.with_suffix(".bin")
        if not bin_path.exists():
            raise FileNotFoundError(f"File bobot .bin tidak ditemukan: {bin_path}")

        self.names = _baca_names_yaml(xml_path.parent / "metadata.yaml")

        core = ov.Core()
        # Cache kompilasi kernel GPU agar run ke-2 dan seterusnya di Intel NUC start < 1 detik
        cache_dir = xml_path.parent / ".ov_cache"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(cache_dir)})
        except Exception:
            pass

        ov_model = core.read_model(model=str(xml_path), weights=str(bin_path))

        # Baca dimensi input statis langsung dari graf model ([1, 3, H, W])
        in_shape = ov_model.input(0).shape
        self.in_h = int(in_shape[2])
        self.in_w = int(in_shape[3])

        # Pemetaan nama device: xpu/gpu -> Intel UHD GPU (fallback otomatis ke CPU/AUTO)
        req = device.strip().upper()
        if req in ("XPU", "GPU", "INTEL:GPU"):
            target = "GPU"
        elif req in ("CPU", "INTEL:CPU"):
            target = "CPU"
        elif req == "NPU":
            target = "NPU"
        else:
            target = "AUTO"

        avail = list(core.available_devices)
        if target != "AUTO" and not any(d == target or d.startswith(f"{target}.") for d in avail):
            target = "CPU" if avail == ["CPU"] else "AUTO"

        ov_cfg: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if target == "CPU":
            ov_cfg["NUM_STREAMS"] = "1"

        self.compiled = core.compile_model(ov_model, target, ov_cfg)
        self.request = self.compiled.create_infer_request()
        self.conf = float(conf)
        self.iou = float(iou)

        # Laporkan hardware eksekusi yang sebenarnya (bukan sekadar 'AUTO')
        try:
            exec_devs = self.compiled.get_property("EXECUTION_DEVICES")
            self.device_aktif = ",".join(exec_devs) if isinstance(exec_devs, (list, tuple)) else str(exec_devs)
        except Exception:
            self.device_aktif = target

        # Pre-alokasi seluruh buffer agar tidak ada alokasi array berulang tiap frame
        self._letterbox_buf = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        self._rgb_buf = np.empty((self.in_h, self.in_w, 3), dtype=np.uint8)
        self._last_hw: tuple[int, int] | None = None

        in_tensor_data = self.request.get_input_tensor(0).data
        self._direct_tensor = bool(
            in_tensor_data.shape == (1, 3, self.in_h, self.in_w)
            and in_tensor_data.dtype == np.float32
            and in_tensor_data.flags.writeable
        )
        self._input_buf = (
            in_tensor_data
            if self._direct_tensor
            else np.empty((1, 3, self.in_h, self.in_w), dtype=np.float32)
        )
        self._scale_f32 = np.float32(1.0 / 255.0)

    def _preprocess(self, frame: np.ndarray) -> tuple[float, float, float]:
        """Letterbox zero-allocation -> NCHW RGB float32 [0..1] langsung ke buffer input."""
        h, w = frame.shape[:2]
        if self._last_hw != (h, w):
            self._letterbox_buf.fill(114)
            self._last_hw = (h, w)

        scale = min(self.in_w / w, self.in_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        top = int(round((self.in_h - new_h) * 0.5 - 0.1))
        left = int(round((self.in_w - new_w) * 0.5 - 0.1))

        # Resize langsung ke area tengah kanvas letterbox (tanpa copyMakeBorder tambahan)
        roi = self._letterbox_buf[top : top + new_h, left : left + new_w]
        cv2.resize(frame, (new_w, new_h), dst=roi, interpolation=cv2.INTER_LINEAR)

        # BGR -> RGB -> CHW float32 [0..1] langsung ke tensor input OpenVINO
        cv2.cvtColor(self._letterbox_buf, cv2.COLOR_BGR2RGB, dst=self._rgb_buf)
        np.multiply(self._rgb_buf.transpose(2, 0, 1), self._scale_f32, out=self._input_buf[0], casting="unsafe")
        return scale, float(left), float(top)

    def predict_raw(self, frame: np.ndarray) -> list[tuple[int, float, float, float, float, float]]:
        """Jalankan inferensi dan kembalikan `(cls_id, conf, x1, y1, x2, y2)` dalam piksel frame."""
        h, w = frame.shape[:2]
        scale, pad_x, pad_y = self._preprocess(frame)

        if self._direct_tensor:
            self.request.infer()
            raw = self.request.get_output_tensor(0).data
        else:
            out = self.request.infer({0: self._input_buf})
            raw = next(iter(out.values()))

        # Format 1: output end2end [1, N, 6] -> (x1, y1, x2, y2, conf, cls_id)
        if raw.ndim == 3 and raw.shape[2] == 6:
            preds = raw[0]
            preds = preds[preds[:, 4] >= self.conf]
            hasil: list[tuple[int, float, float, float, float, float]] = []
            for row in preds:
                x1 = float(np.clip((row[0] - pad_x) / scale, 0.0, w))
                y1 = float(np.clip((row[1] - pad_y) / scale, 0.0, h))
                x2 = float(np.clip((row[2] - pad_x) / scale, 0.0, w))
                y2 = float(np.clip((row[3] - pad_y) / scale, 0.0, h))
                hasil.append((int(row[5]), float(row[4]), x1, y1, x2, y2))
            return hasil

        # Format 2: output standar YOLO [1, 4 + nc, N] -> transpose ke [N, 4 + nc]
        preds = raw[0]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        scores = preds[:, 4:]
        # Filter confidence dulu agar argmax hanya dijalankan pada baris yang lolos
        confs = scores.max(axis=1)
        keep = confs >= self.conf
        if not np.any(keep):
            return []

        boxes_xywh = preds[keep, :4]
        confs_f = confs[keep]
        cls_f = np.argmax(scores[keep], axis=1)

        inv_scale = 1.0 / scale
        bx1 = (boxes_xywh[:, 0] - 0.5 * boxes_xywh[:, 2] - pad_x) * inv_scale
        by1 = (boxes_xywh[:, 1] - 0.5 * boxes_xywh[:, 3] - pad_y) * inv_scale
        bw = boxes_xywh[:, 2] * inv_scale
        bh = boxes_xywh[:, 3] * inv_scale

        # Offset per kelas agar NMS tidak menghapus dua objek berbeda warna yang bertumpuk
        max_dim = float(max(w, h))
        offsets = cls_f.astype(np.float32) * max_dim
        nms_boxes = np.column_stack((bx1 + offsets, by1 + offsets, bw, bh)).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs_f.tolist(), self.conf, self.iou)
        if len(indices) == 0:
            return []

        hasil = []
        for idx in np.asarray(indices).reshape(-1):
            x1 = float(np.clip(bx1[idx], 0.0, w))
            y1 = float(np.clip(by1[idx], 0.0, h))
            x2 = float(np.clip(bx1[idx] + bw[idx], 0.0, w))
            y2 = float(np.clip(by1[idx] + bh[idx], 0.0, h))
            hasil.append((int(cls_f[idx]), float(confs_f[idx]), x1, y1, x2, y2))
        return hasil


class _UltralyticsEngine:
    """Fallback backend Ultralytics untuk model `.pt`, `.onnx`, `.engine`, `.torchscript`."""

    def __init__(self, model_path: Path, device: str, imgsz: int, conf: float) -> None:
        import torch
        from ultralytics import YOLO

        resolved_device = device
        if str(device).lower().startswith("xpu"):
            resolved_device = "0" if torch.cuda.is_available() else "cpu"

        self.model = YOLO(str(model_path), task="detect")
        self.device = resolved_device
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.device_aktif = resolved_device
        self.names: dict[int, str] = getattr(self.model, "names", {}) or {}

    def predict_raw(self, frame: np.ndarray) -> list[tuple[int, float, float, float, float, float]]:
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []
        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        if not self.names:
            self.names = getattr(res, "names", {}) or {}

        hasil: list[tuple[int, float, float, float, float, float]] = []
        for xyxy, c_val, cls_id in zip(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
        ):
            hasil.append((int(cls_id), float(c_val), xyxy[0], xyxy[1], xyxy[2], xyxy[3]))
        return hasil


class FastDetector:
    """Detektor objek OOP: otomatis memakai Direct OpenVINO jika modelnya OpenVINO IR."""

    def __init__(self, cfg: Config, warmup_frames: int = 2) -> None:
        self.cfg = cfg
        model_path = Path(cfg.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

        is_openvino = (
            (model_path.is_dir() and any(model_path.glob("*.xml")))
            or model_path.suffix.lower() == ".xml"
        )
        if is_openvino:
            self._engine: Any = _DirectOpenVINOEngine(
                model_path=model_path,
                device=cfg.device,
                conf=cfg.min_conf,
                iou=cfg.iou_nms,
            )
            self.backend_name = f"OpenVINO-Direct({self._engine.device_aktif})"
        else:
            self._engine = _UltralyticsEngine(
                model_path=model_path,
                device=cfg.device,
                imgsz=cfg.imgsz,
                conf=cfg.min_conf,
            )
            self.backend_name = f"Ultralytics({self._engine.device_aktif})"

        self.last_latency_ms = 0.0
        self._warmup(warmup_frames)

    def _warmup(self, frames: int) -> None:
        if frames <= 0:
            return
        dummy = np.zeros((self.cfg.tinggi, self.cfg.lebar, 3), dtype=np.uint8)
        for _ in range(frames):
            self._engine.predict_raw(dummy)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Jalankan inferensi dan kembalikan daftar `Detection` yang lolos filter luas & kelas."""
        tinggi, lebar = frame.shape[:2]
        t0 = time.perf_counter()
        raw_boxes = self._engine.predict_raw(frame)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        kelas_map = self.cfg.kelas_map
        min_area = self.cfg.min_area
        names = self._engine.names

        detections: list[Detection] = []
        for cls_id, conf_val, x1, y1, x2, y2 in raw_boxes:
            raw_name = names.get(cls_id, str(cls_id))
            kelas = kelas_map.get(raw_name)
            if kelas is None:
                continue
            det = buat_deteksi(kelas, conf_val, x1, y1, x2, y2, lebar, tinggi)
            if det.area_ratio < min_area:
                continue
            detections.append(det)
        return detections


def gambar_deteksi_minimal(
    frame: np.ndarray,
    detections: Sequence[Detection],
    fps: float,
    latency_ms: float | None = None,
) -> np.ndarray:
    """Tampilan super ringan: HANYA bounding box hasil deteksi dan FPS (+ ms inferensi).

    Tanpa garis tengah, tanpa garis batas Y, dan tanpa panel teks status di kiri.
    """
    canvas = frame.copy()
    for det in detections:
        warna = _WARNA_KELAS.get(det.kelas, (255, 255, 255))
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(canvas, p1, p2, warna, 2)

        id_tag = f"#{det.track_id}" if det.track_id is not None else ""
        label = f"{det.kelas}{id_tag} {det.conf:.2f}"
        cv2.putText(
            canvas,
            label,
            (p1[0], max(16, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            warna,
            2,
        )

    teks_fps = f"FPS: {fps:.1f}" if latency_ms is None else f"FPS: {fps:.1f} | {latency_ms:.0f}ms"
    cv2.putText(
        canvas,
        teks_fps,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
    )
    return canvas
