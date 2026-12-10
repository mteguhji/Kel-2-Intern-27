"""Detektor YOLO teroptimasi (Direct OpenVINO tanpa PyTorch + fallback Ultralytics)
serta tampilan visual minimal (hanya kotak deteksi dan FPS).

Alur per frame (backend OpenVINO):
    frame BGR uint8 --letterbox (OpenCV)--> kanvas uint8 NHWC
        --konversi ke RGB float32 /255 NCHW (di dalam graf OpenVINO untuk CPU)--> YOLO
        --tensor [1, 4+nc, N]--> filter conf + NMS per kelas (NumPy/OpenCV)--> daftar Detection
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np

from .config import Config
from .models import Detection

# (cls_id, conf, x1, y1, x2, y2) dalam piksel frame asli
RawBox = tuple[int, float, float, float, float, float]

_WARNA_KELAS: dict[str, tuple[int, int, int]] = {
    "hijau": (0, 210, 0),
    "merah": (0, 0, 240),
    "hitam": (50, 50, 50),
    "kuning": (0, 220, 255),
    "biru": (255, 140, 0),
    "biru_box": (255, 80, 0),
}
_WARNA_PADDING = 114  # abu-abu standar letterbox YOLO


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
    """Bangun Detection dengan fitur ternormalisasi terhadap dimensi frame."""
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
    """Parser sederhana `names:` dari metadata.yaml OpenVINO tanpa dependensi tambahan."""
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


def _pilih_device_openvino(diminta: str, tersedia: list[str]) -> str:
    """Petakan nama device CLI ke device OpenVINO. xpu/gpu -> GPU (Intel UHD), lalu fallback."""
    req = diminta.strip().upper()
    if req in ("XPU", "GPU", "INTEL:GPU"):
        target = "GPU"
    elif req in ("CPU", "INTEL:CPU"):
        target = "CPU"
    elif req == "NPU":
        target = "NPU"
    else:
        return "AUTO"
    if any(d == target or d.startswith(f"{target}.") for d in tersedia):
        return target
    return "CPU" if tersedia == ["CPU"] else "AUTO"


class _Letterbox:
    """Letterbox ke kanvas uint8 pre-alokasi (resize proporsional + padding abu-abu).

    Geometri dihitung ulang hanya bila ukuran frame berubah, sehingga per frame cukup
    satu `cv2.resize` langsung ke area tengah kanvas.
    """

    def __init__(self, in_w: int, in_h: int) -> None:
        self.in_w = in_w
        self.in_h = in_h
        self.kanvas = np.full((1, in_h, in_w, 3), _WARNA_PADDING, dtype=np.uint8)
        self._ukuran_frame: tuple[int, int] | None = None
        self.scale = 1.0
        self.pad_x = 0
        self.pad_y = 0
        self._new_w = in_w
        self._new_h = in_h

    def _hitung_geometri(self, w: int, h: int) -> None:
        self.scale = min(self.in_w / w, self.in_h / h)
        self._new_w = int(round(w * self.scale))
        self._new_h = int(round(h * self.scale))
        sisa_x = (self.in_w - self._new_w) * 0.5
        sisa_y = (self.in_h - self._new_h) * 0.5
        # Sama dengan pembulatan Ultralytics: sisa ganjil -> lebih 1 piksel di kanan/bawah.
        self.pad_x = int(round(sisa_x - 0.1))
        self.pad_y = int(round(sisa_y - 0.1))
        self.kanvas.fill(_WARNA_PADDING)
        self._ukuran_frame = (w, h)

    def proses(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if self._ukuran_frame != (w, h):
            self._hitung_geometri(w, h)
        area = self.kanvas[0, self.pad_y : self.pad_y + self._new_h, self.pad_x : self.pad_x + self._new_w]
        area[...] = cv2.resize(frame, (self._new_w, self._new_h), interpolation=cv2.INTER_LINEAR)
        return self.kanvas


class _DirectOpenVINOEngine:
    """Mesin inferensi OpenVINO murni (tanpa PyTorch/Ultralytics -> hemat RAM & CPU NUC)."""

    def __init__(self, model_path: Path, device: str, conf: float, iou: float, cache_dir: Path | None) -> None:
        import openvino as ov
        from openvino.preprocess import ColorFormat, PrePostProcessor

        xml_path = model_path if model_path.is_file() else next(model_path.glob("*.xml"))
        bin_path = xml_path.with_suffix(".bin")
        self.names = _baca_names_yaml(xml_path.parent / "metadata.yaml")

        core = ov.Core()
        if cache_dir is not None:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                core.set_property({"CACHE_DIR": str(cache_dir)})
            except OSError:
                pass  # cache hanya mempercepat start; tanpa cache tetap jalan
        model = core.read_model(model=str(xml_path), weights=str(bin_path))

        # Ukuran input statis langsung dari graf OpenVINO ([1, 3, H, W]).
        in_shape = model.input(0).shape
        self.in_h = int(in_shape[2])
        self.in_w = int(in_shape[3])

        target = _pilih_device_openvino(device, list(core.available_devices))
        ov_cfg: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if target == "CPU":
            ov_cfg["NUM_STREAMS"] = "1"

        # CPU: pra-proses dipindah ke dalam graf -> input uint8 NHWC BGR langsung dari OpenCV,
        #      OpenVINO yang mengubah ke float32, BGR->RGB, /255, NHWC->NCHW (~3 ms/frame lebih
        #      cepat, hasil identik).
        # GPU/lainnya: tetap input float32 NCHW RGB seperti semula, karena perubahan graf membuat
        #      plugin GPU (FP16) memilih kernel lain sehingga hasil deteksi bergeser sedikit.
        self._input_u8 = target == "CPU"
        if self._input_u8:
            ppp = PrePostProcessor(model)
            ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(
                ColorFormat.BGR
            )
            ppp.input().model().set_layout(ov.Layout("NCHW"))
            ppp.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
            model = ppp.build()
        else:
            self._input_f32 = np.empty((1, 3, self.in_h, self.in_w), dtype=np.float32)

        self.compiled = core.compile_model(model, target, ov_cfg)
        self.request = self.compiled.create_infer_request()
        self.device_aktif = target
        self.conf = float(conf)
        self.iou = float(iou)
        self._letterbox = _Letterbox(self.in_w, self.in_h)

    def _siapkan_input(self, frame: np.ndarray) -> np.ndarray:
        kanvas = self._letterbox.proses(frame)  # uint8 [1, H, W, 3] BGR
        if self._input_u8:
            return kanvas
        # BGR -> RGB, HWC -> CHW, normalisasi [0..1] langsung ke buffer float32.
        rgb = cv2.cvtColor(kanvas[0], cv2.COLOR_BGR2RGB)
        np.multiply(rgb.transpose(2, 0, 1), 1.0 / 255.0, out=self._input_f32[0], casting="unsafe")
        return self._input_f32

    def predict_raw(self, frame: np.ndarray) -> list[RawBox]:
        """Kembalikan daftar `(cls_id, conf, x1, y1, x2, y2)` dalam piksel frame asli."""
        h, w = frame.shape[:2]
        tensor_input = self._siapkan_input(frame)
        scale = self._letterbox.scale
        pad_x = float(self._letterbox.pad_x)
        pad_y = float(self._letterbox.pad_y)

        raw = self.request.infer({0: tensor_input})[0]

        if raw.ndim == 3 and raw.shape[2] == 6:
            return self._pasca_end2end(raw[0], scale, pad_x, pad_y, w, h)
        return self._pasca_standar(raw[0], scale, pad_x, pad_y, w, h)

    def _pasca_end2end(self, preds: np.ndarray, scale: float, pad_x: float, pad_y: float, w: int, h: int) -> list[RawBox]:
        """Output end2end [N, 6] = (x1, y1, x2, y2, conf, cls_id), sudah tanpa NMS."""
        preds = preds[preds[:, 4] >= self.conf]
        hasil: list[RawBox] = []
        for row in preds:
            x1 = float(np.clip((row[0] - pad_x) / scale, 0.0, w))
            y1 = float(np.clip((row[1] - pad_y) / scale, 0.0, h))
            x2 = float(np.clip((row[2] - pad_x) / scale, 0.0, w))
            y2 = float(np.clip((row[3] - pad_y) / scale, 0.0, h))
            hasil.append((int(row[5]), float(row[4]), x1, y1, x2, y2))
        return hasil

    def _pasca_standar(self, preds: np.ndarray, scale: float, pad_x: float, pad_y: float, w: int, h: int) -> list[RawBox]:
        """Output YOLO standar [4 + nc, N] (cx, cy, bw, bh, skor per kelas) -> filter + NMS."""
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # -> [N, 4 + nc]

        scores = preds[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(scores.shape[0]), cls_ids]

        keep = confs >= self.conf
        if not np.any(keep):
            return []

        boxes_xywh = preds[keep, :4]
        confs_f = confs[keep]
        cls_f = cls_ids[keep]

        # cx, cy, bw, bh (input model) -> x1, y1, bw, bh (frame asli) untuk NMSBoxes.
        bx1 = (boxes_xywh[:, 0] - 0.5 * boxes_xywh[:, 2] - pad_x) / scale
        by1 = (boxes_xywh[:, 1] - 0.5 * boxes_xywh[:, 3] - pad_y) / scale
        bw = boxes_xywh[:, 2] / scale
        bh = boxes_xywh[:, 3] / scale

        # Geser box tiap kelas sejauh max_dim agar NMS tidak menekan objek beda warna yang bertumpuk.
        offsets = cls_f.astype(np.float32) * float(max(w, h))
        nms_boxes = np.column_stack((bx1 + offsets, by1 + offsets, bw, bh)).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs_f.tolist(), self.conf, self.iou)
        if len(indices) == 0:
            return []

        idx = np.asarray(indices).reshape(-1)
        x1 = np.clip(bx1[idx], 0.0, w)
        y1 = np.clip(by1[idx], 0.0, h)
        x2 = np.clip(bx1[idx] + bw[idx], 0.0, w)
        y2 = np.clip(by1[idx] + bh[idx], 0.0, h)
        return [
            (int(c), float(s), float(a), float(b), float(cc), float(d))
            for c, s, a, b, cc, d in zip(cls_f[idx], confs_f[idx], x1, y1, x2, y2)
        ]


class _UltralyticsEngine:
    """Fallback backend Ultralytics untuk model `.pt`, `.onnx`, `.engine`, `.torchscript`."""

    def __init__(self, model_path: Path, device: str, imgsz: int, conf: float) -> None:
        import torch
        from ultralytics import YOLO

        # Jika user pakai default 'xpu' dengan model non-OpenVINO, arahkan otomatis ke CUDA/CPU.
        resolved_device = device
        if str(device).lower().startswith("xpu"):
            resolved_device = "0" if torch.cuda.is_available() else "cpu"

        self.model = YOLO(str(model_path), task="detect")
        self.device = resolved_device
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.device_aktif = resolved_device
        self.names: dict[int, str] = getattr(self.model, "names", {}) or {}

    def predict_raw(self, frame: np.ndarray) -> list[RawBox]:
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
        return [
            (int(cls_id), float(c_val), xyxy[0], xyxy[1], xyxy[2], xyxy[3])
            for xyxy, c_val, cls_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        ]


class FastDetector:
    """Detektor objek: otomatis memakai Direct OpenVINO jika modelnya OpenVINO IR (.xml/.bin)."""

    def __init__(self, cfg: Config, warmup_frames: int = 2) -> None:
        self.cfg = cfg
        model_path = Path(cfg.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

        is_openvino = (model_path.is_dir() and any(model_path.glob("*.xml"))) or model_path.suffix.lower() == ".xml"
        if is_openvino:
            self._engine: Any = _DirectOpenVINOEngine(
                model_path=model_path,
                device=cfg.device,
                conf=cfg.min_conf,
                iou=cfg.iou_nms,
                cache_dir=cfg.cache_dir,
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

        self.last_latency_ms = 0.0  # waktu inferensi + pasca-proses frame terakhir
        self._warmup(warmup_frames)

    def _warmup(self, frames: int) -> None:
        if frames <= 0:
            return
        dummy = np.zeros((self.cfg.tinggi, self.cfg.lebar, 3), dtype=np.uint8)
        for _ in range(frames):
            self._engine.predict_raw(dummy)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Jalankan inferensi dan kembalikan daftar `Detection` yang lolos filter kelas & luas."""
        tinggi, lebar = frame.shape[:2]
        t0 = time.perf_counter()
        raw_boxes = self._engine.predict_raw(frame)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        kelas_map = self.cfg.kelas_map
        min_area = self.cfg.min_area
        names = self._engine.names

        detections: list[Detection] = []
        for cls_id, conf_val, x1, y1, x2, y2 in raw_boxes:
            kelas = kelas_map.get(names.get(cls_id, str(cls_id)))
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
    latensi_ms: float | None = None,
) -> np.ndarray:
    """Tampilan super ringan: HANYA bounding box hasil deteksi, FPS, dan (opsional) latensi inferensi."""
    canvas = frame.copy()
    for det in detections:
        warna = _WARNA_KELAS.get(det.kelas, (255, 255, 255))
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(canvas, p1, p2, warna, 2)

        id_tag = f"#{det.track_id}" if det.track_id is not None else ""
        label = f"{det.kelas}{id_tag} {det.conf:.2f}"
        cv2.putText(canvas, label, (p1[0], max(16, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna, 2)

    teks = f"FPS: {fps:.1f}"
    if latensi_ms is not None:
        teks += f" | infer: {latensi_ms:.1f} ms"
    cv2.putText(canvas, teks, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return canvas
