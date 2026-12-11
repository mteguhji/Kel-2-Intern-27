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
from .models import Command, Detection, MissionStatus, Scene, State, VehicleState

_WARNA_KELAS: dict[str, tuple[int, int, int]] = {
    "hijau": (0, 210, 0),
    "merah": (0, 0, 240),
    "hitam": (50, 50, 50),
    "kuning": (0, 220, 255),
    "biru": (255, 140, 0),
    "biru_box": (255, 80, 0),
}
_DISPLAY_BUF: np.ndarray | None = None


def _ambil_kanvas(frame: np.ndarray) -> np.ndarray:
    """Salin frame ke buffer display pre-alokasi agar bebas alokasi heap berulang tiap frame."""
    global _DISPLAY_BUF
    if _DISPLAY_BUF is None or _DISPLAY_BUF.shape != frame.shape or _DISPLAY_BUF.dtype != frame.dtype:
        _DISPLAY_BUF = np.empty_like(frame)
    np.copyto(_DISPLAY_BUF, frame)
    return _DISPLAY_BUF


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

        # Khusus CPU: gabungkan konversi BGR uint8 NHWC -> RGB float32 NCHW /255 ke dalam graf SIMD OpenVINO.
        # Khusus GPU (xpu): tetap float32 NCHW RGB langsung ke input tensor agar presisi FP16 iGPU identik.
        self._input_u8 = target == "CPU"
        if self._input_u8:
            from openvino.preprocess import ColorFormat, PrePostProcessor

            ppp = PrePostProcessor(ov_model)
            ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(
                ColorFormat.BGR
            )
            ppp.input().model().set_layout(ov.Layout("NCHW"))
            ppp.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
            ov_model = ppp.build()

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

        # Pre-alokasi seluruh buffer + geometri letterbox ter-cache (nol alokasi array tiap frame)
        self._last_hw: tuple[int, int] | None = None
        self._scale = 1.0
        self._inv_scale = 1.0
        self._new_w = self.in_w
        self._new_h = self.in_h
        self._top = 0
        self._left = 0

        in_tensor_data = self.request.get_input_tensor(0).data
        if self._input_u8:
            self._direct_tensor = bool(
                in_tensor_data.shape == (1, self.in_h, self.in_w, 3)
                and in_tensor_data.dtype == np.uint8
                and in_tensor_data.flags.writeable
            )
            self._u8_input_buf = (
                in_tensor_data
                if self._direct_tensor
                else np.full((1, self.in_h, self.in_w, 3), 114, dtype=np.uint8)
            )
            self._u8_input_buf.fill(114)
            self._letterbox_buf = self._u8_input_buf[0]
            self._rgb_buf = np.empty((1, 1, 3), dtype=np.uint8)
            self._input_buf = np.empty((1, 1, 1, 1), dtype=np.float32)
        else:
            self._letterbox_buf = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
            self._rgb_buf = np.empty((self.in_h, self.in_w, 3), dtype=np.uint8)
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
            self._u8_input_buf = np.empty((1, 1, 1, 3), dtype=np.uint8)
        self._scale_f32 = np.float32(1.0 / 255.0)

    def _preprocess(self, frame: np.ndarray) -> tuple[float, float, float]:
        """Letterbox zero-allocation langsung ke tensor input OpenVINO (uint8 di CPU, float32 di GPU)."""
        h, w = frame.shape[:2]
        if self._last_hw != (h, w):
            self._scale = min(self.in_w / w, self.in_h / h)
            self._inv_scale = 1.0 / self._scale
            self._new_w = int(round(w * self._scale))
            self._new_h = int(round(h * self._scale))
            self._top = int(round((self.in_h - self._new_h) * 0.5 - 0.1))
            self._left = int(round((self.in_w - self._new_w) * 0.5 - 0.1))
            self._letterbox_buf.fill(114)
            self._last_hw = (h, w)

        # Resize langsung ke area tengah kanvas letterbox (in-place dst=roi, nol alokasi)
        roi = self._letterbox_buf[self._top : self._top + self._new_h, self._left : self._left + self._new_w]
        cv2.resize(frame, (self._new_w, self._new_h), dst=roi, interpolation=cv2.INTER_LINEAR)

        if not self._input_u8:
            # BGR -> RGB -> CHW float32 [0..1] langsung ke tensor input OpenVINO iGPU
            cv2.cvtColor(self._letterbox_buf, cv2.COLOR_BGR2RGB, dst=self._rgb_buf)
            np.multiply(self._rgb_buf.transpose(2, 0, 1), self._scale_f32, out=self._input_buf[0], casting="unsafe")
        return self._inv_scale, float(self._left), float(self._top)

    def predict_raw(self, frame: np.ndarray) -> list[tuple[int, float, float, float, float, float]]:
        """Jalankan inferensi dan kembalikan `(cls_id, conf, x1, y1, x2, y2)` dalam piksel frame."""
        h, w = frame.shape[:2]
        inv_scale, pad_x, pad_y = self._preprocess(frame)

        if self._direct_tensor:
            self.request.infer()
            raw = self.request.get_output_tensor(0).data
        else:
            buf = self._u8_input_buf if self._input_u8 else self._input_buf
            out = self.request.infer({0: buf})
            raw = next(iter(out.values()))

        # Format 1: output end2end [1, N, 6] -> (x1, y1, x2, y2, conf, cls_id)
        if raw.ndim == 3 and raw.shape[2] == 6:
            preds = raw[0]
            preds = preds[preds[:, 4] >= self.conf]
            if len(preds) == 0:
                return []
            x1_arr = np.clip((preds[:, 0] - pad_x) * inv_scale, 0.0, w)
            y1_arr = np.clip((preds[:, 1] - pad_y) * inv_scale, 0.0, h)
            x2_arr = np.clip((preds[:, 2] - pad_x) * inv_scale, 0.0, w)
            y2_arr = np.clip((preds[:, 3] - pad_y) * inv_scale, 0.0, h)
            return [
                (int(c_id), float(cf), float(ax1), float(ay1), float(ax2), float(ay2))
                for ax1, ay1, ax2, ay2, cf, c_id in zip(
                    x1_arr, y1_arr, x2_arr, y2_arr, preds[:, 4], preds[:, 5]
                )
            ]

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

        idx = np.asarray(indices).reshape(-1)
        x1_arr = np.clip(bx1[idx], 0.0, w)
        y1_arr = np.clip(by1[idx], 0.0, h)
        x2_arr = np.clip(bx1[idx] + bw[idx], 0.0, w)
        y2_arr = np.clip(by1[idx] + bh[idx], 0.0, h)
        return [
            (int(c_id), float(cf), float(ax1), float(ay1), float(ax2), float(ay2))
            for c_id, cf, ax1, ay1, ax2, ay2 in zip(
                cls_f[idx], confs_f[idx], x1_arr, y1_arr, x2_arr, y2_arr
            )
        ]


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

        if not raw_boxes:
            return []

        kelas_map = self.cfg.kelas_map
        min_area = self.cfg.min_area
        names = self._engine.names
        half_w = 0.5 * lebar
        inv_half_w = 1.0 / half_w
        inv_wh = 1.0 / float(lebar * tinggi)
        inv_h = 1.0 / float(tinggi)

        detections: list[Detection] = []
        for cls_id, conf_val, x1, y1, x2, y2 in raw_boxes:
            raw_name = names.get(cls_id, str(cls_id))
            kelas = kelas_map.get(raw_name)
            if kelas is None:
                continue
            area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1) * inv_wh
            if area_ratio < min_area:
                continue
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            detections.append(
                Detection(
                    kelas=kelas,
                    conf=conf_val,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    cx=cx,
                    cy=cy,
                    error_x=(cx - half_w) * inv_half_w,
                    area_ratio=area_ratio,
                    y2_ratio=y2 * inv_h,
                )
            )
        return detections


def _format_arah_gerak(maju: float, belok: float) -> str:
    """Terjemahkan nilai (maju m/s, belok deg/s) menjadi label arah yang mudah dibaca."""
    if abs(maju) < 0.02 and abs(belok) < 1.0:
        return "BERHENTI"
    if belok > 1.0:
        arah_belok = f"KANAN (+{belok:.1f} deg/s)"
    elif belok < -1.0:
        arah_belok = f"KIRI ({belok:.1f} deg/s)"
    else:
        arah_belok = "LURUS"

    if maju < -0.02:
        return f"MUNDUR | {arah_belok}" if arah_belok != "LURUS" else "MUNDUR"
    return arah_belok


def gambar_deteksi_minimal(
    frame: np.ndarray,
    detections: Sequence[Detection],
    fps: float,
    latency_ms: float | None = None,
    cmd: Command | None = None,
) -> np.ndarray:
    """Tampilan super ringan (`--show`): bounding box, FPS (+ ms inferensi), serta speed & arah gerak."""
    canvas = _ambil_kanvas(frame)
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

    if cmd is not None:
        teks_gerak = f"Speed: {cmd.maju:.2f} m/s | Arah: {_format_arah_gerak(cmd.maju, cmd.belok)}"
        cv2.putText(
            canvas,
            teks_gerak,
            (10, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 240, 0),
            2,
        )

    return canvas


def gambar_debug_overlay(
    frame: np.ndarray,
    detections: Sequence[Detection],
    fps: float,
    cfg: Config,
    latency_ms: float | None = None,
    scene: Scene | None = None,
    cmd: Command | None = None,
    status: MissionStatus | None = None,
    veh: VehicleState | None = None,
    locked_pair: tuple[int, int] | None = None,
    gate_armed: bool = False,
    reverse_leg: bool = False,
    hijau_kiri_aktif: bool = True,
) -> np.ndarray:
    """Overlay visual lengkap (`--debug`) mendukung misi normal & reverse tanpa drop FPS (~0,14 ms):

    - Garis vertikal pembelah tengah frame (`x = 320px`) + pita toleransi / garis target kiri-kanan.
    - Garis bantu kuning horizontal (`y_batas` sesuai fase aktif) sebagai ambang kedekatan/arming.
    - Garis koneksi Bola 1 <-> Bola 2 pada gerbang (maju H-Kiri/M-Kanan & pulang M-Kiri/H-Kanan)
      membentuk titik tengah Waypoint (`WP`) + vektor panah haluan.
    - Garis deviasi horizontal `error_x` dari sumbu tengah ke target aktif + steering gauge bar.
    - Panel HUD telemetri & state machine berbasis bit-shift ROI (`>>= 1`, tanpa `addWeighted` penuh).
    """
    canvas = _ambil_kanvas(frame)
    h, w = canvas.shape[:2]
    mid_x = w >> 1
    half_w = 0.5 * w
    bow_pt = (mid_x, h - 16)

    st = status.state if status is not None else State.CARI_GERBANG

    # 1. Tentukan garis bantu kuning horizontal (y_batas) & garis vertikal bantu sesuai fase aktif
    if st in (State.CARI_HITAM, State.LEWATI_HITAM, State.REV_KEMBALI_KE_HITAM, State.REV_CARI_HITAM, State.REV_LEWATI_HITAM):
        y_ref_ratio = cfg.y_batas_hitam
        y_ref_label = f"y_hitam={y_ref_ratio:.2f}"
    elif st in (
        State.KEMBALI_KE_BIRU,
        State.CARI_BIRU,
        State.DEKATI_BIRU,
        State.TABRAK_BIRU,
        State.REV_MUNDUR_BIRU,
        State.REV_PUTARI_BIRU,
        State.REV_HINDARI_BIRU,
    ):
        y_ref_ratio = cfg.y_batas_biru
        y_ref_label = f"y_biru={y_ref_ratio:.2f}"
    else:
        y_ref_ratio = cfg.y_batas
        y_ref_label = f"y_batas={y_ref_ratio:.2f}"

    y_line = int(h * y_ref_ratio)
    # Garis vertikal pembelah 320px (tengah layar)
    cv2.line(canvas, (mid_x, 0), (mid_x, h), (195, 195, 195), 1)
    # Garis bantu kuning horizontal
    cv2.line(canvas, (0, y_line), (w, y_line), (0, 230, 255), 1)
    cv2.putText(
        canvas,
        y_ref_label,
        (max(8, w - 122), max(16, y_line - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 230, 255),
        1,
    )

    # Pita bantu vertikal khusus fase foto kuning atau fase jaga bola hitam (kiri saat maju, kanan saat pulang)
    if st in (State.ARAHKAN_KUNING, State.FOTO_KUNING, State.REV_ARAHKAN_KUNING, State.REV_FOTO_KUNING):
        tol_px = int(cfg.tol_tengah * half_w)
        cv2.line(canvas, (mid_x - tol_px, 0), (mid_x - tol_px, h), (0, 220, 255), 1)
        cv2.line(canvas, (mid_x + tol_px, 0), (mid_x + tol_px, h), (0, 220, 255), 1)
    elif st in (State.CARI_HITAM, State.LEWATI_HITAM):
        tx_hitam = int(half_w + cfg.target_x_hitam * half_w)
        cv2.line(canvas, (tx_hitam, 0), (tx_hitam, h), (0, 200, 255), 1)
        cv2.putText(
            canvas,
            f"target_x={cfg.target_x_hitam:+.2f}",
            (max(6, tx_hitam - 44), h - 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 200, 255),
            1,
        )
    elif st in (State.REV_KEMBALI_KE_HITAM, State.REV_CARI_HITAM, State.REV_LEWATI_HITAM):
        tx_hitam_rev = int(half_w + 0.48 * half_w)
        cv2.line(canvas, (tx_hitam_rev, 0), (tx_hitam_rev, h), (0, 200, 255), 1)
        cv2.putText(
            canvas,
            "target_x=+0.48",
            (min(w - 115, max(6, tx_hitam_rev - 44)), h - 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 200, 255),
            1,
        )

    # 2. Gambar semua kotak deteksi + titik pusat
    for det in detections:
        warna = _WARNA_KELAS.get(det.kelas, (255, 255, 255))
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(canvas, p1, p2, warna, 2)
        cv2.circle(canvas, (int(det.cx), int(det.cy)), 3, warna, -1)

        id_tag = f"#{det.track_id}" if det.track_id is not None else ""
        label = f"{det.kelas}{id_tag} {det.conf:.2f}"
        cv2.putText(
            canvas,
            label,
            (p1[0], max(16, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            warna,
            2,
        )

    # 3. Koneksi Bola 1 <-> Bola 2 membentuk Waypoint gerbang (maju maupun reverse)
    target_pt: tuple[int, int] | None = None
    active_err_x: float | None = None
    wp_tag = ""

    if scene is not None:
        if scene.gate is not None and st in (State.CARI_GERBANG, State.LEWATI_GERBANG, State.REV_BELOK_KANAN):
            g = scene.gate
            hx, hy = int(g.hijau.cx), int(g.hijau.cy)
            mx, my = int(g.merah.cx), int(g.merah.cy)
            wx, wy = (hx + mx) >> 1, (hy + my) >> 1
            warna_koneksi = (0, 215, 255) if gate_armed else (255, 255, 0)
            cv2.line(canvas, (hx, hy), (mx, my), warna_koneksi, 2)
            cv2.circle(canvas, (hx, hy), 5, (0, 230, 0), -1)
            cv2.circle(canvas, (mx, my), 5, (0, 0, 250), -1)
            cv2.circle(canvas, (wx, wy), 9, warna_koneksi, 2)
            cv2.circle(canvas, (wx, wy), 3, (0, 0, 255), -1)
            target_pt = (wx, wy)
            active_err_x = g.error_x
            arah_wp = "REV-WP" if reverse_leg else "WP"
            wp_tag = f"{arah_wp} [ARMED]" if gate_armed else f"{arah_wp} w={g.lebar_ratio:.2f}"
        elif scene.satu_buoy is not None and st in (State.CARI_GERBANG, State.LEWATI_GERBANG):
            b = scene.satu_buoy
            bx, by = int(b.cx), int(b.cy)
            is_kiri = (b.kelas == "hijau") if hijau_kiri_aktif else (b.kelas == "merah")
            offset_err = b.error_x - (-0.48 if is_kiri else 0.48)
            vx = int(np.clip(mid_x + offset_err * half_w, 12, w - 12))
            cv2.line(canvas, (bx, by), (vx, by), (0, 200, 255), 1)
            cv2.circle(canvas, (vx, by), 7, (0, 200, 255), 2)
            target_pt = (vx, by)
            active_err_x = offset_err
            wp_tag = f"V-WP ({b.kelas})"
        elif scene.hitam is not None and st in (State.CARI_HITAM, State.LEWATI_HITAM):
            ht = scene.hitam
            hx, hy = int(ht.cx), int(ht.cy)
            err_ht = ht.error_x - cfg.target_x_hitam
            vx = int(np.clip(mid_x + err_ht * half_w, 12, w - 12))
            cv2.line(canvas, (hx, hy), (vx, hy), (0, 220, 255), 1)
            cv2.circle(canvas, (vx, hy), 7, (0, 220, 255), 2)
            target_pt = (vx, hy)
            active_err_x = err_ht
            wp_tag = "WP-HITAM(L)"
        elif scene.hitam is not None and st in (
            State.REV_KEMBALI_KE_HITAM,
            State.REV_CARI_HITAM,
            State.REV_LEWATI_HITAM,
        ):
            ht = scene.hitam
            hx, hy = int(ht.cx), int(ht.cy)
            err_ht = ht.error_x - 0.48
            vx = int(np.clip(mid_x + err_ht * half_w, 12, w - 12))
            cv2.line(canvas, (hx, hy), (vx, hy), (0, 220, 255), 1)
            cv2.circle(canvas, (vx, hy), 7, (0, 220, 255), 2)
            target_pt = (vx, hy)
            active_err_x = err_ht
            wp_tag = "WP-HITAM(R)"
        elif st == State.REV_HINDARI_BIRU and (scene.biru is not None or scene.kuning is not None):
            if scene.biru is not None and scene.kuning is not None:
                cv2.line(
                    canvas,
                    (int(scene.biru.cx), int(scene.biru.cy)),
                    (int(scene.kuning.cx), int(scene.kuning.cy)),
                    (0, 140, 255),
                    1,
                )
            if scene.biru is not None and scene.biru.error_x > -0.48:
                bx, by = int(scene.biru.cx), int(scene.biru.cy)
                err_b = scene.biru.error_x - (-0.68)
                vx = int(np.clip(mid_x + err_b * half_w, 12, w - 12))
                cv2.circle(canvas, (bx, by), 10, (0, 80, 255), 2)
                cv2.line(canvas, (bx, by), (vx, by), (0, 200, 255), 2)
                cv2.circle(canvas, (vx, by), 8, (0, 255, 255), 2)
                target_pt = (vx, by)
                active_err_x = err_b
                wp_tag = "WP-MELAMBUNG(R)"
            elif scene.kuning is not None:
                kx, ky = int(scene.kuning.cx), int(scene.kuning.cy)
                err_k = scene.kuning.error_x - (-0.42)
                vx = int(np.clip(mid_x + err_k * half_w, 12, w - 12))
                cv2.line(canvas, (kx, ky), (vx, ky), (0, 230, 255), 1)
                cv2.circle(canvas, (vx, ky), 8, (0, 230, 255), 2)
                target_pt = (vx, ky)
                active_err_x = err_k
                wp_tag = "WP-SISI-KUNING"
        elif scene.kuning is not None and st in (
            State.BELOK_KIRI,
            State.ARAHKAN_KUNING,
            State.FOTO_KUNING,
            State.REV_PUTARI_BIRU,
            State.REV_ARAHKAN_KUNING,
            State.REV_FOTO_KUNING,
        ):
            kn = scene.kuning
            target_pt = (int(kn.cx), int(kn.cy))
            active_err_x = kn.error_x
            wp_tag = "KUNING"
            cv2.circle(canvas, target_pt, 8, (0, 230, 255), 2)
        elif scene.biru is not None and st in (
            State.BELOK_KIRI,
            State.KEMBALI_KE_BIRU,
            State.CARI_BIRU,
            State.DEKATI_BIRU,
            State.TABRAK_BIRU,
            State.REV_MUNDUR_BIRU,
            State.REV_PUTARI_BIRU,
        ):
            br = scene.biru
            target_pt = (int(br.cx), int(br.cy))
            active_err_x = br.error_x
            wp_tag = "BIRU"
            cv2.circle(canvas, target_pt, 8, (255, 180, 0), 2)

    # 4. Gambar vektor trajectory dari haluan kapal + garis deviasi error_x terhadap 320px
    if target_pt is not None:
        tx, ty = target_pt
        cv2.arrowedLine(canvas, bow_pt, (tx, ty), (0, 255, 170), 2, tipLength=0.07)
        if wp_tag:
            cv2.putText(
                canvas,
                wp_tag,
                (min(w - 118, tx + 10), max(18, ty - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (0, 255, 255),
                1,
            )
        if active_err_x is not None:
            cv2.line(canvas, (mid_x, ty), (tx, ty), (255, 0, 255), 2)
            cv2.circle(canvas, (mid_x, ty), 3, (255, 255, 255), -1)
            cv2.putText(
                canvas,
                f"err_x={active_err_x:+.3f}",
                (min(w - 115, max(8, ((mid_x + tx) >> 1) - 38)), min(h - 30, ty + 17)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (255, 90, 255),
                1,
            )

    # 5. Panel HUD kiri atas dengan bit-shift ROI in-place (tanpa alokasi addWeighted!)
    hud_w = min(w - 8, 360)
    hud_h = min(h - 8, 128)
    canvas[6:hud_h, 6:hud_w] >>= 1

    arah_badge = "REV 3-2-1" if (reverse_leg or st.value.startswith("REV_")) else "MAJU 1-2-3"
    teks_fps = (
        f"FPS: {fps:.1f} [{arah_badge}]"
        if latency_ms is None
        else f"FPS: {fps:.1f} | {latency_ms:.1f}ms [{arah_badge}]"
    )
    cv2.putText(canvas, teks_fps, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)

    gate_str = f"{status.gerbang_dilewati}/{cfg.n_gerbang}" if status is not None else f"0/{cfg.n_gerbang}"
    pol_str = "H-L/M-R" if hijau_kiri_aktif else "M-L/H-R"
    cv2.putText(
        canvas,
        f"State: {st.value} | G:{gate_str} ({pol_str})",
        (12, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 255, 255),
        1,
    )

    lock_str = f"H#{locked_pair[0]}-M#{locked_pair[1]}" if locked_pair is not None else "-"
    arm_str = " [ARMED]" if gate_armed else ""
    foto_str = "OK" if (status is not None and status.foto_tersimpan) else "-"
    cv2.putText(
        canvas,
        f"Lock: {lock_str}{arm_str} | Foto: {foto_str}",
        (12, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 230, 255),
        1,
    )

    if cmd is not None:
        cv2.putText(
            canvas,
            f"Cmd: {cmd.maju:+.2f} m/s | {cmd.belok:+.1f} d/s ({_format_arah_gerak(cmd.maju, cmd.belok)})",
            (12, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 240, 0),
            1,
        )

    hdg_str = f"{veh.heading:05.1f} deg" if veh is not None else "---"
    mode_str = f"{veh.mode}/GPS:{veh.gps_fix}" if veh is not None else "NO-MAV"
    note_str = (status.catatan if status is not None else "")[:26]
    cv2.putText(
        canvas,
        f"Hdg: {hdg_str} ({mode_str}) | {note_str}",
        (12, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (205, 225, 255),
        1,
    )

    err_hud = f"{active_err_x:+.3f}" if active_err_x is not None else "---"
    cv2.putText(
        canvas,
        f"Center: {mid_x}px | err_x: {err_hud}",
        (12, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 130, 255),
        1,
    )

    # 6. Steering bar indikator belok di bagian bawah tengah
    if cmd is not None and w >= 240:
        bar_half = 90
        y_b1, y_b2 = h - 18, h - 6
        canvas[y_b1:y_b2, mid_x - bar_half : mid_x + bar_half] >>= 1
        cv2.rectangle(canvas, (mid_x - bar_half, y_b1), (mid_x + bar_half, y_b2), (150, 150, 150), 1)
        rasio_belok = max(-1.0, min(1.0, cmd.belok / max(cfg.batas_belok, 1.0)))
        ujung_x = mid_x + int(rasio_belok * bar_half)
        x_kiri_b, x_kanan_b = (ujung_x, mid_x) if ujung_x < mid_x else (mid_x, ujung_x)
        warna_bar = (0, 200, 255) if abs(rasio_belok) > 0.05 else (0, 255, 120)
        if x_kanan_b > x_kiri_b:
            cv2.rectangle(canvas, (x_kiri_b, y_b1 + 2), (x_kanan_b, y_b2 - 2), warna_bar, -1)
        cv2.line(canvas, (mid_x, y_b1 - 2), (mid_x, y_b2 + 2), (255, 255, 255), 2)

    return canvas
