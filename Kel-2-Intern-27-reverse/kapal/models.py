"""Struktur data ringan (`slots=True`) untuk komunikasi antar-komponen OOP."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    """Tahapan state machine misi otonom."""

    CARI_GERBANG = "CARI_GERBANG"
    LEWATI_GERBANG = "LEWATI_GERBANG"
    CARI_HITAM = "CARI_HITAM"
    LEWATI_HITAM = "LEWATI_HITAM"
    BELOK_KIRI = "BELOK_KIRI"
    ARAHKAN_KUNING = "ARAHKAN_KUNING"
    FOTO_KUNING = "FOTO_KUNING"
    KEMBALI_KE_BIRU = "KEMBALI_KE_BIRU"
    CARI_BIRU = "CARI_BIRU"
    DEKATI_BIRU = "DEKATI_BIRU"
    TABRAK_BIRU = "TABRAK_BIRU"
    REV_MUNDUR_BIRU = "REV_MUNDUR_BIRU"
    REV_PUTARI_BIRU = "REV_PUTARI_BIRU"
    REV_HINDARI_BIRU = "REV_HINDARI_BIRU"
    REV_ARAHKAN_KUNING = "REV_ARAHKAN_KUNING"
    REV_FOTO_KUNING = "REV_FOTO_KUNING"
    REV_KEMBALI_KE_HITAM = "REV_KEMBALI_KE_HITAM"
    REV_CARI_HITAM = "REV_CARI_HITAM"
    REV_LEWATI_HITAM = "REV_LEWATI_HITAM"
    REV_BELOK_KANAN = "REV_BELOK_KANAN"
    SELESAI = "SELESAI"
    FAILSAFE_BERHENTI = "FAILSAFE_BERHENTI"


@dataclass(frozen=True, slots=True)
class Detection:
    """Satu objek terdeteksi yang sudah dinormalisasi terhadap ukuran frame."""

    kelas: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    error_x: float
    area_ratio: float
    y2_ratio: float
    track_id: int | None = None


@dataclass(frozen=True, slots=True)
class Gate:
    """Pasangan gerbang hijau–merah yang valid."""

    hijau: Detection
    merah: Detection
    error_x: float
    lebar_ratio: float
    y2_max_ratio: float
    area_ratio: float


@dataclass(frozen=True, slots=True)
class Scene:
    """Ringkasan visual satu frame untuk pengambilan keputusan misi."""

    t: float
    gate: Gate | None
    satu_buoy: Detection | None
    hitam: Detection | None
    kuning: Detection | None
    biru: Detection | None
    deteksi: tuple[Detection, ...] = ()


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Snapshot telemetri kapal terbaru secara non-blocking."""

    t: float
    mode: str
    armed: bool
    lat: float
    lon: float
    heading: float
    groundspeed: float
    yaw_rate: float
    gps_fix: int
    ekf_ok: bool
    umur_heartbeat: float


@dataclass(frozen=True, slots=True)
class Command:
    """Perintah gerak kapal menuju VehicleController."""

    t: float
    maju: float
    belok: float
    alasan: str = ""
    ambil_foto: bool = False


@dataclass(frozen=True, slots=True)
class MissionStatus:
    """Status ringkas misi saat ini."""

    state: State
    gerbang_dilewati: int
    catatan: str = ""
    foto_tersimpan: bool = False

