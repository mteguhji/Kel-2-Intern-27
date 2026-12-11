"""Pelacakan bola (`BuoyTracker`), pembentukan gerbang (`GateEstimator`),
dan penghitung progres 3 gerbang (`GateCounter`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable, Sequence

from .config import Config
from .models import Detection, Gate, Scene, VehicleState


def jarak_meter(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Jarak dua titik GPS dalam meter (pendekatan bidang datar untuk jarak < 1 km)."""
    utara = (lat2 - lat1) * 111_320.0
    timur = (lon2 - lon1) * 111_320.0 * math.cos(math.radians(lat1))
    return math.hypot(utara, timur)


def pilih_terdekat(deteksi: Iterable[Detection]) -> Detection | None:
    """Pilih deteksi terbesar / terdekat di frame."""
    kandidat = list(deteksi)
    if not kandidat:
        return None
    return max(kandidat, key=lambda d: (d.area_ratio, d.y2_ratio, d.conf))


@dataclass(slots=True)
class _Track:
    track_id: int
    kelas: str
    last_cx: float
    last_cy: float
    last_seen_t: float
    vx: float = 0.0
    vy: float = 0.0


class BuoyTracker:
    """Memberi ID unik per warna bola berdasarkan kedekatan piksel ke `last_pixel`."""

    def __init__(self, cfg: Config) -> None:
        self.max_dist_px = float(cfg.track_max_dist_px)
        self.max_hilang = float(cfg.track_max_hilang)
        self._next_id: dict[str, int] = {}
        self._tracks: dict[str, dict[int, _Track]] = {}

    def reset(self) -> None:
        self._next_id.clear()
        self._tracks.clear()

    def _buat_track(self, det: Detection, t: float) -> _Track:
        tid = self._next_id.get(det.kelas, 0) + 1
        self._next_id[det.kelas] = tid
        trk = _Track(tid, det.kelas, det.cx, det.cy, t)
        self._tracks.setdefault(det.kelas, {})[tid] = trk
        return trk

    def _bersihkan(self, t: float) -> None:
        for kelas in list(self._tracks):
            aktif = self._tracks[kelas]
            expired = [tid for tid, trk in aktif.items() if (t - trk.last_seen_t) > self.max_hilang]
            for tid in expired:
                del aktif[tid]

    def update(self, detections: Sequence[Detection], t: float) -> list[Detection]:
        """Cocokkan deteksi baru dengan track aktif; bola jauh otomatis dapat ID baru."""
        self._bersihkan(t)
        if not detections:
            return []

        hasil: list[Detection | None] = [None] * len(detections)
        per_kelas: dict[str, list[int]] = {}
        for idx, det in enumerate(detections):
            per_kelas.setdefault(det.kelas, []).append(idx)

        for kelas, idx_list in per_kelas.items():
            tracks_kelas = self._tracks.get(kelas, {})
            kandidat: list[tuple[float, int, int]] = []

            for det_idx in idx_list:
                det = detections[det_idx]
                box_diag = math.hypot(det.x2 - det.x1, det.y2 - det.y1)
                batas = max(self.max_dist_px, 0.85 * box_diag)

                for tid, trk in tracks_kelas.items():
                    dt = max(0.0, t - trk.last_seen_t)
                    dist_last = math.hypot(det.cx - trk.last_cx, det.cy - trk.last_cy)
                    pred_x = trk.last_cx + trk.vx * min(dt, 0.35)
                    pred_y = trk.last_cy + trk.vy * min(dt, 0.35)
                    dist = min(dist_last, math.hypot(det.cx - pred_x, det.cy - pred_y))
                    if dist <= batas:
                        kandidat.append((dist, det_idx, tid))

            kandidat.sort(key=lambda item: item[0])
            dipakai_det: set[int] = set()
            dipakai_tid: set[int] = set()

            for _, det_idx, tid in kandidat:
                if det_idx in dipakai_det or tid in dipakai_tid:
                    continue
                det = detections[det_idx]
                trk = tracks_kelas[tid]
                dt = t - trk.last_seen_t
                if dt >= 0.01:
                    trk.vx = 0.6 * trk.vx + 0.4 * ((det.cx - trk.last_cx) / dt)
                    trk.vy = 0.6 * trk.vy + 0.4 * ((det.cy - trk.last_cy) / dt)
                trk.last_cx = det.cx
                trk.last_cy = det.cy
                trk.last_seen_t = t
                hasil[det_idx] = replace(det, track_id=tid)
                dipakai_det.add(det_idx)
                dipakai_tid.add(tid)

            for det_idx in idx_list:
                if det_idx not in dipakai_det:
                    trk_baru = self._buat_track(detections[det_idx], t)
                    hasil[det_idx] = replace(detections[det_idx], track_id=trk_baru.track_id)

        return [d for d in hasil if d is not None]


class GateEstimator:
    """Mengubah daftar Detection ber-ID menjadi `Scene` beserta validasi pasangan gerbang."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def cari_gerbang(
        self,
        hijau_list: Sequence[Detection],
        merah_list: Sequence[Detection],
        kunci_pasangan: tuple[int, int] | None = None,
        hijau_kiri: bool | None = None,
    ) -> Gate | None:
        """Cari pasangan hijau–merah paling dekat yang lulus urutan, kemiringan, dan proporsi."""
        if not hijau_list or not merah_list:
            return None

        cfg = self.cfg
        pakai_hijau_kiri = cfg.gerbang_hijau_kiri if hijau_kiri is None else bool(hijau_kiri)
        semua = [*hijau_list, *merah_list]
        kandidat: list[tuple[float, Detection, Detection, float]] = []

        for h in hijau_list:
            for m in merah_list:
                # 1. Validasi sisi kiri–kanan (maju: hijau kiri, pulang reverse: merah kiri)
                if pakai_hijau_kiri:
                    if h.cx >= m.cx:
                        continue
                elif m.cx >= h.cx:
                    continue

                # 2. Cegah kawin silang saat mengunci pasangan (h_id, m_id)
                cocok_terkunci = False
                if kunci_pasangan is not None and h.track_id is not None and m.track_id is not None:
                    h_sama = h.track_id == kunci_pasangan[0]
                    m_sama = m.track_id == kunci_pasangan[1]
                    if h_sama != m_sama:
                        continue
                    cocok_terkunci = h_sama and m_sama

                # 3. Validasi lebar minimum & kemiringan garis <= 30% (invalid, bukan error)
                lebar_ratio = abs(m.error_x - h.error_x) * 0.5
                if lebar_ratio < cfg.lebar_gerbang_min:
                    continue
                dx_px = abs(m.cx - h.cx)
                dy_px = abs(m.cy - h.cy)
                if dx_px <= 0.0 or (dy_px / dx_px) > cfg.kemiringan_gerbang_maks:
                    continue

                # 4. Validasi proporsi ukuran & beda tinggi vertikal
                a_min = min(h.area_ratio, m.area_ratio)
                a_max = max(h.area_ratio, m.area_ratio)
                if a_min <= 0.0 or (a_max / a_min) > cfg.rasio_area_maks:
                    continue
                dy = abs(h.y2_ratio - m.y2_ratio)
                if dy > cfg.beda_y2_maks:
                    continue
                # Cegah kawin silang bola gerbang depan (sangat dekat) dengan gerbang belakang (masih jauh)
                if not cocok_terkunci and max(h.y2_ratio, m.y2_ratio) >= 0.72 and min(h.y2_ratio, m.y2_ratio) <= 0.56:
                    continue

                min_y2 = min(h.y2_ratio, m.y2_ratio)
                avg_y2 = 0.5 * (h.y2_ratio + m.y2_ratio)
                x_kiri, x_kanan = (h.cx, m.cx) if h.cx < m.cx else (m.cx, h.cx)
                terhalang = any(
                    x_kiri < d.cx < x_kanan and d.y2_ratio >= min_y2
                    for d in semua
                    if d is not h and d is not m
                )
                skor = (
                    min_y2
                    + 0.9 * avg_y2
                    - 0.8 * dy
                    - 0.03 * (a_max / a_min)
                    - (0.35 if terhalang else 0.0)
                    + (0.35 if cocok_terkunci else 0.0)
                )
                kandidat.append((skor, h, m, lebar_ratio))

        if not kandidat:
            return None

        _, h, m, lebar_ratio = max(kandidat, key=lambda item: item[0])
        return Gate(
            hijau=h,
            merah=m,
            error_x=0.5 * (h.error_x + m.error_x),
            lebar_ratio=lebar_ratio,
            y2_max_ratio=max(h.y2_ratio, m.y2_ratio),
            area_ratio=0.5 * (h.area_ratio + m.area_ratio),
        )

    def bangun_scene(
        self,
        detections: Sequence[Detection],
        t: float,
        kunci_pasangan: tuple[int, int] | None = None,
        abaikan_ids: set[tuple[str, int]] | None = None,
        hijau_kiri: bool | None = None,
    ) -> Scene:
        """Kelompokkan deteksi menjadi objek `Scene` siap pakai untuk MissionController."""
        hijau: list[Detection] = []
        merah: list[Detection] = []
        hitam: list[Detection] = []
        kuning: list[Detection] = []
        biru: list[Detection] = []

        for d in detections:
            if abaikan_ids and d.track_id is not None and (d.kelas, d.track_id) in abaikan_ids:
                continue
            if d.kelas == "hijau":
                hijau.append(d)
            elif d.kelas == "merah":
                merah.append(d)
            elif d.kelas == "hitam":
                hitam.append(d)
            elif d.kelas == "kuning":
                kuning.append(d)
            elif d.kelas == "biru":
                biru.append(d)

        gate = self.cari_gerbang(hijau, merah, kunci_pasangan=kunci_pasangan, hijau_kiri=hijau_kiri)
        satu_buoy = None if gate is not None else pilih_terdekat([*hijau, *merah])

        return Scene(
            t=float(t),
            gate=gate,
            satu_buoy=satu_buoy,
            hitam=pilih_terdekat(hitam),
            kuning=pilih_terdekat(kuning),
            biru=pilih_terdekat(biru),
            deteksi=tuple(detections),
        )


class GateCounter:
    """Penghitung progres gerbang 1 -> 2 -> 3 yang tahan kapal miring & kedipan webcam."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.count = 0
        self._armed = False
        self._peak_area = 0.0
        self._last_count_t = -math.inf
        self._last_count_pos: tuple[float, float] | None = None

        self._hilang_sejak: float | None = None
        self._dekat_terakhir_t: float | None = None
        self._area_drop_sejak: float | None = None
        self._id_ganti_sejak: float | None = None
        self._hijau_dekat_t: float | None = None
        self._merah_dekat_t: float | None = None
        self._hijau_dekat_streak = 0
        self._merah_dekat_streak = 0
        self._hijau_keluar_t: float | None = None
        self._merah_keluar_t: float | None = None

        self._locked_pair: tuple[int, int] | None = None
        self._locked_last_seen_t: float | None = None
        self._locked_last_y2: float = 0.0
        self._passed_ids: set[tuple[str, int]] = set()

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def locked_pair(self) -> tuple[int, int] | None:
        return self._locked_pair

    @property
    def passed_ids(self) -> set[tuple[str, int]]:
        return set(self._passed_ids)

    def reset_arming(self) -> None:
        self._armed = False
        self._peak_area = 0.0
        self._hilang_sejak = None
        self._dekat_terakhir_t = None
        self._area_drop_sejak = None
        self._id_ganti_sejak = None
        self._hijau_dekat_t = None
        self._merah_dekat_t = None
        self._hijau_dekat_streak = 0
        self._merah_dekat_streak = 0
        self._hijau_keluar_t = None
        self._merah_keluar_t = None

    def reset_penuh(self) -> None:
        """Reset total counter gerbang saat memulai fase pulang (reverse 3 -> 2 -> 1)."""
        self.count = 0
        self._last_count_t = -math.inf
        self._last_count_pos = None
        self._locked_pair = None
        self._locked_last_seen_t = None
        self._locked_last_y2 = 0.0
        self._passed_ids.clear()
        self.reset_arming()

    def paksa_selesai(self, jumlah: int) -> None:
        if jumlah > self.count:
            self.count = jumlah
        self.reset_arming()

    def _ekstrak_sisi(self, scene: Scene) -> tuple[Detection | None, Detection | None]:
        hijau_k: list[Detection] = []
        merah_k: list[Detection] = []
        for d in scene.deteksi:
            if d.track_id is not None and (d.kelas, d.track_id) in self._passed_ids:
                continue
            if d.kelas == "hijau":
                hijau_k.append(d)
            elif d.kelas == "merah":
                merah_k.append(d)

        h = pilih_terdekat(hijau_k) or (scene.gate.hijau if scene.gate else None)
        m = pilih_terdekat(merah_k) or (scene.gate.merah if scene.gate else None)
        if scene.satu_buoy is not None:
            if scene.satu_buoy.kelas == "hijau" and h is None:
                h = scene.satu_buoy
            elif scene.satu_buoy.kelas == "merah" and m is None:
                m = scene.satu_buoy
        return h, m

    def _boleh_hitung(self, vehicle: VehicleState, t: float) -> bool:
        if (t - self._last_count_t) < self.cfg.cooldown_gerbang:
            return False
        if (
            self._last_count_pos is not None
            and vehicle.gps_fix >= 2
            and (vehicle.lat != 0.0 or vehicle.lon != 0.0)
        ):
            dist = jarak_meter(self._last_count_pos[0], self._last_count_pos[1], vehicle.lat, vehicle.lon)
            if dist < self.cfg.jarak_min_gerbang:
                return False
        return True

    def _catat_lewat(self, vehicle: VehicleState, t: float) -> bool:
        if not self._boleh_hitung(vehicle, t):
            return False
        self.count += 1
        self._last_count_t = t
        if vehicle.gps_fix >= 2 and (vehicle.lat != 0.0 or vehicle.lon != 0.0):
            self._last_count_pos = (vehicle.lat, vehicle.lon)
        if self._locked_pair is not None:
            self._passed_ids.add(("hijau", self._locked_pair[0]))
            self._passed_ids.add(("merah", self._locked_pair[1]))
            self._locked_pair = None
            self._locked_last_seen_t = None
            self._locked_last_y2 = 0.0
        self.reset_arming()
        return True

    def update(self, scene: Scene, vehicle: VehicleState, t: float) -> bool:
        """Perbarui counter; mengembalikan `True` tepat saat gerbang bertambah +1."""
        cfg = self.cfg
        hijau, merah = self._ekstrak_sisi(scene)
        y_batas = cfg.y_batas
        jendela = cfg.jendela_lewat

        if not self._armed:
            if self._hijau_dekat_t is not None and (t - self._hijau_dekat_t) > jendela * 2:
                self._hijau_dekat_t = self._hijau_keluar_t = None
            if self._merah_dekat_t is not None and (t - self._merah_dekat_t) > jendela * 2:
                self._merah_dekat_t = self._merah_keluar_t = None

        # Lapis 1: catat kedekatan dan keluarnya masing-masing sisi (tahan kapal miring & anti-flicker 1 frame)
        if hijau is not None and hijau.y2_ratio >= y_batas:
            self._hijau_dekat_streak += 1
            if self._hijau_dekat_streak >= 2:
                self._hijau_dekat_t = t
                self._hijau_keluar_t = None
        else:
            self._hijau_dekat_streak = 0
            if hijau is None and self._hijau_dekat_t is not None and self._hijau_keluar_t is None:
                if (t - self._hijau_dekat_t) <= jendela:
                    self._hijau_keluar_t = t

        if merah is not None and merah.y2_ratio >= y_batas:
            self._merah_dekat_streak += 1
            if self._merah_dekat_streak >= 2:
                self._merah_dekat_t = t
                self._merah_keluar_t = None
        else:
            self._merah_dekat_streak = 0
            if merah is None and self._merah_dekat_t is not None and self._merah_keluar_t is None:
                if (t - self._merah_dekat_t) <= jendela:
                    self._merah_keluar_t = t

        gate = scene.gate
        if gate is not None:
            pair_now = (
                (gate.hijau.track_id, gate.merah.track_id)
                if gate.hijau.track_id is not None and gate.merah.track_id is not None
                else None
            )
            if pair_now is not None:
                if self._locked_pair is None:
                    self._locked_pair = pair_now
                    self._locked_last_seen_t = t
                    self._locked_last_y2 = gate.y2_max_ratio
                elif pair_now == self._locked_pair:
                    self._locked_last_seen_t = t
                    self._locked_last_y2 = gate.y2_max_ratio
                elif not self._armed:
                    # Ganti kunci hanya jika gerbang baru jelas lebih dekat atau pasangan lama hilang >= 0,28 dtk
                    lama_hilang = (t - (self._locked_last_seen_t or t)) >= 0.28
                    lebih_dekat = gate.y2_max_ratio > (self._locked_last_y2 + 0.04)
                    if lebih_dekat or lama_hilang:
                        self._locked_pair = pair_now
                        self._locked_last_seen_t = t
                        self._locked_last_y2 = gate.y2_max_ratio

            sisi_dekat = gate.hijau.y2_ratio >= y_batas or gate.merah.y2_ratio >= y_batas
            if sisi_dekat and gate.lebar_ratio >= cfg.lebar_dekat:
                if not self._armed and pair_now is not None:
                    self._locked_pair = pair_now
                    self._locked_last_seen_t = t
                    self._locked_last_y2 = gate.y2_max_ratio
                self._armed = True
                if gate.area_ratio > self._peak_area:
                    self._peak_area = gate.area_ratio

        # Lepas kunci jika masih jauh dan pasangan lama kedaluwarsa di tracker
        if (
            not self._armed
            and self._locked_pair is not None
            and self._locked_last_seen_t is not None
            and (t - self._locked_last_seen_t) > cfg.track_max_hilang
        ):
            self._locked_pair = None
            self._locked_last_seen_t = None
            self._locked_last_y2 = 0.0

        # Arming asinkron bila kedua sisi sempat dekat dalam jendela waktu
        if (
            not self._armed
            and self._hijau_dekat_t is not None
            and self._merah_dekat_t is not None
            and abs(self._hijau_dekat_t - self._merah_dekat_t) <= jendela
        ):
            self._armed = True
            areas = [d.area_ratio for d in (hijau, merah) if d is not None]
            if areas:
                self._peak_area = max(self._peak_area, sum(areas) / len(areas))

        if not self._armed:
            return False

        ada_bola_dekat = (
            (hijau is not None and hijau.y2_ratio >= y_batas * 0.85)
            or (merah is not None and merah.y2_ratio >= y_batas * 0.85)
        )
        if ada_bola_dekat:
            self._dekat_terakhir_t = t

        # Trigger A: gerbang baru jauh menggantikan gerbang lama secara konsisten >= debounce
        gerbang_baru_jauh = (
            gate is not None
            and self._peak_area > 0.0
            and gate.y2_max_ratio < y_batas * 0.90
            and gate.lebar_ratio < cfg.lebar_dekat * 0.90
            and gate.area_ratio < self._peak_area * (1.0 - cfg.area_drop_ratio)
        )
        lama_tanpa_dekat = (
            not ada_bola_dekat
            and self._dekat_terakhir_t is not None
            and (t - self._dekat_terakhir_t) >= cfg.debounce_hilang
        )
        if gerbang_baru_jauh:
            if self._area_drop_sejak is None:
                self._area_drop_sejak = t
            if lama_tanpa_dekat or (t - self._area_drop_sejak) >= cfg.debounce_hilang:
                return self._catat_lewat(vehicle, t)
        else:
            self._area_drop_sejak = None

        # Trigger B: kedua ID pasangan berganti ke pasangan gerbang baru konsisten >= debounce
        pasangan_id_baru = (
            gate is not None
            and self._locked_pair is not None
            and gate.hijau.track_id is not None
            and gate.merah.track_id is not None
            and gate.hijau.track_id != self._locked_pair[0]
            and gate.merah.track_id != self._locked_pair[1]
        )
        if pasangan_id_baru:
            if self._id_ganti_sejak is None:
                self._id_ganti_sejak = t
            if (t - self._id_ganti_sejak) >= cfg.debounce_hilang:
                return self._catat_lewat(vehicle, t)
        else:
            self._id_ganti_sejak = None

        # Trigger C: kedua sisi keluar dalam jendela waktu + debounce
        if (
            self._hijau_keluar_t is not None
            and self._merah_keluar_t is not None
            and abs(self._hijau_keluar_t - self._merah_keluar_t) <= jendela
            and (t - max(self._hijau_keluar_t, self._merah_keluar_t)) >= cfg.debounce_hilang
        ):
            if gate is None or (gate.hijau.y2_ratio < y_batas and gate.merah.y2_ratio < y_batas):
                return self._catat_lewat(vehicle, t)

        # Trigger D: gerbang dan sisi dekat hilang terus-menerus >= debounce
        sisi_sisa = ada_bola_dekat or (
            scene.satu_buoy is not None
            and (self._hijau_keluar_t is not None or self._merah_keluar_t is not None)
        )
        if gate is None and not sisi_sisa:
            if self._hilang_sejak is None:
                self._hilang_sejak = t
            elif (t - self._hilang_sejak) >= cfg.debounce_hilang:
                return self._catat_lewat(vehicle, t)
        else:
            self._hilang_sejak = None
            if gate is not None and gate.area_ratio > self._peak_area:
                self._peak_area = gate.area_ratio

        return False

