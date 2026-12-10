"""Pelacakan bola, pembentukan gerbang, dan penghitung progres gerbang.

Alur data per frame:
    deteksi mentah --BuoyTracker--> deteksi ber-ID --GateEstimator--> Scene
    Scene + telemetri --GateCounter--> "gerbang bertambah?" (dipakai MissionController)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable, Sequence

from .config import Config
from .laju import PenyetaraFrame, alpha_setara
from .models import Detection, Gate, Scene, VehicleState

# Prediksi posisi track memakai kecepatan piksel, maksimal sejauh 0,35 detik ke depan.
_BATAS_PREDIKSI_DETIK = 0.35
# Box besar (bola dekat) boleh bergeser hingga 85% diagonalnya antar frame.
_FAKTOR_DIAG_BOX = 0.85
# EMA kecepatan track per frame @hz_referensi (0,4 = bobot pengukuran baru).
_ALPHA_KECEPATAN = 0.4


def jarak_meter(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Jarak dua titik GPS dalam meter (pendekatan bidang datar untuk jarak < 1 km)."""
    utara = (lat2 - lat1) * 111_320.0
    timur = (lon2 - lon1) * 111_320.0 * math.cos(math.radians(lat1))
    return math.hypot(utara, timur)


def pilih_terdekat(deteksi: Iterable[Detection]) -> Detection | None:
    """Pilih deteksi terbesar / terdekat di frame (luas box, lalu posisi bawah, lalu conf)."""
    kandidat = list(deteksi)
    if not kandidat:
        return None
    return max(kandidat, key=lambda d: (d.area_ratio, d.y2_ratio, d.conf))


# =================================================================== Tracker


@dataclass(slots=True)
class _Track:
    track_id: int
    kelas: str
    last_cx: float
    last_cy: float
    last_seen_t: float
    vx: float = 0.0  # piksel/detik
    vy: float = 0.0


class BuoyTracker:
    """Memberi ID unik per warna bola berdasarkan kedekatan piksel ke posisi terakhirnya.

    Bola yang jauh dari semua track aktif (atau warna baru) otomatis mendapat ID baru.
    Track yang tidak terlihat lebih dari `track_max_hilang` detik dihapus.
    """

    def __init__(self, cfg: Config) -> None:
        self.max_dist_px = float(cfg.track_max_dist_px)
        self.max_hilang = float(cfg.track_max_hilang)
        self._next_id: dict[str, int] = {}
        self._tracks: dict[str, dict[int, _Track]] = {}
        self._penyetara = PenyetaraFrame(cfg.hz_referensi)

    def reset(self) -> None:
        self._next_id.clear()
        self._tracks.clear()
        self._penyetara.reset()

    def _buat_track(self, det: Detection, t: float) -> _Track:
        tid = self._next_id.get(det.kelas, 0) + 1
        self._next_id[det.kelas] = tid
        trk = _Track(tid, det.kelas, det.cx, det.cy, t)
        self._tracks.setdefault(det.kelas, {})[tid] = trk
        return trk

    def _hapus_track_kedaluwarsa(self, t: float) -> None:
        for aktif in self._tracks.values():
            expired = [tid for tid, trk in aktif.items() if (t - trk.last_seen_t) > self.max_hilang]
            for tid in expired:
                del aktif[tid]

    def _kandidat_pasangan(
        self, detections: Sequence[Detection], idx_list: list[int], tracks_kelas: dict[int, _Track], t: float
    ) -> list[tuple[float, int, int]]:
        """Semua pasangan (jarak, indeks deteksi, id track) yang cukup dekat, urut dari terdekat."""
        kandidat: list[tuple[float, int, int]] = []
        for det_idx in idx_list:
            det = detections[det_idx]
            box_diag = math.hypot(det.x2 - det.x1, det.y2 - det.y1)
            batas = max(self.max_dist_px, _FAKTOR_DIAG_BOX * box_diag)

            for tid, trk in tracks_kelas.items():
                dt_pred = min(max(0.0, t - trk.last_seen_t), _BATAS_PREDIKSI_DETIK)
                pred_x = trk.last_cx + trk.vx * dt_pred
                pred_y = trk.last_cy + trk.vy * dt_pred
                # Ambil jarak terkecil: ke posisi terakhir atau ke posisi prediksi.
                dist = min(
                    math.hypot(det.cx - trk.last_cx, det.cy - trk.last_cy),
                    math.hypot(det.cx - pred_x, det.cy - pred_y),
                )
                if dist <= batas:
                    kandidat.append((dist, det_idx, tid))
        kandidat.sort(key=lambda item: item[0])
        return kandidat

    def _perbarui_track(self, trk: _Track, det: Detection, t: float, alpha: float) -> None:
        dt = t - trk.last_seen_t
        if dt > 1e-4:
            trk.vx = (1.0 - alpha) * trk.vx + alpha * ((det.cx - trk.last_cx) / dt)
            trk.vy = (1.0 - alpha) * trk.vy + alpha * ((det.cy - trk.last_cy) / dt)
        trk.last_cx = det.cx
        trk.last_cy = det.cy
        trk.last_seen_t = t

    def update(self, detections: Sequence[Detection], t: float) -> list[Detection]:
        """Cocokkan deteksi baru dengan track aktif dan kembalikan deteksi yang sudah ber-ID."""
        alpha = alpha_setara(_ALPHA_KECEPATAN, self._penyetara.update(t))
        self._hapus_track_kedaluwarsa(t)
        if not detections:
            return []

        hasil: list[Detection | None] = [None] * len(detections)
        per_kelas: dict[str, list[int]] = {}
        for idx, det in enumerate(detections):
            per_kelas.setdefault(det.kelas, []).append(idx)

        for kelas, idx_list in per_kelas.items():
            tracks_kelas = self._tracks.get(kelas, {})
            dipakai_det: set[int] = set()
            dipakai_tid: set[int] = set()

            # Greedy: pasangan terdekat dipasangkan dulu, masing-masing hanya sekali.
            for _, det_idx, tid in self._kandidat_pasangan(detections, idx_list, tracks_kelas, t):
                if det_idx in dipakai_det or tid in dipakai_tid:
                    continue
                self._perbarui_track(tracks_kelas[tid], detections[det_idx], t, alpha)
                hasil[det_idx] = replace(detections[det_idx], track_id=tid)
                dipakai_det.add(det_idx)
                dipakai_tid.add(tid)

            # Deteksi tanpa pasangan = bola baru.
            for det_idx in idx_list:
                if det_idx not in dipakai_det:
                    trk_baru = self._buat_track(detections[det_idx], t)
                    hasil[det_idx] = replace(detections[det_idx], track_id=trk_baru.track_id)

        return [d for d in hasil if d is not None]


# ============================================================ Estimasi gerbang


def _buat_gate(h: Detection, m: Detection, lebar_ratio: float) -> Gate:
    return Gate(
        hijau=h,
        merah=m,
        error_x=0.5 * (h.error_x + m.error_x),
        lebar_ratio=lebar_ratio,
        y2_max_ratio=max(h.y2_ratio, m.y2_ratio),
        area_ratio=0.5 * (h.area_ratio + m.area_ratio),
    )


class GateEstimator:
    """Mengubah daftar Detection ber-ID menjadi `Scene` beserta validasi pasangan gerbang."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def cari_gerbang(
        self,
        hijau_list: Sequence[Detection],
        merah_list: Sequence[Detection],
        kunci_pasangan: tuple[int, int] | None = None,
    ) -> Gate | None:
        """Cari pasangan hijau–merah terbaik yang lulus urutan, kemiringan, dan proporsi.

        Jika `kunci_pasangan` (id hijau, id merah) terlihat dan valid, pasangan itu langsung
        dipakai. Selain itu dipilih pasangan dengan skor tertinggi (paling dekat & sejajar).
        """
        if not hijau_list or not merah_list:
            return None

        cfg = self.cfg
        semua = [*hijau_list, *merah_list]
        kandidat: list[tuple[float, Detection, Detection, float]] = []

        for h in hijau_list:
            for m in merah_list:
                # 1. Sisi kiri–kanan (default: hijau kiri, merah kanan)
                if cfg.gerbang_hijau_kiri:
                    if h.cx >= m.cx:
                        continue
                elif m.cx >= h.cx:
                    continue

                # 2. Cegah kawin silang: saat terkunci, hanya terima pasangan yang dua-duanya
                #    sama dengan kunci atau dua-duanya berbeda dari kunci.
                cocok_terkunci = False
                if kunci_pasangan is not None and h.track_id is not None and m.track_id is not None:
                    h_sama = h.track_id == kunci_pasangan[0]
                    m_sama = m.track_id == kunci_pasangan[1]
                    if h_sama != m_sama:
                        continue
                    cocok_terkunci = h_sama and m_sama

                # 3. Lebar minimum & kemiringan garis <= 30%
                lebar_ratio = abs(m.error_x - h.error_x) * 0.5
                if lebar_ratio < cfg.lebar_gerbang_min:
                    continue
                dx_px = abs(m.cx - h.cx)
                dy_px = abs(m.cy - h.cy)
                if dx_px <= 0.0 or (dy_px / dx_px) > cfg.kemiringan_gerbang_maks:
                    continue

                # 4. Proporsi ukuran & beda tinggi bawah box
                a_min = min(h.area_ratio, m.area_ratio)
                a_max = max(h.area_ratio, m.area_ratio)
                if a_min <= 0.0 or (a_max / a_min) > cfg.rasio_area_maks:
                    continue
                dy = abs(h.y2_ratio - m.y2_ratio)
                if dy > cfg.beda_y2_maks:
                    continue

                if cocok_terkunci:
                    return _buat_gate(h, m, lebar_ratio)

                # 5. Skor: makin dekat (y2 besar), makin sejajar, makin mirip ukurannya makin baik.
                #    Dikurangi jika ada bola lain di antara keduanya yang sama dekat (terhalang).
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
                )
                kandidat.append((skor, h, m, lebar_ratio))

        if not kandidat:
            return None
        _, h, m, lebar_ratio = max(kandidat, key=lambda item: item[0])
        return _buat_gate(h, m, lebar_ratio)

    def bangun_scene(
        self,
        detections: Sequence[Detection],
        t: float,
        kunci_pasangan: tuple[int, int] | None = None,
        abaikan_ids: set[tuple[str, int]] | None = None,
    ) -> Scene:
        """Kelompokkan deteksi per warna menjadi `Scene` siap pakai untuk MissionController.

        `abaikan_ids` berisi (kelas, track_id) bola gerbang yang sudah dilewati.
        """
        per_warna: dict[str, list[Detection]] = {"hijau": [], "merah": [], "hitam": [], "kuning": [], "biru": []}
        for d in detections:
            if abaikan_ids and d.track_id is not None and (d.kelas, d.track_id) in abaikan_ids:
                continue
            daftar = per_warna.get(d.kelas)
            if daftar is not None:
                daftar.append(d)

        hijau, merah = per_warna["hijau"], per_warna["merah"]
        gate = self.cari_gerbang(hijau, merah, kunci_pasangan=kunci_pasangan)
        satu_buoy = None if gate is not None else pilih_terdekat([*hijau, *merah])

        return Scene(
            t=float(t),
            gate=gate,
            satu_buoy=satu_buoy,
            hitam=pilih_terdekat(per_warna["hitam"]),
            kuning=pilih_terdekat(per_warna["kuning"]),
            biru=pilih_terdekat(per_warna["biru"]),
            deteksi=tuple(detections),
        )


# ========================================================= Penghitung gerbang


class GateCounter:
    """Penghitung progres gerbang 1 -> 2 -> 3 yang tahan kapal miring & kedipan webcam.

    Cara kerja:
    1. *Arming*: gerbang dianggap "sedang dilewati" bila sudah dekat (box di bawah `y_batas`
       dan cukup lebar), atau bila bola hijau dan merah masing-masing sempat dekat dalam
       `jendela_lewat` detik.
    2. Setelah armed, gerbang dihitung +1 bila salah satu trigger berikut terpenuhi:
       A. gerbang baru yang jauh menggantikan gerbang lama (luas turun drastis),
       B. ID kedua bola pasangan berganti ke pasangan baru,
       C. bola hijau dan merah sama-sama keluar frame,
       D. tidak ada gerbang maupun bola dekat yang terlihat lagi.
       Semua trigger harus konsisten minimal `debounce_hilang` detik.
    3. Hitungan ditolak jika masih dalam `cooldown_gerbang` atau GPS belum bergerak
       `jarak_min_gerbang` meter dari hitungan sebelumnya.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.count = 0
        self._armed = False
        self._peak_area = 0.0
        self._last_count_t = -math.inf
        self._last_count_pos: tuple[float, float] | None = None

        # Timer (timestamp detik) untuk masing-masing trigger dan sisi
        self._hilang_sejak: float | None = None
        self._dekat_terakhir_t: float | None = None
        self._area_drop_sejak: float | None = None
        self._id_ganti_sejak: float | None = None
        self._hijau_dekat_t: float | None = None
        self._merah_dekat_t: float | None = None
        self._hijau_keluar_t: float | None = None
        self._merah_keluar_t: float | None = None

        # Pasangan (id hijau, id merah) yang sedang dilewati & bola yang sudah dilewati
        self._locked_pair: tuple[int, int] | None = None
        self._locked_last_seen_t: float | None = None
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
        self._hijau_keluar_t = None
        self._merah_keluar_t = None

    def paksa_selesai(self, jumlah: int) -> None:
        if jumlah > self.count:
            self.count = jumlah
        self.reset_arming()

    # ------------------------------------------------------------ Bantuan

    def _ekstrak_sisi(self, scene: Scene) -> tuple[Detection | None, Detection | None]:
        """Bola hijau & merah terdekat yang belum dilewati (boleh dari gerbang atau satu bola)."""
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

    def _gps_valid(self, vehicle: VehicleState) -> bool:
        return vehicle.gps_fix >= 2 and (vehicle.lat != 0.0 or vehicle.lon != 0.0)

    def _boleh_hitung(self, vehicle: VehicleState, t: float) -> bool:
        if (t - self._last_count_t) < self.cfg.cooldown_gerbang:
            return False
        if self._last_count_pos is not None and self._gps_valid(vehicle):
            dist = jarak_meter(self._last_count_pos[0], self._last_count_pos[1], vehicle.lat, vehicle.lon)
            if dist < self.cfg.jarak_min_gerbang:
                return False
        return True

    def _catat_lewat(self, vehicle: VehicleState, t: float) -> bool:
        if not self._boleh_hitung(vehicle, t):
            return False
        self.count += 1
        self._last_count_t = t
        if self._gps_valid(vehicle):
            self._last_count_pos = (vehicle.lat, vehicle.lon)
        if self._locked_pair is not None:
            self._passed_ids.add(("hijau", self._locked_pair[0]))
            self._passed_ids.add(("merah", self._locked_pair[1]))
            self._locked_pair = None
            self._locked_last_seen_t = None
        self.reset_arming()
        return True

    # ---------------------------------------------- Tahap 1: catat & arming

    def _lupakan_sisi_lama(self, t: float) -> None:
        """Saat belum armed, lupakan catatan sisi yang sudah lewat 2x jendela waktu."""
        batas = self.cfg.jendela_lewat * 2
        if self._hijau_dekat_t is not None and (t - self._hijau_dekat_t) > batas:
            self._hijau_dekat_t = self._hijau_keluar_t = None
        if self._merah_dekat_t is not None and (t - self._merah_dekat_t) > batas:
            self._merah_dekat_t = self._merah_keluar_t = None

    def _catat_sisi(self, hijau: Detection | None, merah: Detection | None, t: float) -> None:
        """Catat kapan tiap sisi terakhir dekat dan kapan keluar frame (tahan kapal miring)."""
        y_batas = self.cfg.y_batas
        jendela = self.cfg.jendela_lewat

        if hijau is not None and hijau.y2_ratio >= y_batas:
            self._hijau_dekat_t = t
            self._hijau_keluar_t = None
        elif hijau is None and self._hijau_dekat_t is not None and self._hijau_keluar_t is None:
            if (t - self._hijau_dekat_t) <= jendela:
                self._hijau_keluar_t = t

        if merah is not None and merah.y2_ratio >= y_batas:
            self._merah_dekat_t = t
            self._merah_keluar_t = None
        elif merah is None and self._merah_dekat_t is not None and self._merah_keluar_t is None:
            if (t - self._merah_dekat_t) <= jendela:
                self._merah_keluar_t = t

    def _proses_gerbang_terlihat(self, gate: Gate, t: float) -> None:
        """Kunci pasangan ID gerbang dan arming jika gerbang sudah dekat & lebar."""
        if gate.hijau.track_id is not None and gate.merah.track_id is not None:
            pair_now = (gate.hijau.track_id, gate.merah.track_id)
            if self._locked_pair is None:
                self._locked_pair = pair_now
                self._locked_last_seen_t = t
            elif pair_now == self._locked_pair:
                self._locked_last_seen_t = t

        sisi_dekat = gate.hijau.y2_ratio >= self.cfg.y_batas or gate.merah.y2_ratio >= self.cfg.y_batas
        if sisi_dekat and gate.lebar_ratio >= self.cfg.lebar_dekat:
            self._armed = True
            if gate.area_ratio > self._peak_area:
                self._peak_area = gate.area_ratio

    def _lepas_kunci_kedaluwarsa(self, t: float) -> None:
        """Saat belum armed, lepas kunci pasangan yang sudah tidak terlihat di tracker."""
        if (
            not self._armed
            and self._locked_pair is not None
            and self._locked_last_seen_t is not None
            and (t - self._locked_last_seen_t) > self.cfg.track_max_hilang
        ):
            self._locked_pair = None
            self._locked_last_seen_t = None

    def _arming_asinkron(self, hijau: Detection | None, merah: Detection | None) -> None:
        """Arming bila hijau dan merah sempat dekat bergantian dalam jendela waktu."""
        if (
            not self._armed
            and self._hijau_dekat_t is not None
            and self._merah_dekat_t is not None
            and abs(self._hijau_dekat_t - self._merah_dekat_t) <= self.cfg.jendela_lewat
        ):
            self._armed = True
            areas = [d.area_ratio for d in (hijau, merah) if d is not None]
            if areas:
                self._peak_area = max(self._peak_area, sum(areas) / len(areas))

    # ------------------------------------------- Tahap 2: trigger hitung

    def _trigger_a_gerbang_baru_jauh(self, gate: Gate | None, ada_bola_dekat: bool, t: float) -> bool:
        """A: gerbang baru yang jauh menggantikan gerbang lama secara konsisten."""
        cfg = self.cfg
        gerbang_baru_jauh = (
            gate is not None
            and self._peak_area > 0.0
            and gate.y2_max_ratio < cfg.y_batas * 0.90
            and gate.lebar_ratio < cfg.lebar_dekat * 0.90
            and gate.area_ratio < self._peak_area * (1.0 - cfg.area_drop_ratio)
        )
        if not gerbang_baru_jauh:
            self._area_drop_sejak = None
            return False
        lama_tanpa_dekat = (
            not ada_bola_dekat
            and self._dekat_terakhir_t is not None
            and (t - self._dekat_terakhir_t) >= cfg.debounce_hilang
        )
        if self._area_drop_sejak is None:
            self._area_drop_sejak = t
        return lama_tanpa_dekat or (t - self._area_drop_sejak) >= cfg.debounce_hilang

    def _trigger_b_id_berganti(self, gate: Gate | None, t: float) -> bool:
        """B: kedua ID pasangan berganti ke pasangan gerbang baru secara konsisten."""
        pasangan_id_baru = (
            gate is not None
            and self._locked_pair is not None
            and gate.hijau.track_id is not None
            and gate.merah.track_id is not None
            and gate.hijau.track_id != self._locked_pair[0]
            and gate.merah.track_id != self._locked_pair[1]
        )
        if not pasangan_id_baru:
            self._id_ganti_sejak = None
            return False
        if self._id_ganti_sejak is None:
            self._id_ganti_sejak = t
        return (t - self._id_ganti_sejak) >= self.cfg.debounce_hilang

    def _trigger_c_dua_sisi_keluar(self, gate: Gate | None, t: float) -> bool:
        """C: hijau dan merah keluar frame dalam jendela waktu yang sama + debounce."""
        cfg = self.cfg
        if (
            self._hijau_keluar_t is not None
            and self._merah_keluar_t is not None
            and abs(self._hijau_keluar_t - self._merah_keluar_t) <= cfg.jendela_lewat
            and (t - max(self._hijau_keluar_t, self._merah_keluar_t)) >= cfg.debounce_hilang
        ):
            return gate is None or (gate.hijau.y2_ratio < cfg.y_batas and gate.merah.y2_ratio < cfg.y_batas)
        return False

    def _trigger_d_semua_hilang(self, scene: Scene, ada_bola_dekat: bool, t: float) -> bool:
        """D: gerbang dan sisi dekat hilang terus-menerus >= debounce."""
        gate = scene.gate
        sisi_sisa = ada_bola_dekat or (
            scene.satu_buoy is not None
            and (self._hijau_keluar_t is not None or self._merah_keluar_t is not None)
        )
        if gate is None and not sisi_sisa:
            if self._hilang_sejak is None:
                self._hilang_sejak = t
                return False
            return (t - self._hilang_sejak) >= self.cfg.debounce_hilang

        self._hilang_sejak = None
        if gate is not None and gate.area_ratio > self._peak_area:
            self._peak_area = gate.area_ratio
        return False

    # ------------------------------------------------------------- Utama

    def update(self, scene: Scene, vehicle: VehicleState, t: float) -> bool:
        """Perbarui counter; mengembalikan `True` tepat saat gerbang bertambah +1."""
        hijau, merah = self._ekstrak_sisi(scene)
        gate = scene.gate

        # Tahap 1: catat sisi, kunci pasangan, dan arming
        if not self._armed:
            self._lupakan_sisi_lama(t)
        self._catat_sisi(hijau, merah, t)
        if gate is not None:
            self._proses_gerbang_terlihat(gate, t)
        self._lepas_kunci_kedaluwarsa(t)
        self._arming_asinkron(hijau, merah)

        if not self._armed:
            return False

        # Tahap 2: cek trigger A -> D secara berurutan (trigger pertama yang terpenuhi menang)
        batas_dekat = self.cfg.y_batas * 0.85
        ada_bola_dekat = (
            (hijau is not None and hijau.y2_ratio >= batas_dekat)
            or (merah is not None and merah.y2_ratio >= batas_dekat)
        )
        if ada_bola_dekat:
            self._dekat_terakhir_t = t

        if self._trigger_a_gerbang_baru_jauh(gate, ada_bola_dekat, t):
            return self._catat_lewat(vehicle, t)
        if self._trigger_b_id_berganti(gate, t):
            return self._catat_lewat(vehicle, t)
        if self._trigger_c_dua_sisi_keluar(gate, t):
            return self._catat_lewat(vehicle, t)
        if self._trigger_d_semua_hilang(scene, ada_bola_dekat, t):
            return self._catat_lewat(vehicle, t)
        return False
