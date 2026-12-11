"""State machine misi otonom kapal (OOP murni, tanpa I/O kamera/MAVLink).

Urutan misi:
  1. River        : lewati 3 gerbang zig-zag (hijau di kiri, merah di kanan).
  2. Hitam & Belok: lewati bola hitam di sebelah kiri kapal -> belok kiri 70-120 deg.
  3. Foto Kuning  : foto box kuning (otomatis saat belok jika jelas, atau arahkan ke tengah).
  4. Tabrak Biru  : luruskan ke bola biru -> dekati & tabrak -> SELESAI.

Semua smoothing dan debouncing pada modul ini bersifat adaptif terhadap `dt` (detik),
sehingga perilaku kemudi kapal tetap konsisten baik di 12 FPS, 20 FPS, maupun 30+ FPS.
"""

from __future__ import annotations

import math

from .config import Config
from .models import Command, Detection, MissionStatus, Scene, State, VehicleState
from .tracker import GateCounter


def selisih_heading(target: float, sekarang: float) -> float:
    """Selisih sudut kompas pada rentang [-180, +180). Positif berarti target di kanan."""
    return (target - sekarang + 180.0) % 360.0 - 180.0


class MissionController:
    """Pengendali state machine misi lengkap dengan filter kemudi adaptif FPS."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.gate_counter = GateCounter(cfg)

        self._state = State.CARI_GERBANG
        self._waktu_masuk_state: float | None = None
        self._prev_step_t: float | None = None
        self._catatan = "Mencari gerbang"

        # Filter EMA error_x (adaptif dt) untuk meredam getaran bounding box webcam
        self._smooth_err_x: float | None = None

        # Memori Fase 1 (River / Gerbang)
        self._gate_last_seen_t: float | None = None
        self._last_gate_err = 0.0
        self._waktu_lewat_gerbang = -math.inf
        self._hitam_konsisten = 0
        self._hitam_konsisten_sejak: float | None = None
        self._keluar_akhir_sejak: float | None = None
        self._heading_keluar_akhir = 0.0

        # Memori Fase 2 (Bola Hitam & Belok Kiri)
        self._hitam_dekat = False
        self._hitam_last_x = 0.0
        self._hitam_hilang_t: float | None = None
        self._heading_prev_belok = 0.0
        self._akumulasi_belok_kiri = 0.0
        self._heading_jalur_biru = 0.0

        # Memori Fase 3 (Foto Box Kuning)
        self._stabil_kuning = 0
        self._stabil_kuning_sejak: float | None = None
        self._percobaan_foto = 0
        self._foto_tersimpan = False
        self._kuning_pernah_lihat = False
        self._kuning_hilang_sejak: float | None = None
        self._kuning_last_err = 0.0
        self._heading_prev_kuning = 0.0
        self._akumulasi_cari_kuning = 0.0

        # Memori Fase 4 (Bola Biru)
        self._biru_last_seen_t: float | None = None
        self._biru_last_err = 0.0
        self._heading_tabrak = 0.0
        self._waktu_mulai_tabrak = 0.0

    # ------------------------------------------------------------ Properti

    @property
    def state(self) -> State:
        return self._state

    @property
    def locked_pair(self) -> tuple[int, int] | None:
        return self.gate_counter.locked_pair

    @property
    def passed_ids(self) -> set[tuple[str, int]]:
        return self.gate_counter.passed_ids

    @property
    def gate_armed(self) -> bool:
        return self.gate_counter.armed

    def konfirmasi_foto(self, berhasil: bool) -> None:
        """Dipanggil runner setelah frame foto kuning berhasil disimpan ke disk."""
        if berhasil:
            self._foto_tersimpan = True
            self._catatan = "Foto kuning tersimpan"

    # --------------------------------------------------------- Helper Umum

    def _pindah(self, baru: State, t: float, catatan: str) -> None:
        self._state = baru
        self._waktu_masuk_state = t
        self._smooth_err_x = None
        self._catatan = catatan

    def _haluskan_error(self, raw_err: float, dt: float) -> float:
        """EMA adaptif-dt + deadzone agar respons kemudi sama di 12 FPS maupun 30+ FPS."""
        ema_ref = max(0.0, min(1.0, self.cfg.ema_steering))
        dt_aman = max(0.005, min(dt, 0.5))
        alpha = 1.0 - (1.0 - ema_ref) ** (dt_aman * max(self.cfg.ema_ref_hz, 1.0))

        if self._smooth_err_x is None:
            self._smooth_err_x = raw_err
        else:
            self._smooth_err_x = alpha * raw_err + (1.0 - alpha) * self._smooth_err_x

        if abs(self._smooth_err_x) < self.cfg.deadzone_error_x:
            return 0.0
        return self._smooth_err_x

    def _cmd(
        self,
        t: float,
        maju: float,
        belok: float,
        alasan: str,
        ambil_foto: bool = False,
    ) -> Command:
        """Bangun Command dengan pembatasan aman kecepatan maju dan kecepatan belok."""
        m = max(-self.cfg.batas_kecepatan, min(self.cfg.batas_kecepatan, float(maju)))
        b = max(-self.cfg.batas_belok, min(self.cfg.batas_belok, float(belok)))
        return Command(t=float(t), maju=m, belok=b, alasan=alasan, ambil_foto=ambil_foto)

    def _arah_scan(self, t: float, basis: float = 0.0) -> float:
        """Pola sapuan kiri–kanan bergantian tiap 2,5 detik saat target belum terlihat."""
        arah_awal = -1.0 if basis < 0.0 else 1.0
        if self._waktu_masuk_state is None:
            return arah_awal
        return arah_awal if (int((t - self._waktu_masuk_state) / 2.5) % 2 == 0) else -arah_awal

    # ------------------------------------------------------------ Loop Utama

    def step(self, scene: Scene, vehicle: VehicleState, t: float) -> tuple[Command, MissionStatus]:
        """Hitung perintah gerak satu iterasi berdasarkan `Scene` dan `VehicleState`."""
        dt = (1.0 / max(self.cfg.ema_ref_hz, 1.0)) if self._prev_step_t is None else max(0.0, t - self._prev_step_t)
        self._prev_step_t = t

        if self._waktu_masuk_state is None:
            self._waktu_masuk_state = t
        if self._gate_last_seen_t is None:
            self._gate_last_seen_t = t
        if self._biru_last_seen_t is None:
            self._biru_last_seen_t = t

        st = self._state
        if st in (State.CARI_GERBANG, State.LEWATI_GERBANG):
            cmd = self._fase_gerbang(scene, vehicle, t, dt)
        elif st == State.CARI_HITAM:
            cmd = self._fase_cari_hitam(scene, t, dt)
        elif st == State.LEWATI_HITAM:
            cmd = self._fase_lewati_hitam(scene, vehicle, t, dt)
        elif st == State.BELOK_KIRI:
            cmd = self._fase_belok_kiri(scene, vehicle, t, dt)
        elif st == State.ARAHKAN_KUNING:
            cmd = self._fase_arahkan_kuning(scene, vehicle, t)
        elif st == State.FOTO_KUNING:
            cmd = self._fase_foto_kuning(t)
        elif st == State.KEMBALI_KE_BIRU:
            cmd = self._fase_kembali_ke_biru(scene, vehicle, t, dt)
        elif st == State.CARI_BIRU:
            cmd = self._fase_cari_biru(scene, vehicle, t, dt)
        elif st == State.DEKATI_BIRU:
            cmd = self._fase_dekati_biru(scene, vehicle, t, dt)
        elif st == State.TABRAK_BIRU:
            cmd = self._fase_tabrak_biru(scene, vehicle, t)
        else:
            cmd = self._cmd(t, 0.0, 0.0, f"Selesai ({st.value})")

        status = MissionStatus(
            state=self._state,
            gerbang_dilewati=self.gate_counter.count,
            catatan=self._catatan,
            foto_tersimpan=self._foto_tersimpan,
        )
        return cmd, status

    # ------------------------------------------------------------ 1. Fase River

    def _selesai_satu_gerbang(self, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        self._waktu_lewat_gerbang = t
        if self.gate_counter.count >= cfg.n_gerbang:
            if cfg.river_only:
                self._keluar_akhir_sejak = t
                self._heading_keluar_akhir = vehicle.heading
                self._catatan = f"Dorong tuntas keluar gerbang {cfg.n_gerbang}/{cfg.n_gerbang}"
                return self._cmd(t, cfg.laju_gerbang * 0.95, 0.0, self._catatan)
            self._pindah(State.CARI_HITAM, t, "3 gerbang lewat, cari bola hitam")
            return self._cmd(t, cfg.laju_hitam * 0.6, 0.0, self._catatan)
        self._pindah(State.CARI_GERBANG, t, f"Gerbang {self.gate_counter.count}/{cfg.n_gerbang} lewat")
        return self._cmd(t, cfg.laju_gerbang * 0.6, 0.0, self._catatan)

    def _cek_fallback_gerbang_terakhir(self, scene: Scene, t: float) -> Command | None:
        """Fallback gerbang ke-3 bila bola hitam muncul konsisten setelah gerbang lama hilang."""
        cfg = self.cfg
        if cfg.river_only or self.gate_counter.count < (cfg.n_gerbang - 1):
            self._hitam_konsisten = 0
            self._hitam_konsisten_sejak = None
            return None

        if scene.hitam is not None:
            if self._hitam_konsisten == 0:
                self._hitam_konsisten_sejak = t
            self._hitam_konsisten += 1
        else:
            self._hitam_konsisten = 0
            self._hitam_konsisten_sejak = None
            return None

        durasi_hitam = 0.0 if self._hitam_konsisten_sejak is None else (t - self._hitam_konsisten_sejak)
        gate_lama_hilang = (t - (self._gate_last_seen_t or t)) >= cfg.timeout_hilang
        cukup_konsisten = (
            self._hitam_konsisten >= cfg.fallback_hitam_frames
            and durasi_hitam >= cfg.durasi_fallback_hitam
        )
        if gate_lama_hilang and cukup_konsisten:
            self.gate_counter.paksa_selesai(cfg.n_gerbang)
            self._hitam_dekat = scene.hitam.y2_ratio >= cfg.y_batas_hitam
            self._hitam_last_x = scene.hitam.error_x
            self._hitam_hilang_t = None
            self._pindah(State.LEWATI_HITAM, t, "Fallback gerbang terakhir -> lewati hitam")
            return self._cmd(t, cfg.laju_hitam * 0.6, 0.0, self._catatan)
        return None

    def _kendali_satu_buoy(self, buoy: Detection, t: float) -> Command:
        """Kendali aman saat hanya 1 bola gerbang terlihat: hindari tabrak haluan & cari pasangan."""
        cfg = self.cfg
        is_buoy_kiri = (buoy.kelas == "hijau") if cfg.gerbang_hijau_kiri else (buoy.kelas == "merah")
        target_x = -0.48 if is_buoy_kiri else 0.48
        arah_cari = 1.0 if is_buoy_kiri else -1.0
        self._last_gate_err = arah_cari * 0.4

        mengancam_haluan = (
            (is_buoy_kiri and buoy.error_x > -0.32)
            or (not is_buoy_kiri and buoy.error_x < 0.32)
            or buoy.y2_ratio >= 0.62
        )
        if mengancam_haluan:
            err = buoy.error_x - target_x
            belok = cfg.kp_belok * err
            if (is_buoy_kiri and buoy.error_x > -0.32 and belok < 0.0) or (
                not is_buoy_kiri and buoy.error_x < 0.32 and belok > 0.0
            ):
                belok = arah_cari * cfg.belok_nudge
            maju = cfg.laju_nudge * max(0.45, 1.0 - 0.6 * abs(err))
            return self._cmd(t, maju, belok, f"Hindari & cari pasangan {buoy.kelas}")

        return self._cmd(t, cfg.laju_nudge, arah_cari * cfg.belok_nudge * 0.75, f"Nudge cari pasangan {buoy.kelas}")

    def _fase_gerbang(self, scene: Scene, vehicle: VehicleState, t: float, dt: float) -> Command:
        cfg = self.cfg
        if self._keluar_akhir_sejak is not None:
            if (t - self._keluar_akhir_sejak) >= 2.8:
                self._keluar_akhir_sejak = None
                self._pindah(State.SELESAI, t, f"River selesai ({cfg.n_gerbang}/{cfg.n_gerbang})")
                return self._cmd(t, 0.0, 0.0, self._catatan)
            err_h = selisih_heading(self._heading_keluar_akhir, vehicle.heading)
            return self._cmd(t, cfg.laju_gerbang * 0.95, cfg.kp_heading * err_h, "Dorong keluar gerbang akhir")

        counted = self.gate_counter.update(scene, vehicle, t)

        if scene.gate is not None:
            self._hitam_konsisten = 0
            self._hitam_konsisten_sejak = None
            self._gate_last_seen_t = t
            if self._state != State.LEWATI_GERBANG:
                self._pindah(State.LEWATI_GERBANG, t, "Mengikuti gerbang")

            if counted:
                return self._selesai_satu_gerbang(vehicle, t)

            # Abaikan pasangan silang saat sedang tepat di mulut gerbang (armed)
            dy_g = abs(scene.gate.hijau.y2_ratio - scene.gate.merah.y2_ratio)
            min_y2 = min(scene.gate.hijau.y2_ratio, scene.gate.merah.y2_ratio)
            if self.gate_counter.armed and scene.gate.y2_max_ratio >= cfg.y_batas and min_y2 < 0.58 and dy_g >= 0.18:
                return self._cmd(t, cfg.laju_gerbang * 0.7, 0.0, "Tahan lurus di mulut gerbang")

            err = self._haluskan_error(scene.gate.error_x, dt)
            self._last_gate_err = err
            belok = cfg.kp_belok * err
            maju = cfg.laju_gerbang * max(cfg.faktor_min, 1.0 - abs(err))

            # Haluskan belokan pasca-gerbang bila bola sisa masih dekat di pinggir frame
            sisa_dekat = any(
                d.kelas in ("hijau", "merah") and d.y2_ratio >= 0.85 and abs(d.error_x) >= 0.60
                for d in scene.deteksi
            )
            if sisa_dekat and (t - self._waktu_lewat_gerbang) <= 0.8:
                belok = max(-10.0, min(10.0, belok))
                maju = max(maju, cfg.laju_gerbang * 0.6)

            return self._cmd(t, maju, belok, f"Gerbang err={err:+.2f}")

        if counted:
            self._hitam_konsisten = 0
            self._hitam_konsisten_sejak = None
            return self._selesai_satu_gerbang(vehicle, t)

        cmd_fallback = self._cek_fallback_gerbang_terakhir(scene, t)
        if cmd_fallback is not None:
            return cmd_fallback

        # Terlihat 1 bola gerbang saja -> hindari haluan & nudge ke arah sisi pasangannya
        if scene.satu_buoy is not None:
            self._gate_last_seen_t = t
            if self.gate_counter.armed:
                return self._cmd(t, cfg.laju_gerbang * 0.7, 0.0, "Melintasi gerbang, tahan lurus")
            return self._kendali_satu_buoy(scene.satu_buoy, t)

        # Gerbang hilang sementara -> tahan arah sebentar sebelum masuk mode scan
        if self._state == State.LEWATI_GERBANG:
            if (t - (self._gate_last_seen_t or t)) <= cfg.timeout_hilang:
                return self._cmd(t, cfg.laju_gerbang * 0.5, cfg.kp_belok * self._last_gate_err * 0.5, "Tahan arah gerbang")
            self._pindah(State.CARI_GERBANG, t, "Gerbang hilang, scan ulang")

        if (t - (self._waktu_masuk_state or t)) >= cfg.timeout_cari:
            self._pindah(State.FAILSAFE_BERHENTI, t, "Timeout cari gerbang")
            return self._cmd(t, 0.0, 0.0, self._catatan)

        arah = self._arah_scan(t, self._last_gate_err)
        return self._cmd(t, cfg.laju_maju_scan, arah * cfg.laju_scan, "Scan gerbang")

    # ---------------------------------------------------- 2. Fase Hitam & Belok

    def _kendali_hitam(self, hitam: Detection, t: float, dt: float) -> Command:
        cfg = self.cfg
        err = self._haluskan_error(hitam.error_x - cfg.target_x_hitam, dt)
        maju = cfg.laju_hitam * max(cfg.faktor_min, 1.0 - 0.5 * abs(err))
        return self._cmd(t, maju, cfg.kp_hitam * err, "Jaga hitam di kiri")

    def _fase_cari_hitam(self, scene: Scene, t: float, dt: float) -> Command:
        cfg = self.cfg
        if scene.hitam is not None:
            self._hitam_dekat = scene.hitam.y2_ratio >= cfg.y_batas_hitam
            self._hitam_last_x = scene.hitam.error_x
            self._hitam_hilang_t = None
            self._pindah(State.LEWATI_HITAM, t, "Bola hitam terlihat")
            return self._kendali_hitam(scene.hitam, t, dt)

        if (t - (self._waktu_masuk_state or t)) >= cfg.timeout_cari_hitam:
            self._pindah(State.FAILSAFE_BERHENTI, t, "Timeout cari hitam")
            return self._cmd(t, 0.0, 0.0, self._catatan)

        return self._cmd(t, cfg.laju_hitam * 0.5, self._arah_scan(t, -0.5) * cfg.laju_scan * 0.5, "Cari hitam")

    def _fase_lewati_hitam(self, scene: Scene, vehicle: VehicleState, t: float, dt: float) -> Command:
        cfg = self.cfg
        if scene.hitam is not None:
            self._hitam_last_x = scene.hitam.error_x
            self._hitam_hilang_t = None
            if scene.hitam.y2_ratio >= cfg.y_batas_hitam:
                self._hitam_dekat = True
            return self._kendali_hitam(scene.hitam, t, dt)

        # Jika bola hitam sudah dekat di kiri lalu keluar frame, maju sebentar lalu belok kiri
        if self._hitam_dekat and self._hitam_last_x <= 0.0:
            if self._hitam_hilang_t is None:
                self._hitam_hilang_t = t
            if (t - self._hitam_hilang_t) >= cfg.jeda_aman_hitam:
                self._heading_prev_belok = vehicle.heading
                self._akumulasi_belok_kiri = 0.0
                self._foto_tersimpan = False
                self._pindah(State.BELOK_KIRI, t, "Hitam lewat, mulai belok kiri")
                return self._cmd(t, cfg.laju_saat_belok, -cfg.laju_belok_kiri, self._catatan)
            return self._cmd(t, cfg.laju_hitam * 0.7, 0.0, "Maju lurus agar buritan aman")

        belok = cfg.kp_hitam * (self._hitam_last_x - cfg.target_x_hitam) * 0.4
        return self._cmd(t, cfg.laju_hitam * 0.6, belok, "Hitam hilang sementara")

    def _fase_belok_kiri(self, scene: Scene, vehicle: VehicleState, t: float, dt: float) -> Command:
        cfg = self.cfg
        self._akumulasi_belok_kiri += -selisih_heading(vehicle.heading, self._heading_prev_belok)
        self._heading_prev_belok = vehicle.heading

        # Kesempatan auto-foto box kuning jika terlihat jelas saat berbelok
        ambil_foto = (
            not self._foto_tersimpan
            and scene.kuning is not None
            and scene.kuning.conf >= cfg.conf_foto
            and scene.kuning.area_ratio >= cfg.area_foto
            and abs(scene.kuning.error_x) <= 0.30
        )

        biru_tengah = scene.biru is not None and abs(scene.biru.error_x) <= cfg.ambang_biru_tengah_belok
        biru_dekat = biru_tengah and (
            scene.biru.y2_ratio >= 0.65 or scene.biru.area_ratio >= cfg.ambang_dekat_biru * 0.5
        )
        selesai_belok = (
            (self._akumulasi_belok_kiri >= cfg.sudut_belok_min and biru_tengah)
            or (self._akumulasi_belok_kiri >= 25.0 and biru_dekat)
            or self._akumulasi_belok_kiri >= cfg.sudut_belok_maks
        )

        if selesai_belok:
            self._heading_jalur_biru = vehicle.heading
            if self._foto_tersimpan:
                if scene.biru is not None:
                    self._biru_last_seen_t = t
                    self._biru_last_err = scene.biru.error_x
                    self._pindah(State.DEKATI_BIRU, t, "Belok selesai, dekati biru")
                    return self._kendali_biru(scene.biru, t, dt)
                self._pindah(State.CARI_BIRU, t, "Belok selesai, cari biru")
                return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)

            self._stabil_kuning = 0
            self._stabil_kuning_sejak = None
            self._percobaan_foto = 0
            self._kuning_pernah_lihat = False
            self._kuning_hilang_sejak = None
            self._kuning_last_err = 0.0
            self._heading_prev_kuning = vehicle.heading
            self._akumulasi_cari_kuning = 0.0
            self._pindah(State.ARAHKAN_KUNING, t, "Arahkan ke box kuning")
            maju = cfg.laju_maju_arahkan_kuning if cfg.mode_foto == "tengah" else cfg.laju_dekat
            return self._cmd(t, maju, 0.0, self._catatan, ambil_foto=ambil_foto)

        return self._cmd(t, cfg.laju_saat_belok, -cfg.laju_belok_kiri, "Belok kiri", ambil_foto=ambil_foto)

    # ------------------------------------------------------- 3. Fase Foto Kuning

    def _fase_arahkan_kuning(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        # Jika foto otomatis tepat di akhir BELOK_KIRI sudah tersimpan, langsung lanjut ke biru
        if self._foto_tersimpan:
            self._pindah(State.KEMBALI_KE_BIRU, t, "Foto kuning sudah tersimpan, lanjut ke biru")
            return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)

        durasi = t - (self._waktu_masuk_state or t)

        if cfg.mode_foto == "sambil_jalan":
            if scene.kuning is not None and scene.kuning.conf >= cfg.conf_foto and scene.kuning.area_ratio >= cfg.area_foto:
                self._pindah(State.KEMBALI_KE_BIRU, t, "Foto kuning sambil jalan")
                return self._cmd(t, cfg.laju_dekat, 0.0, self._catatan, ambil_foto=True)
            if durasi >= cfg.timeout_kuning:
                self._pindah(State.KEMBALI_KE_BIRU, t, "Timeout kuning, lanjut ke biru")
                return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)
            err_h = selisih_heading(self._heading_jalur_biru, vehicle.heading)
            return self._cmd(t, cfg.laju_dekat, cfg.kp_heading * err_h, "Menunggu kuning")

        self._akumulasi_cari_kuning += selisih_heading(vehicle.heading, self._heading_prev_kuning)
        self._heading_prev_kuning = vehicle.heading

        if durasi >= cfg.timeout_kuning:
            self._pindah(State.KEMBALI_KE_BIRU, t, "Timeout cari kuning, lanjut ke biru")
            return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)

        if scene.kuning is None:
            self._stabil_kuning = 0
            self._stabil_kuning_sejak = None
            if self._kuning_pernah_lihat:
                if self._kuning_hilang_sejak is None:
                    self._kuning_hilang_sejak = t
                if (t - self._kuning_hilang_sejak) < cfg.durasi_tahan_kuning:
                    return self._cmd(
                        t,
                        cfg.laju_maju_arahkan_kuning,
                        cfg.kp_kuning * self._kuning_last_err * 0.5,
                        "Tahan arah kuning",
                    )
            if self._akumulasi_cari_kuning >= cfg.sudut_cari_kuning_maks:
                self._pindah(State.KEMBALI_KE_BIRU, t, "Batas sudut cari kuning, lanjut ke biru")
                return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)
            return self._cmd(t, cfg.laju_maju_arahkan_kuning, cfg.laju_cari_kuning, "Putar kanan cari kuning")

        self._kuning_pernah_lihat = True
        self._kuning_hilang_sejak = None
        self._kuning_last_err = scene.kuning.error_x

        if abs(scene.kuning.error_x) <= cfg.tol_tengah:
            if self._stabil_kuning == 0:
                self._stabil_kuning_sejak = t
            self._stabil_kuning += 1
            durasi_stabil = 0.0 if self._stabil_kuning_sejak is None else (t - self._stabil_kuning_sejak)
            if self._stabil_kuning >= cfg.n_stabil and durasi_stabil >= cfg.durasi_stabil_kuning:
                self._percobaan_foto = 0
                self._pindah(State.FOTO_KUNING, t, "Kuning di tengah, foto")
                return self._cmd(t, 0.0, 0.0, self._catatan, ambil_foto=True)
        else:
            self._stabil_kuning = 0
            self._stabil_kuning_sejak = None

        return self._cmd(t, cfg.laju_maju_arahkan_kuning, cfg.kp_kuning * scene.kuning.error_x, "Arahkan kuning")

    def _fase_foto_kuning(self, t: float) -> Command:
        if self._foto_tersimpan or self._percobaan_foto >= self.cfg.maks_percobaan_foto:
            self._pindah(State.KEMBALI_KE_BIRU, t, "Lanjut ke jalur biru")
            return self._cmd(t, self.cfg.laju_kembali_biru, 0.0, self._catatan)
        self._percobaan_foto += 1
        return self._cmd(t, 0.0, 0.0, "Menyimpan foto kuning", ambil_foto=True)

    # ------------------------------------------------------- 4. Fase Tabrak Biru

    def _kendali_biru(self, biru: Detection, t: float, dt: float) -> Command:
        cfg = self.cfg
        err = self._haluskan_error(biru.error_x, dt)
        maju = cfg.laju_dekat * max(cfg.faktor_min, 1.0 - abs(err))
        return self._cmd(t, maju, cfg.kp_belok * err, "Dekati bola biru")

    def _fase_kembali_ke_biru(self, scene: Scene, vehicle: VehicleState, t: float, dt: float) -> Command:
        cfg = self.cfg
        if scene.biru is not None:
            self._biru_last_seen_t = t
            self._biru_last_err = scene.biru.error_x
            self._pindah(State.DEKATI_BIRU, t, "Bola biru terlihat")
            return self._kendali_biru(scene.biru, t, dt)

        err_h = selisih_heading(self._heading_jalur_biru, vehicle.heading)
        if abs(err_h) <= cfg.tol_heading_biru:
            self._pindah(State.CARI_BIRU, t, "Heading kembali, cari biru")
            return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)
        return self._cmd(t, cfg.laju_kembali_biru, cfg.kp_heading * err_h, "Kembali ke heading biru")

    def _fase_cari_biru(self, scene: Scene, vehicle: VehicleState, t: float, dt: float) -> Command:
        cfg = self.cfg
        if scene.biru is not None:
            self._biru_last_seen_t = t
            self._biru_last_err = scene.biru.error_x
            self._pindah(State.DEKATI_BIRU, t, "Bola biru ditemukan")
            return self._kendali_biru(scene.biru, t, dt)

        if (t - (self._waktu_masuk_state or t)) >= cfg.timeout_biru:
            self._pindah(State.FAILSAFE_BERHENTI, t, "Timeout cari biru")
            return self._cmd(t, 0.0, 0.0, self._catatan)

        arah = self._arah_scan(t, selisih_heading(self._heading_jalur_biru, vehicle.heading))
        return self._cmd(t, cfg.laju_kembali_biru, arah * cfg.laju_scan * 0.6, "Scan bola biru")

    def _fase_dekati_biru(self, scene: Scene, vehicle: VehicleState, t: float, dt: float) -> Command:
        cfg = self.cfg
        if scene.biru is not None:
            self._biru_last_seen_t = t
            self._biru_last_err = scene.biru.error_x
            siap_tabrak = (
                (scene.biru.area_ratio >= cfg.ambang_dekat_biru or scene.biru.y2_ratio >= cfg.y_batas_biru)
                and abs(scene.biru.error_x) <= cfg.ambang_lurus
            )
            if siap_tabrak:
                self._heading_tabrak = vehicle.heading
                self._waktu_mulai_tabrak = t
                self._pindah(State.TABRAK_BIRU, t, "Dorong tabrak bola biru")
                return self._cmd(t, cfg.laju_tabrak, cfg.kp_belok * scene.biru.error_x, self._catatan)
            return self._kendali_biru(scene.biru, t, dt)

        if (t - (self._biru_last_seen_t or t)) > cfg.timeout_hilang:
            self._pindah(State.CARI_BIRU, t, "Biru hilang, cari ulang")
            return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)

        return self._cmd(t, cfg.laju_dekat * 0.6, cfg.kp_belok * self._biru_last_err * 0.5, "Tahan arah biru")

    def _fase_tabrak_biru(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        if (t - self._waktu_mulai_tabrak) >= cfg.durasi_tabrak:
            self._pindah(State.SELESAI, t, "Misi selesai")
            return self._cmd(t, 0.0, 0.0, self._catatan)

        if scene.biru is not None:
            self._heading_tabrak = vehicle.heading
            belok = cfg.kp_belok * scene.biru.error_x
        else:
            belok = cfg.kp_heading * selisih_heading(self._heading_tabrak, vehicle.heading)
        return self._cmd(t, cfg.laju_tabrak, belok, "Tabrak biru")
