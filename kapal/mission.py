"""State machine misi otonom kapal (murni logika: tanpa I/O kamera/MAVLink).

Urutan misi:
  1. 3 gerbang river (hijau kiri, merah kanan)
  2. Lewati bola hitam (posisi di kiri kapal) -> belok kiri
  3. Foto box kuning (otomatis saat terlihat jelas waktu belok, atau arahkan ke tengah)
  4. Kembali lurus -> dekati & tabrak bola biru -> SELESAI

Setiap frame, `MissionController.step(scene, vehicle, t)` dipanggil sekali dan
mengembalikan `Command` (maju m/s, belok deg/s) serta `MissionStatus`.
"""

from __future__ import annotations

from typing import Callable

from .config import Config
from .laju import PenyetaraFrame, alpha_setara, ambang_frame
from .models import Command, Detection, MissionStatus, Scene, State, VehicleState
from .tracker import GateCounter

# --- Ambang tambahan fase gerbang (hasil tuning lapangan) ---
# "Pasangan silang" di mulut gerbang: satu bola sudah dekat, bola lain masih jauh & beda tinggi.
_MULUT_MIN_Y2_MAKS = 0.58
_MULUT_BEDA_Y2_MIN = 0.18
# Bola sisa gerbang yang masih dekat di pinggir layar tepat setelah gerbang dilewati.
_SISA_Y2_MIN = 0.85
_SISA_ERROR_X_MIN = 0.60
_SISA_DURASI = 0.8        # detik setelah gerbang terlewati
_SISA_BELOK_MAKS = 10.0   # deg/s
# Arah scan dibalik setiap N detik (kiri <-> kanan).
_PERIODE_SCAN = 2.5

# --- Ambang tambahan fase belok kiri ---
_FOTO_BELOK_ERROR_X_MAKS = 0.30    # kuning harus dekat tengah untuk difoto sambil belok
_BIRU_DEKAT_Y2_MIN = 0.65
_BELOK_MIN_BIRU_DEKAT = 25.0       # derajat; boleh selesai belok lebih awal jika biru sudah dekat


def selisih_heading(target: float, sekarang: float) -> float:
    """Selisih sudut kompas pada rentang [-180, +180). Positif = target di kanan."""
    return (target - sekarang + 180.0) % 360.0 - 180.0


class MissionController:
    """Pengendali logika misi lengkap dengan smoothing steering untuk webcam buram."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.gate_counter = GateCounter(cfg)

        self._state = State.CARI_GERBANG
        self._waktu_masuk_state: float | None = None
        self._catatan = "Mencari gerbang"

        # Bobot frame terhadap hz_referensi (lihat kapal/laju.py)
        self._penyetara = PenyetaraFrame(cfg.hz_referensi)
        self._bobot = 1.0

        # Filter EMA error_x untuk meredam getaran bounding box dari webcam buram
        self._smooth_err_x: float | None = None

        # Memori fase gerbang
        self._gate_last_seen_t: float | None = None
        self._last_gate_err = 0.0
        self._waktu_lewat_gerbang = float("-inf")
        self._hitam_konsisten = 0.0      # frame berbobot

        # Memori fase hitam & belok kiri
        self._hitam_dekat = False
        self._hitam_last_x = 0.0
        self._hitam_hilang_t: float | None = None
        self._heading_prev_belok = 0.0
        self._akumulasi_belok_kiri = 0.0
        self._heading_jalur_biru = 0.0

        # Memori fase foto box kuning
        self._stabil_kuning = 0.0        # frame berbobot
        self._percobaan_foto = 0
        self._foto_tersimpan = False
        self._kuning_pernah_lihat = False
        self._kuning_hilang_frames = 0.0  # frame berbobot
        self._kuning_last_err = 0.0
        self._heading_prev_kuning = 0.0
        self._akumulasi_cari_kuning = 0.0

        # Memori fase bola biru
        self._biru_last_seen_t: float | None = None
        self._biru_last_err = 0.0
        self._heading_tabrak = 0.0
        self._waktu_mulai_tabrak = 0.0

        # Tabel state -> fungsi fase. State yang tidak ada di tabel = berhenti.
        self._fase: dict[State, Callable[[Scene, VehicleState, float], Command]] = {
            State.CARI_GERBANG: self._fase_gerbang,
            State.LEWATI_GERBANG: self._fase_gerbang,
            State.CARI_HITAM: self._fase_cari_hitam,
            State.LEWATI_HITAM: self._fase_lewati_hitam,
            State.BELOK_KIRI: self._fase_belok_kiri,
            State.ARAHKAN_KUNING: self._fase_arahkan_kuning,
            State.FOTO_KUNING: self._fase_foto_kuning,
            State.KEMBALI_KE_BIRU: self._fase_kembali_ke_biru,
            State.CARI_BIRU: self._fase_cari_biru,
            State.DEKATI_BIRU: self._fase_dekati_biru,
            State.TABRAK_BIRU: self._fase_tabrak_biru,
        }

    # ------------------------------------------------------------ API publik

    @property
    def state(self) -> State:
        return self._state

    @property
    def locked_pair(self) -> tuple[int, int] | None:
        return self.gate_counter.locked_pair

    @property
    def passed_ids(self) -> set[tuple[str, int]]:
        return self.gate_counter.passed_ids

    def konfirmasi_foto(self, berhasil: bool) -> None:
        """Dipanggil runner setelah mencoba menyimpan foto (Command.ambil_foto)."""
        if berhasil:
            self._foto_tersimpan = True
            self._catatan = "Foto kuning tersimpan"

    def step(self, scene: Scene, vehicle: VehicleState, t: float) -> tuple[Command, MissionStatus]:
        """Hitung perintah gerak satu iterasi berdasarkan Scene & VehicleState."""
        if self._waktu_masuk_state is None:
            self._waktu_masuk_state = t
        if self._gate_last_seen_t is None:
            self._gate_last_seen_t = t
        if self._biru_last_seen_t is None:
            self._biru_last_seen_t = t
        self._bobot = self._penyetara.update(t)

        fase = self._fase.get(self._state)
        if fase is not None:
            cmd = fase(scene, vehicle, t)
        else:
            cmd = self._cmd(t, 0.0, 0.0, f"Selesai ({self._state.value})")

        status = MissionStatus(
            state=self._state,
            gerbang_dilewati=self.gate_counter.count,
            catatan=self._catatan,
            foto_tersimpan=self._foto_tersimpan,
        )
        return cmd, status

    # ------------------------------------------------------------ Bantuan

    def _pindah(self, baru: State, t: float, catatan: str) -> None:
        self._state = baru
        self._waktu_masuk_state = t
        self._smooth_err_x = None
        self._catatan = catatan

    def _haluskan_error(self, raw_err: float) -> float:
        """EMA + deadzone ringan agar kapal tidak bergetar saat deteksi webcam ber-noise."""
        alpha = alpha_setara(self.cfg.ema_steering, self._bobot)
        if self._smooth_err_x is None:
            self._smooth_err_x = raw_err
        else:
            self._smooth_err_x = alpha * raw_err + (1.0 - alpha) * self._smooth_err_x
        if abs(self._smooth_err_x) < self.cfg.deadzone_error_x:
            return 0.0
        return self._smooth_err_x

    def _cmd(self, t: float, maju: float, belok: float, alasan: str, ambil_foto: bool = False) -> Command:
        """Bangun Command yang sudah dibatasi `batas_kecepatan` dan `batas_belok`."""
        m = max(-self.cfg.batas_kecepatan, min(self.cfg.batas_kecepatan, float(maju)))
        b = max(-self.cfg.batas_belok, min(self.cfg.batas_belok, float(belok)))
        return Command(t=float(t), maju=m, belok=b, alasan=alasan, ambil_foto=ambil_foto)

    def _arah_scan(self, t: float, basis: float = 0.0) -> float:
        """Arah scan +1 (kanan) / -1 (kiri), mulai searah `basis`, dibalik tiap _PERIODE_SCAN."""
        arah_awal = -1.0 if basis < 0.0 else 1.0
        if self._waktu_masuk_state is None:
            return arah_awal
        periode_ke = int((t - self._waktu_masuk_state) / _PERIODE_SCAN)
        return arah_awal if periode_ke % 2 == 0 else -arah_awal

    # ------------------------------------------------------------ 1. Fase River

    def _selesai_satu_gerbang(self, t: float) -> Command:
        cfg = self.cfg
        self._waktu_lewat_gerbang = t
        if self.gate_counter.count >= cfg.n_gerbang:
            if cfg.river_only:
                self._pindah(State.SELESAI, t, f"River selesai ({cfg.n_gerbang}/{cfg.n_gerbang})")
                return self._cmd(t, 0.0, 0.0, self._catatan)
            self._pindah(State.CARI_HITAM, t, "3 gerbang lewat, cari bola hitam")
            return self._cmd(t, cfg.laju_hitam * 0.6, 0.0, self._catatan)
        self._pindah(State.CARI_GERBANG, t, f"Gerbang {self.gate_counter.count}/{cfg.n_gerbang} lewat")
        return self._cmd(t, cfg.laju_gerbang * 0.6, 0.0, self._catatan)

    def _ikuti_gerbang(self, scene: Scene, t: float) -> Command:
        """Kemudikan ke tengah gerbang yang terlihat."""
        cfg = self.cfg
        gate = scene.gate
        assert gate is not None

        # Abaikan pasangan silang saat sedang di mulut gerbang (armed): tahan lurus.
        dy_g = abs(gate.hijau.y2_ratio - gate.merah.y2_ratio)
        min_y2 = min(gate.hijau.y2_ratio, gate.merah.y2_ratio)
        if (
            self.gate_counter.armed
            and gate.y2_max_ratio >= cfg.y_batas
            and min_y2 < _MULUT_MIN_Y2_MAKS
            and dy_g >= _MULUT_BEDA_Y2_MIN
        ):
            return self._cmd(t, cfg.laju_gerbang * 0.7, 0.0, "Tahan lurus di mulut gerbang")

        err = self._haluskan_error(gate.error_x)
        self._last_gate_err = err
        belok = cfg.kp_belok * err
        maju = cfg.laju_gerbang * max(cfg.faktor_min, 1.0 - abs(err))

        # Haluskan belokan pasca-gerbang bila bola sisa masih dekat di pinggir layar.
        sisa_dekat = any(
            d.kelas in ("hijau", "merah") and d.y2_ratio >= _SISA_Y2_MIN and abs(d.error_x) >= _SISA_ERROR_X_MIN
            for d in scene.deteksi
        )
        if sisa_dekat and (t - self._waktu_lewat_gerbang) <= _SISA_DURASI:
            belok = max(-_SISA_BELOK_MAKS, min(_SISA_BELOK_MAKS, belok))
            maju = max(maju, cfg.laju_gerbang * 0.6)

        return self._cmd(t, maju, belok, f"Gerbang err={err:+.2f}")

    def _fase_gerbang(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        counted = self.gate_counter.update(scene, vehicle, t)

        # a) Gerbang lengkap terlihat
        if scene.gate is not None:
            self._hitam_konsisten = 0.0
            self._gate_last_seen_t = t
            if self._state != State.LEWATI_GERBANG:
                self._pindah(State.LEWATI_GERBANG, t, "Mengikuti gerbang")
            if counted:
                return self._selesai_satu_gerbang(t)
            return self._ikuti_gerbang(scene, t)

        if counted:
            self._hitam_konsisten = 0.0
            return self._selesai_satu_gerbang(t)

        # b) Fallback gerbang terakhir: bola hitam muncul konsisten setelah gerbang hilang
        if not cfg.river_only and self.gate_counter.count >= (cfg.n_gerbang - 1):
            self._hitam_konsisten = self._hitam_konsisten + self._bobot if scene.hitam is not None else 0.0
            if (
                (t - self._gate_last_seen_t) >= cfg.timeout_hilang
                and self._hitam_konsisten >= ambang_frame(cfg.fallback_hitam_frames)
            ):
                self.gate_counter.paksa_selesai(cfg.n_gerbang)
                self._hitam_dekat = scene.hitam.y2_ratio >= cfg.y_batas_hitam if scene.hitam else False
                self._hitam_last_x = scene.hitam.error_x if scene.hitam else 0.0
                self._hitam_hilang_t = None
                self._pindah(State.LEWATI_HITAM, t, "Fallback gerbang terakhir -> lewati hitam")
                return self._cmd(t, cfg.laju_hitam * 0.6, 0.0, self._catatan)
        else:
            self._hitam_konsisten = 0.0

        # c) Hanya 1 bola gerbang terlihat: dorong pelan ke arah pasangannya
        if scene.satu_buoy is not None:
            buoy = scene.satu_buoy
            self._gate_last_seen_t = t
            if self.gate_counter.armed:
                return self._cmd(t, cfg.laju_gerbang * 0.7, 0.0, "Melintasi gerbang, tahan lurus")
            lihat_hijau = buoy.kelas == "hijau"
            # Hijau di kiri -> pasangannya (merah) di kanan -> belok kanan, dan sebaliknya.
            pasangan_di_kanan = lihat_hijau if cfg.gerbang_hijau_kiri else not lihat_hijau
            arah = 1.0 if pasangan_di_kanan else -1.0
            self._last_gate_err = arah * 0.4
            return self._cmd(t, cfg.laju_nudge, arah * cfg.belok_nudge, f"Nudge cari pasangan {buoy.kelas}")

        # d) Gerbang hilang sementara: tahan arah terakhir, lalu scan ulang
        if self._state == State.LEWATI_GERBANG:
            if (t - self._gate_last_seen_t) <= cfg.timeout_hilang:
                return self._cmd(
                    t, cfg.laju_gerbang * 0.5, cfg.kp_belok * self._last_gate_err * 0.5, "Tahan arah gerbang"
                )
            self._pindah(State.CARI_GERBANG, t, "Gerbang hilang, scan ulang")

        if (t - self._waktu_masuk_state) >= cfg.timeout_cari:
            self._pindah(State.FAILSAFE_BERHENTI, t, "Timeout cari gerbang")
            return self._cmd(t, 0.0, 0.0, self._catatan)

        arah = self._arah_scan(t, self._last_gate_err)
        return self._cmd(t, cfg.laju_maju_scan, arah * cfg.laju_scan, "Scan gerbang")

    # ---------------------------------------------------- 2. Fase Hitam & Belok

    def _kendali_hitam(self, hitam: Detection, t: float) -> Command:
        """Jaga bola hitam tetap di `target_x_hitam` (kiri layar) sambil maju."""
        cfg = self.cfg
        err = self._haluskan_error(hitam.error_x - cfg.target_x_hitam)
        maju = cfg.laju_hitam * max(cfg.faktor_min, 1.0 - 0.5 * abs(err))
        return self._cmd(t, maju, cfg.kp_hitam * err, "Jaga hitam di kiri")

    def _fase_cari_hitam(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        if scene.hitam is not None:
            self._hitam_dekat = scene.hitam.y2_ratio >= cfg.y_batas_hitam
            self._hitam_last_x = scene.hitam.error_x
            self._hitam_hilang_t = None
            self._pindah(State.LEWATI_HITAM, t, "Bola hitam terlihat")
            return self._kendali_hitam(scene.hitam, t)

        if (t - self._waktu_masuk_state) >= cfg.timeout_cari_hitam:
            self._pindah(State.FAILSAFE_BERHENTI, t, "Timeout cari hitam")
            return self._cmd(t, 0.0, 0.0, self._catatan)

        return self._cmd(t, cfg.laju_hitam * 0.5, self._arah_scan(t, -0.5) * cfg.laju_scan * 0.5, "Cari hitam")

    def _fase_lewati_hitam(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        if scene.hitam is not None:
            self._hitam_last_x = scene.hitam.error_x
            self._hitam_hilang_t = None
            if scene.hitam.y2_ratio >= cfg.y_batas_hitam:
                self._hitam_dekat = True
            return self._kendali_hitam(scene.hitam, t)

        # Hitam sudah dekat lalu hilang di sisi kiri: maju lurus sebentar agar buritan aman, lalu belok.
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

    def _fase_belok_kiri(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        # Akumulasi sudut belok kiri (positif = sudah belok ke kiri) dari perubahan heading.
        self._akumulasi_belok_kiri += -selisih_heading(vehicle.heading, self._heading_prev_belok)
        self._heading_prev_belok = vehicle.heading

        kuning = scene.kuning
        ambil_foto = (
            not self._foto_tersimpan
            and kuning is not None
            and kuning.conf >= cfg.conf_foto
            and kuning.area_ratio >= cfg.area_foto
            and abs(kuning.error_x) <= _FOTO_BELOK_ERROR_X_MAKS
        )

        biru = scene.biru
        biru_tengah = biru is not None and abs(biru.error_x) <= cfg.ambang_biru_tengah_belok
        biru_dekat = biru_tengah and (
            biru.y2_ratio >= _BIRU_DEKAT_Y2_MIN or biru.area_ratio >= cfg.ambang_dekat_biru * 0.5
        )
        selesai_belok = (
            (self._akumulasi_belok_kiri >= cfg.sudut_belok_min and biru_tengah)
            or (self._akumulasi_belok_kiri >= _BELOK_MIN_BIRU_DEKAT and biru_dekat)
            or self._akumulasi_belok_kiri >= cfg.sudut_belok_maks
        )
        if not selesai_belok:
            return self._cmd(t, cfg.laju_saat_belok, -cfg.laju_belok_kiri, "Belok kiri", ambil_foto=ambil_foto)

        self._heading_jalur_biru = vehicle.heading

        # Foto sudah didapat saat belok -> langsung ke fase biru.
        if self._foto_tersimpan:
            if biru is not None:
                self._biru_last_seen_t = t
                self._biru_last_err = biru.error_x
                self._pindah(State.DEKATI_BIRU, t, "Belok selesai, dekati biru")
                return self._kendali_biru(biru, t)
            self._pindah(State.CARI_BIRU, t, "Belok selesai, cari biru")
            return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)

        # Belum ada foto -> cari dan arahkan ke box kuning.
        self._stabil_kuning = 0.0
        self._percobaan_foto = 0
        self._kuning_pernah_lihat = False
        self._kuning_hilang_frames = 0.0
        self._kuning_last_err = 0.0
        self._heading_prev_kuning = vehicle.heading
        self._akumulasi_cari_kuning = 0.0
        self._pindah(State.ARAHKAN_KUNING, t, "Arahkan ke box kuning")
        maju = cfg.laju_maju_arahkan_kuning if cfg.mode_foto == "tengah" else cfg.laju_dekat
        return self._cmd(t, maju, 0.0, self._catatan, ambil_foto=ambil_foto)

    # ------------------------------------------------------- 3. Fase Foto Kuning

    def _arahkan_kuning_sambil_jalan(self, scene: Scene, vehicle: VehicleState, t: float, durasi: float) -> Command:
        cfg = self.cfg
        kuning = scene.kuning
        if kuning is not None and kuning.conf >= cfg.conf_foto and kuning.area_ratio >= cfg.area_foto:
            self._pindah(State.KEMBALI_KE_BIRU, t, "Foto kuning sambil jalan")
            return self._cmd(t, cfg.laju_dekat, 0.0, self._catatan, ambil_foto=True)
        if durasi >= cfg.timeout_kuning:
            self._pindah(State.KEMBALI_KE_BIRU, t, "Timeout kuning, lanjut ke biru")
            return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)
        err_h = selisih_heading(self._heading_jalur_biru, vehicle.heading)
        return self._cmd(t, cfg.laju_dekat, cfg.kp_heading * err_h, "Menunggu kuning")

    def _fase_arahkan_kuning(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        durasi = t - self._waktu_masuk_state

        if cfg.mode_foto == "sambil_jalan":
            return self._arahkan_kuning_sambil_jalan(scene, vehicle, t, durasi)

        # Mode "tengah": putar kanan mencari kuning, tengahkan, lalu foto.
        self._akumulasi_cari_kuning += selisih_heading(vehicle.heading, self._heading_prev_kuning)
        self._heading_prev_kuning = vehicle.heading

        if durasi >= cfg.timeout_kuning:
            self._pindah(State.KEMBALI_KE_BIRU, t, "Timeout cari kuning, lanjut ke biru")
            return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)

        kuning = scene.kuning
        if kuning is None:
            if self._kuning_pernah_lihat:
                self._kuning_hilang_frames += self._bobot
                if self._kuning_hilang_frames < ambang_frame(cfg.frame_tahan_kuning):
                    return self._cmd(
                        t, cfg.laju_maju_arahkan_kuning, cfg.kp_kuning * self._kuning_last_err * 0.5, "Tahan arah kuning"
                    )
            if self._akumulasi_cari_kuning >= cfg.sudut_cari_kuning_maks:
                self._pindah(State.KEMBALI_KE_BIRU, t, "Batas sudut cari kuning, lanjut ke biru")
                return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)
            return self._cmd(t, cfg.laju_maju_arahkan_kuning, cfg.laju_cari_kuning, "Putar kanan cari kuning")

        self._kuning_pernah_lihat = True
        self._kuning_hilang_frames = 0.0
        self._kuning_last_err = kuning.error_x
        if abs(kuning.error_x) <= cfg.tol_tengah:
            self._stabil_kuning += self._bobot
            if self._stabil_kuning >= ambang_frame(cfg.n_stabil):
                self._percobaan_foto = 0
                self._pindah(State.FOTO_KUNING, t, "Kuning di tengah, foto")
                return self._cmd(t, 0.0, 0.0, self._catatan, ambil_foto=True)
        else:
            self._stabil_kuning = 0.0

        return self._cmd(t, cfg.laju_maju_arahkan_kuning, cfg.kp_kuning * kuning.error_x, "Arahkan kuning")

    def _fase_foto_kuning(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        if self._foto_tersimpan or self._percobaan_foto >= self.cfg.maks_percobaan_foto:
            self._pindah(State.KEMBALI_KE_BIRU, t, "Lanjut ke jalur biru")
            return self._cmd(t, self.cfg.laju_kembali_biru, 0.0, self._catatan)
        self._percobaan_foto += 1
        return self._cmd(t, 0.0, 0.0, "Menyimpan foto kuning", ambil_foto=True)

    # ------------------------------------------------------- 4. Fase Tabrak Biru

    def _kendali_biru(self, biru: Detection, t: float) -> Command:
        cfg = self.cfg
        err = self._haluskan_error(biru.error_x)
        maju = cfg.laju_dekat * max(cfg.faktor_min, 1.0 - abs(err))
        return self._cmd(t, maju, cfg.kp_belok * err, "Dekati bola biru")

    def _mulai_dekati_biru(self, biru: Detection, t: float, catatan: str) -> Command:
        self._biru_last_seen_t = t
        self._biru_last_err = biru.error_x
        self._pindah(State.DEKATI_BIRU, t, catatan)
        return self._kendali_biru(biru, t)

    def _fase_kembali_ke_biru(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        if scene.biru is not None:
            return self._mulai_dekati_biru(scene.biru, t, "Bola biru terlihat")

        err_h = selisih_heading(self._heading_jalur_biru, vehicle.heading)
        if abs(err_h) <= cfg.tol_heading_biru:
            self._pindah(State.CARI_BIRU, t, "Heading kembali, cari biru")
            return self._cmd(t, cfg.laju_kembali_biru, 0.0, self._catatan)
        return self._cmd(t, cfg.laju_kembali_biru, cfg.kp_heading * err_h, "Kembali ke heading biru")

    def _fase_cari_biru(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        if scene.biru is not None:
            return self._mulai_dekati_biru(scene.biru, t, "Bola biru ditemukan")

        if (t - self._waktu_masuk_state) >= cfg.timeout_biru:
            self._pindah(State.FAILSAFE_BERHENTI, t, "Timeout cari biru")
            return self._cmd(t, 0.0, 0.0, self._catatan)

        arah = self._arah_scan(t, selisih_heading(self._heading_jalur_biru, vehicle.heading))
        return self._cmd(t, cfg.laju_kembali_biru, arah * cfg.laju_scan * 0.6, "Scan bola biru")

    def _fase_dekati_biru(self, scene: Scene, vehicle: VehicleState, t: float) -> Command:
        cfg = self.cfg
        biru = scene.biru
        if biru is not None:
            self._biru_last_seen_t = t
            self._biru_last_err = biru.error_x
            sudah_dekat = biru.area_ratio >= cfg.ambang_dekat_biru or biru.y2_ratio >= cfg.y_batas_biru
            if sudah_dekat and abs(biru.error_x) <= cfg.ambang_lurus:
                self._heading_tabrak = vehicle.heading
                self._waktu_mulai_tabrak = t
                self._pindah(State.TABRAK_BIRU, t, "Dorong tabrak bola biru")
                return self._cmd(t, cfg.laju_tabrak, cfg.kp_belok * biru.error_x, self._catatan)
            return self._kendali_biru(biru, t)

        if (t - self._biru_last_seen_t) > cfg.timeout_hilang:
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
