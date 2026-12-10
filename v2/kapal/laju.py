"""Penyetara laju frame: menjaga perilaku parameter "per frame" saat FPS loop berubah.

Beberapa parameter misi di-tuning dalam satuan *frame* pada `hz_referensi` (12 Hz),
misalnya EMA steering 0,65 per frame atau "kuning stabil 3 frame". Jika loop berjalan
30 FPS tanpa penyesuaian, 3 frame hanya 0,1 detik (bukan 0,25 detik) dan EMA menjadi
jauh lebih responsif, sehingga perilaku kapal berubah.

`PenyetaraFrame` menghitung *bobot* tiap frame = berapa "frame referensi" yang
diwakili oleh frame ini:

- loop <= hz_referensi : bobot = 1,0 -> perilaku identik dengan program lama.
- loop 30 FPS          : bobot = 12/30 = 0,4 -> 3 frame referensi = 7-8 frame nyata.

Bobot dibatasi maksimum 1,0 agar loop yang melambat tidak membuat kapal bereaksi
lebih cepat dari versi lama.
"""

from __future__ import annotations


class PenyetaraFrame:
    """Hitung bobot frame terhadap laju referensi dari selisih timestamp frame."""

    def __init__(self, hz_referensi: float) -> None:
        self.hz_referensi = max(float(hz_referensi), 1e-6)
        self._t_sebelumnya: float | None = None
        self.bobot = 1.0

    def reset(self) -> None:
        self._t_sebelumnya = None
        self.bobot = 1.0

    def update(self, t: float) -> float:
        """Panggil sekali per frame dengan timestamp frame; kembalikan bobot frame ini."""
        if self._t_sebelumnya is None:
            self.bobot = 1.0
        else:
            dt = t - self._t_sebelumnya
            # dt <= 0 berarti frame sama dipakai ulang; hitung seperti 1 frame (perilaku lama).
            self.bobot = 1.0 if dt <= 0.0 else min(1.0, dt * self.hz_referensi)
        self._t_sebelumnya = t
        return self.bobot


def alpha_setara(alpha: float, bobot: float) -> float:
    """Koefisien EMA untuk frame berbobot `bobot` agar setara `alpha` per frame referensi.

    Menerapkan EMA alpha' sebanyak 1/bobot kali sama dengan menerapkan alpha sekali:
    (1 - alpha') ** (1 / bobot) = 1 - alpha  ->  alpha' = 1 - (1 - alpha) ** bobot
    """
    if bobot >= 1.0:
        return alpha
    return 1.0 - (1.0 - alpha) ** bobot


def ambang_frame(n_frame: float) -> float:
    """Ambang untuk penghitung frame berbobot.

    Penghitung lama bertambah tepat 1 per frame dan dibandingkan `>= n`. Penghitung berbobot
    bertambah `bobot` (<= 1) sehingga bisa bernilai pecahan; batas `n - 0,5` membuat hasilnya
    identik saat bobot = 1 dan tetap toleran terhadap jitter timestamp kamera.
    """
    return float(n_frame) - 0.5
