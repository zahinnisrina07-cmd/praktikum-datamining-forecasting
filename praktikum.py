#!/usr/bin/env python3
"""
=====================================================================
LATIHAN PRAKTIKUM - DATA MINING
"EKSTRAKSI, PEMBERSIHAN (DETEKSI ANOMALI/OUTLIER), CLUSTERING,
 FP-GROWTH, DAN FORECASTING PERILAKU MAHASISWA"

Data  : data_prilaku.csv  (simulasi perilaku mahasiswa, cukup besar)
Hasil : skrip/hasil/*.png + *.csv  (analisa_prilaku.py yang BENAR
        sudah menghasilkan file2 ini -> jadikan target perbandingan)

========================================================================
 TUGAS : PERBAIKI SKRIP INI SAMPAI BISA JALAN SEMPURNA.
========================================================================
 Di dalam program ini sengaja disisipkan SEKITAR 13 BUAH ERROR yang
 tersebar di SEMUA bagian (sintaks, import, baca data, pembersihan,
 clustering, FP-Growth, forecasting, sampai plot). Alur lengkapnya ala
 CRISP-DM:
   1. INGESTI    - memuat & memahami data masuk (ekstraksi data)
   2. DETEKSI ANOMALI/OUTLIER
   3. PEMBERSIHAN data (missing value + outlier)
   4. CLUSTERING (K-Means) -> segmentasi perilaku mahasiswa
   5. FP-GROWTH  -> pola asosiasi aktivitas tiap klaster
   6. FORECASTING -> prediksi tren / nilai yang bisa dipakai ke depan
   7. KESIMPULAN -> rekap klaster + hasil yang siap forecasting

 CARA MENGERJAKAN (URUTAN):
   1. Tulis   python3 praktikum.py   di terminal.
   2. Baca pesan ERROR pertama yang muncul  (jangan panik).
   3. Cari baris maksudnya  ->  baca komentar ulasan ">>> CLUE / PETUNJUK"
      di baris itu  ->  pikirkan apa yang salah  ->  perbaiki.
   4. Jalankan ULANG. Error berikutnya akan muncul satu demi satu.
   5. Ulangi sampai TIDAK ADA ERROR lagi DAN hasil akhir/grafik MATCH
      dengan hasil dari analisa_prilaku.py   (BONUS: ada 1 error LOGIKA
      yang TIDAK bikin crash tapi membuat jawaban/grafik jadi SALAH —
      hanya ketahuan kalau kalian bandingkan dengan referensi!).
   6. KOMENTAR PROSES di dalam program TIDAK BOLEH DIHAPUS — komentar
      itu justru menjadi peta penjelas tiap proses. Yang kalian ubah
      hanya KODE yang salah, bukan komentarnya.

=====================================================================
"""

import os
import sys
import math
import random
import numpy as np
import pandas as pd
import matplotlib

# --- Deteksi backend: interaktif bila ada DISPLAY, else Agg (headless) ---
BACKEND = "Agg"
_HEADLESS = not bool(os.environ.get("DISPLAY"))
if not _HEADLESS:
    for _bk in ("TkAgg", "QtAgg", "GTK3Agg", "MacOSX"):
        try:
            matplotlib.use(_bk, force=True)
            if _bk == "TkAgg":
                import tkinter  # pastikan Tk benar2 tersedia
            BACKEND = _bk
            break
        except Exception:
            continue
matplotlib.use(BACKEND, force=True)
if BACKEND == "Agg":
    print("> [mode] Tanpa GUI terdeteksi -> grafik hanya DISIMPAN sebagai PNG.")
else:
    print(f"> [mode] Backend interaktif '{BACKEND}' -> SEMUA grafik DITAMPILKAN live.")
import matplotlib.pyplot as plt
from itertools import combinations       # *** ERROR RUNTIME #1: namanya jamak, bukan tunggal ***
# CLUE #1: modul itertools menyediakan `combinations` (PLURAL/jamak).
# Cek ejaannya — salah satu huruf/akhiran hilang -> "ImportError".
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans       # *** ERROR RUNTIME #2: padahal kelas aslinya = KMeans ***
# CLUE #2: kelas K-Means di sklearn.cluster namanya peka HURUF BESAR/KECIL
# (KMeans). Ada huruf yang 'tenggelam' -> "ImportError: cannot import Kmeans".
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

# --------------------------------------------------------------------
# BAGIAN 0 - KONFIGURASI GLOBAL & GAYA GRAFIK
# --------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CSV_PATH   = os.path.join(BASE_DIR, "data_prilaku.csv")
HASIL_DIR  = os.path.join(BASE_DIR, "hasil")
os.makedirs(HASIL_DIR, exist_ok=True)

# Palet konsisten (navy, teal, amber, abu) agar grafik 'satu bahasa visual'
NAVY, TEAL, AMBER, GREY, RED = "#0F2740", "#0E7C7B", "#B9761F", "#5B6B7B", "#C0392B"
PALET = ["#0F2740", "#0E7C7B", "#B9761F", "#6B4E9E", "#2E86AB", "#C0392B",
         "#27AE60", "#E67E22"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#888888",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 110,
})

# =====================================================================
# HELPER VISUALISASI LIVE
# simpan PNG SELALU + (bila GUI tersedia) kumpulkan utk ditampilkan
# secara langsung (live) saat program berjalan.
# =====================================================================
GRAFIK_LIVE = []   # daftar Figure utk plt.show() interaktif di akhir

def simpan_tampil(fig, nama_file, judul=None):
    """Simpan PNG ke HASIL_DIR & (bila GUI) koleksi Figure utk tampil live."""
    path = os.path.join(HASIL_DIR, nama_file)
    fig.savefig(path, bbox_inches="tight")
    print(f"> Gambar.a : {nama_file}")
    if BACKEND != "Agg":
        GRAFIK_LIVE.append(fig)
        if judul:
            print(f"    (window interaktif: {judul})")
    else:
        plt.close(fig)
    return path

def tampilkan_semua():
    """Tampilkan SEMUA grafik sekaligus & blokir sampai jendela ditutup."""
    if BACKEND == "Agg" or not GRAFIK_LIVE:
        print("\n> [mode Agg/headless] Buka PNG manual di skrip/hasil/ untuk "
              "melihat grafik.")
        return
    n = len(GRAFIK_LIVE)
    banner(f"MENAMPILKAN SEMUA {n} GRAFIK SECARA INTERAKTIF")
    print(f"> {n} jendela grafik dibuka. Tutup SEMUA jendela untuk mengakhiri program.")
    try:
        plt.show(block=True)
    except Exception as e:
        print(f"> [info] Gagal menampilkan GUI: {e}")
    for fig in GRAFIK_LIVE:
        plt.close(fig)

# Nama kolom numerik yang dianalisis
NUM_COLS = ["ipk", "kehadiran", "jam_belajar", "jam_game", "jam_sosial",
            "jam_tidur", "nilai_tugas"]

# Item aktivitas (menjadi 'transaksi' utk FP-Growth)
AKTIVITAS = ["Kuliah", "Perpustakaan", "Organisasi", "Olahraga", "Nongkrong",
             "Game", "Belajar_Kelompok", "Kerja_PartTime", "Tidur_Cukup"]

# --------------------------------------------------------------------
# BAGIAN 1 - INGESTI DATA  (membuat simulasi + memuat data masuk)
# --------------------------------------------------------------------
def banner(txt):
    print("\n" + "=" * 70)
    print(f"  {txt}")
    print("=" * 70)

# *** ERROR SINTALS #1 ***
# ??? Tanda apa yang WAJIB ada di akhir baris header sebuah fungsi agar
# punya BLOK isi? Tanpa tanda itu Python menolak mendefinisikan fungsi.
def buat_data(n_mahasiswa=3000, n_minggu=14, seed=42):
    """Bangkitkan data simulasi perilaku mahasiswa (n x m baris).
    Mengandung: korelasi realistis, missing value & outlier (anomali),
    + kolom 'aktivitas' (set item bulanan utk FP-Growth)."""
    random.seed(seed); np.random.seed(seed)
    AKT = AKTIVITAS
    rows = []
    # Profil laten tiap mahasiswa (determinan 'tipe' perilaku)
    PROFIL = {
        "berprestasi": dict(w=0.30, mu_ipk=3.6, sd_ipk=0.20, keh=0.97, bel=6.0,
                            tid=7.5, tgs=92, core=["Perpustakaan", "Belajar_Kelompok"]),
        "aktif_kampus": dict(w=0.25, mu_ipk=3.1, sd_ipk=0.22, keh=0.89, bel=4.2,
                             tid=6.8, tgs=80, core=["Organisasi", "Olahraga"]),
        "moderat":     dict(w=0.25, mu_ipk=2.8, sd_ipk=0.25, keh=0.80, bel=3.0,
                            tid=6.6, tgs=72, core=["Olahraga", "Nongkrong"]),
        "rentan":      dict(w=0.20, mu_ipk=2.2, sd_ipk=0.30, keh=0.62, bel=1.5,
                            tid=6.2, tgs=55, core=["Game", "Nongkrong"]),
    }
    tipe_list = list(PROFIL.keys())
    w = np.array([PROFIL[t]["w"] for t in tipe_list]); w /= w.sum()
    for i in range(n_mahasiswa):
        idm = f"MHS{i+1:05d}"
        tipe = random.choices(tipe_list, weights=w)[0]
        p = PROFIL[tipe]
        umur = int(np.random.normal(19.5, 1.3))
        semester = random.choice([1, 2, 3, 4, 5, 6, 7, 8])
        # 'Chemistry' dasar mahasiswa (fluktuasi vs rata-rata grup)
        off = np.random.normal(0, 0.18)
        base_ipk   = float(np.clip(p["mu_ipk"] + off + np.random.normal(0, p["sd_ipk"]), 0, 4))
        base_keh   = float(np.clip(p["keh"] + np.random.normal(0, 0.05), 0.30, 1.0))
        base_belaj = float(np.clip(p["bel"] + np.random.normal(0, 0.8), 0, 12))
        base_tgs   = float(np.clip(p["tgs"] + np.random.normal(0, 6), 30, 100))
        # *** ERROR SINTALS #2 (INTI) ***
        # Baris `for m ...` di bawah KEHILANGAN tanda (:) di ujung header.
        # Juga periksa: posisi indentasi `for` ini harus sejajar/bersarang
        # dgn benar di dalam blok pengulangan `for i` mahasiswa.
        for m in range(1, n_minggu + 1):
            # tren naik ringan + noise mingguan
            ipk      = np.clip(base_ipk + 0.02 * (m - 7) + np.random.normal(0, 0.06), 0, 4)
            # kehadiran: tren turun lambat + DIP Di Tengah Semester (ujian),
            # supaya pola time-series punya 'lengkung' (linear tidak pas sempurna)
            mid_text = 0.10 * math.exp(-((m - 7.5) ** 2) / 8.0)
            keh = np.clip(base_keh + np.random.normal(0, 0.04) - 0.004 * m - mid_text, 0.30, 1.0)
            belaj    = np.clip(base_belaj + np.random.normal(0, 0.9), 0, 12)
            game     = np.clip((12 - belaj) * 0.55 + np.random.normal(0, 0.8), 0, 12)
            sosial   = np.clip(np.random.normal(2.0, 0.8), 0, 8)
            tidur    = float(np.clip(p["tid"] + np.random.normal(0, 0.5), 4, 10))
            tgs      = np.clip(base_tgs + np.random.normal(0, 5) + (keh - base_keh) * 30, 30, 100)

            # ---- bangun SET aktivitas minggu ini (basis 'transaksi') ----
            set_akt = {"Kuliah"}
            set_akt |= set(p["core"])
            # ekstra acak sesuai tipe dengan probabilitas
            r = random.random()
            if tipe == "berprestasi":
                if r < 0.45: set_akt.add("Organisasi")
                if r < 0.30: set_akt.add("Kerja_PartTime")
                if r < 0.80: set_akt.add("Olahraga")
            elif tipe == "aktif_kampus":
                if r < 0.60: set_akt.add("Perpustakaan")
                if r < 0.35: set_akt.add("Nongkrong")
                if r < 0.40: set_akt.add("Belajar_Kelompok")
            elif tipe == "moderat":
                if r < 0.20: set_akt.add("Perpustakaan")
                if r < 0.60: set_akt.add("Game")
                if r < 0.40: set_akt.add("Belajar_Kelompok")
            else:  # rentan
                if r < 0.50: set_akt.add("Skipping")      # pelanggaran kehadiran
                if r < 0.85: set_akt.add("Game")
                if r < 0.30: set_akt.add("Kerja_PartTime")

            # ---- INJEKSI ANOMALI (outlier) & MISSING VALUE dgn sengaja ----
            # anomali ~2% (nilai mustahil / ekstrem)
            anom = random.random()
            if anom < 0.01:
                ipk = random.choice([0.2, 4.8])           # di luar 0-4
            elif anom < 0.015:
                keh = random.choice([1.5, -0.2])          # kehadiran >100%
            elif anom < 0.020:
                belaj = random.choice([25.0, -2.0])       # jam belajar tidak realistis

            rows.append([
                idm, semester, umur, m, round(ipk, 3), round(keh, 3),
                round(belaj, 2), round(game, 2), round(sosial, 2),
                round(tidur, 2), round(tgs, 2),
                ", ".join(sorted(set_akt))
            ])

    df = pd.DataFrame(rows, columns=[
        "id_mahasiswa", "semester", "umur", "minggu", "ipk", "kehadiran",
        "jam_belajar", "jam_game", "jam_sosial", "jam_tidur", "nilai_tugas",
        "aktivitas"])
    # sisipkan missing value (NaN) pada ~1.5% nilai numerik acak
    for c in ["ipk", "kehadiran", "jam_belajar", "jam_tidur", "nilai_tugas"]:
        mask = np.random.random(len(df)) < 0.015
        df.loc[mask, c] = np.nan
    return df

def simpang_baku(x):
    return x.std(ddof=0)

# ====================================================================
# BAGIAN 2 - DETEKSI ANOMALI / OUTLIER  (IQR + Z-SCORE)
# ====================================================================
def deteksi_outlier(df, kolom):
    """Kembalikan mask outlier utk tiap kolom (True = outlier).
    Aturan: nilai di luar [Q1-1.5*IQR, Q3+1.5*IQR] ATAU |z-score|>3."""
    mask = pd.Series(False, index=df.index)
    info = {}
    for c in kolom:
        s = pd.to_numeric(df[c], errors="coerce")
        # *** ERROR RUNTIME #4: metode kuantil pd pandas salah eja ***
        # pandas Series punya metode kuartil yg benar: `quantile`.
        q1, q3 = s.quantile(0.25), s.quantile(0.75)   # salah: ada huruf nyasar
        iqr = q3 - q1
        iqr_mask = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        mu, sd = s.mean(), simpang_baku(s)
        z_mask = (s - mu).abs() > 3 * sd if sd > 0 else pd.Series(False, index=df.index)
        out = (iqr_mask | z_mask).fillna(False)
        mask |= out
        info[c] = dict(n_outlier=int(out.sum()),
                       batas=(round(float(q1 - 1.5 * iqr), 2),
                              round(float(q3 + 1.5 * iqr), 2)))
    return mask, info

# ====================================================================
# BAGIAN 3 - CLUSTERING (K-Means)  ====================================
# ====================================================================
def klaster_mahasiswa(df):
    """Agregasi per mahasiswa -> standarisasi -> K-Means (+elbow & PCA)."""
    # *** ERROR RUNTIME #7: nama metode agregasi groupby salah ***
    # Hasil groupby dihitung memakai metode rata-rata bernama `mean` (bukan
    # 'means'). Di situ ada huruf tambahan -> "AttributeError: no 'means'".
    agg = df.groupby("id_mahasiswa")[NUM_COLS].mean().round(3).reset_index()
    X = agg[NUM_COLS].values
    Xs = StandardScaler().fit_transform(X)

    # --- Elbow untuk menentukan k optimal ---
    ks = range(2, 9)
    # *** ERROR RUNTIME #5: atribut hasil fit sklearn kurang garis bawah ***
    # Setelah KMeans .fit(), hasil tersimpan pada atribut yg DIAKHIRI tanda
    # garis bawah (underscore): `inertia_` (bukan `inertia`). sklearn peka
    # terhadap hal ini -> "AttributeError: 'KMeans' has no 'inertia'".
    sse = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs).inertia_ for k in ks]
    # *** ERROR LOGIKA #10 (TIDAK CRASH, tapi hasil jadi SALAH) ***
    # Inilah "error tersembunyi". Suku `+1` sengaja dihilangkan dari
    # penghitungan index. Akibatnya k-elbow terpilih BERGESER (salah satu
    # dari nilai k yg benar). Program tetap jalan tanpa pesan error — cuma
    # jumlah klaster/jawaban akhir yg meleset. Kembalikan pergeseran itu
    # dengan menelusuri indeks list `ks` vs urutan `drops`.
    drops = [sse[i] - sse[i + 1] for i in range(len(sse) - 1)]
    best_k = ks[int(np.argmax(drops)) + 1] if len(drops) > 1 else 4

    km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(Xs)
    agg["klaster"] = km.labels_

    # --- beri NAMA klaster berdasarkan rata-rata IPK & kehadiran ---
    ringkas = agg.groupby("klaster")[["ipk", "kehadiran"]].mean()
    ringkas["_skor"] = ringkas["ipk"] + ringkas["kehadiran"]
    urut = ringkas.sort_values("_skor", ascending=False).index
    label_nama = {k: nama for k, nama in zip(urut,
                   ["Berprestasi", "Aktif", "Cukup", "Rentan", "K5", "K6",
                    "K7", "K8"][:best_k])}
    agg["nama_klaster"] = agg["klaster"].map(label_nama)

    # --- PCA untuk visualisasi 2D ---
    pca = PCA(n_components=2, random_state=42)
    XY = pca.fit_transform(Xs)
    agg["PC1"], agg["PC2"] = XY[:, 0], XY[:, 1]
    agg["ipk_forecast"] = agg["ipk"] + 0.05   # placeholder, diganti di forecasting
    return agg, km, ks, sse, best_k, label_nama

# ====================================================================
# BAGIAN 4 - FP-GROWTH (dari NOL, untuk pembelajaran) =================
# ====================================================================
class FPNode:
    __slots__ = ("item", "count", "parent", "children", "next")
    def __init__(self, item, count, parent):
        self.item = item
        self.count = count
        self.parent = parent
        self.children = {}
        self.next = None

def fp_build(transactions, min_support, total):
    """Bangun FP-Tree. support dihitung ulang dr total transaksi."""
    freq1 = {}
    for t in transactions:
        for i in set(t):
            freq1[i] = freq1.get(i, 0) + 1
    support_map = {i: c for i, c in freq1.items() if c >= min_support}
    if not support_map:
        return None, {}
    root = FPNode(None, 0, None)
    header = {}
    for t in transactions:
        items = sorted([i for i in set(t) if i in support_map],
                       key=lambda i: (-support_map[i], i))
        cur = root
        for item in items:
            if item in cur.children:
                cur.children[item].count += 1
            else:
                nn = FPNode(item, 1, cur)
                cur.children[item] = nn
                if item not in header:
                    header[item] = [support_map[item], nn, nn]
                else:
                    header[item][2].next = nn
                    header[item][2] = nn
            cur = cur.children[item]
    return root, header

def fp_prefix(header_entry):
    paths = []
    node = header_entry[1]
    while node:
        prefix, cur = [], node.parent
        while cur and cur.item is not None:
            prefix.append(cur.item); cur = cur.parent
        paths.append((prefix, node.count))
        node = node.next
    return paths

def fp_mine(header, support_map, min_support, prefix, frequent):
    for item in sorted(header, key=lambda i: (header[i][0], i)):
        sup = header[item][0]
        if sup < min_support:
            continue
        new_set = tuple(sorted(list(prefix) + [item]))
        frequent[new_set] = sup
        cond = []
        for pref, cnt in fp_prefix(header[item]):
            cond.extend([pref] * cnt)
        # conditional FP-tree
        local = {}
        for t in cond:
            for i in t:
                local[i] = local.get(i, 0) + 1
        valid = {i for i, c in local.items() if c >= min_support}
        if not valid:
            continue
        h2 = {}
        root2 = FPNode(None, 0, None)
        for t in cond:
            its = sorted([i for i in t if i in valid],
                         key=lambda i: (-local[i], i))
            cur = root2
            for it in its:
                if it in cur.children:
                    cur.children[it].count += 1
                else:
                    nn = FPNode(it, 1, cur); cur.children[it] = nn
                    if it not in h2:
                        h2[it] = [local[it], nn, nn]
                    else:
                        h2[it][2].next = nn; h2[it][2] = nn
                cur = cur.children[it]
        fp_mine(h2, local, min_support, new_set, frequent)

def fp_growth(transactions, min_support=0.02):
    total = len(transactions)
    threshold = int(math.ceil(min_support * total))
    frequent = {}
    _, header = fp_build(transactions, threshold, total)
    if header:
        fp_mine(header, {i: v[0] for i, v in header.items()}, threshold,
                [], frequent)
    return frequent, total

def generate_rules(frequent, min_conf=0.5, total=1):
    rules = []
    for itset, sup_ab in frequent.items():
        if len(itset) < 2:
            continue
        items = list(itset)
        for r in range(1, len(items)):
            for combo in combinations(items, r):
                a = frozenset(combo)
                cons = frozenset(set(items) - set(combo))
                sup_a = frequent.get(tuple(sorted(a)), 0)
                sup_b = frequent.get(tuple(sorted(cons)), 0)
                if sup_a == 0 or sup_b == 0:
                    continue
                conf = sup_ab / sup_a
                if conf >= min_conf:
                    lift = conf / (sup_b / total)
                    rules.append(dict(
                        antecedent=", ".join(sorted(a)),
                        consequent=", ".join(sorted(cons)),
                        support=round(sup_ab / total, 4),
                        confidence=round(conf, 3),
                        lift=round(lift, 3)))
    rules.sort(key=lambda r: r["lift"], reverse=True)
    return rules

# ====================================================================
# BAGIAN 5 - FORECASTING  (time series + regresi)
# ====================================================================
def forecasting_tren(df):
    """Forecast rata-rata kehadiran & jam_belajar per minggu (time series)."""
    seri = df.groupby("minggu")[["kehadiran", "jam_belajar", "ipk"]].mean()
    seri = seri.reindex(range(1, int(df["minggu"].max()) + 1))
    horizon = 2  # prediksi 2 minggu ke depan
    hasil = {"minggu": list(seri.index), "kehadiran": list(seri["kehadiran"]),
             "jam_belajar": list(seri["jam_belajar"]), "ipk": list(seri["ipk"])}
    # latih 75% pertama, validasi 25% terakhir
    n = len(seri); titik = n - int(n * 0.25)
    Xtr = np.arange(titik).reshape(-1, 1)
    ytr_k = seri["kehadiran"].values[:titik]
    ytr_b = seri["jam_belajar"].values[:titik]
    reg_k = LinearRegression().fit(Xtr, ytr_k)
    reg_b = LinearRegression().fit(Xtr, ytr_b)
    Xfu = np.arange(n, n + horizon).reshape(-1, 1)
    fut_k = reg_k.predict(Xfu)
    fut_b = reg_b.predict(Xfu)
    hasil["minggu_for"] = list(range(n + 1, n + horizon + 1))
    # *** ERROR RUNTIME #6: fungsi "menjepit nilai" di numpy salah nama ***
    # numpy punya fungsi membatasi nilai agar berada dalam [min, max]; nama
    # aslinya `clip` (bukan `clamp`). Ada 'a' nyasar -> AttributeError.
    hasil["kehadiran_for"] = np.clip(fut_k, 0, 1).tolist()
    hasil["jam_belajar_for"] = np.clip(fut_b, 0, 12).tolist()
    # metrik validasi
    Xte = np.arange(titik, n).reshape(-1, 1)
    pred_k = reg_k.predict(Xte); yte_k = seri["kehadiran"].values[titik:]
    hasil["mse_k"] = float(np.mean((pred_k - yte_k) ** 2))
    return hasil

def forecast_ipk_per_mahasiswa(df):
    """Regresi linear IPK vs minggu tiap mhs -> prediksi IPK minggu ke-15."""
    ids = df.groupby("id_mahasiswa")["minggu"].count()
    pred = {}
    m = int(df["minggu"].max())
    for idm, g in df.groupby("id_mahasiswa"):
        g = g.dropna(subset=["ipk"])   # *** ERROR RUNTIME #8: nama kolom salah KASUS (case-sensitive) ***
        # CLUE #8: kolom IPK di DataFrame ditulis lowercase `ipk`. Kolom2
        # pandas peka besar/kecil -> KeyError jika ditulis 'IPK' kapital.
        if len(g) < 2:
            pred[idm] = float(g["ipk"].mean()) if len(g) else np.nan
            continue
        X = g["minggu"].values.astype(float).reshape(-1, 1)
        y = g["ipk"].values
        r = LinearRegression().fit(X, y)
        pred[idm] = float(np.clip(r.predict([[m + 1]])[0], 0, 4))
    return pd.Series(pred, name="ipk_forecast")

# ====================================================================
# BAGIAN 6 - VIZUALISASI (satu grafik per proses)
# ====================================================================
def g_data_masuk(df):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    fig.suptitle("TAHAP 1 — DATA MASUK: Distribusi Awal Perilaku Mahasiswa", fontweight="bold")
    cols = NUM_COLS
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(df[c].dropna(), bins=30, color=NAVY, alpha=0.85, edgecolor="white")
        ax.set_title(c); ax.set_ylabel("frekuensi")
    for ax in axes.ravel()[len(cols):]:
        ax.set_axis_off()
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return simpan_tampil(fig, "01-data-masuk.png")

def g_outlier(df, mask, info):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("TAHAP 2 — DETEKSI ANOMALI/OUTLIER (IQR + Z-Score)", fontweight="bold")
    n_out = sum(v["n_outlier"] for v in info.values())
    tampil = ["ipk", "kehadiran", "jam_belajar", "jam_tidur"]
    for ax, c in zip(axes.ravel(), tampil):
        s = pd.to_numeric(df[c], errors="coerce")
        ax.boxplot(s.dropna(), vert=True, patch_artist=True,
                   boxprops=dict(facecolor=TEAL), flierprops=dict(marker="o",
                   markerfacecolor=RED, markersize=4))
        ax.set_title(f"{c}  (outlier: {info[c]['n_outlier']})")
    fig.suptitle("TAHAP 2 — DETEKSI ANOMALI / OUTLIER (IQR + Z-Score)"
                 f"\nTotal baris outlier terdeteksi: {n_out} baris", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return simpan_tampil(fig, "02-deteksi-outlier.png")

def g_bersih(df, dfc):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("TAHAP 3 — PEMBERSIHAN DATA: Sebelum vs Sesudah (contoh kehadiran & IPK)",
                 fontweight="bold")
    for ax, c in zip(axes, ["kehadiran", "ipk"]):
        ax.boxplot([df[c].dropna(), dfc[c].dropna()],
                   labels=["Sebelum", "Sesudah"], patch_artist=True,
                   boxprops=dict(facecolor=AMBER),
                   flierprops=dict(marker="o", markerfacecolor=RED, markersize=4))
        ax.set_title(c)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    return simpan_tampil(fig, "03-data-bersih.png")

def g_elbow(ks, sse):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(list(ks), sse, "o-", color=TEAL, linewidth=2)
    ax.set_xticks(list(ks)); ax.set_xlabel("Jumlah klaster (k)")
    ax.set_ylabel("Within-Cluster Sum of Squares (SSE)")
    ax.set_title("Elbow Method — Menentukan Jumlah Klaster Optimal")
    fig.tight_layout()
    return simpan_tampil(fig, "04-elbow-kmeans.png")

def g_cluster(agg, best_k):
    nama = agg["nama_klaster"]
    # pemetaan warna stabil per nama klaster (dipakai di scatter & bar chart)
    name_color = {}
    for k in sorted(agg["klaster"].unique()):
        name_color[agg.loc[agg["klaster"] == k, "nama_klaster"].iloc[0]] = PALET[k % len(PALET)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    for k in sorted(agg["klaster"].unique()):
        sub = agg[agg["klaster"] == k]
        nm = sub["nama_klaster"].iloc[0]
        ax.scatter(sub["PC1"], sub["PC2"], s=18, alpha=0.65,
                   color=name_color[nm], label=nm)
    ax.set_title("Sebaran Mahasiswa per Klaster (PCA 2D)")
    ax.set_xlabel("Komponen Utama 1"); ax.set_ylabel("Komponen Utama 2")
    ax.legend(title="Segmen", fontsize=8)
    ax2 = axes[1]
    size = agg["nama_klaster"].value_counts()
    ax2.bar(size.index, size.values,
            color=[name_color[n] for n in size.index])
    ax2.set_title(f"Ukuran Tiap Klaster (k = {best_k})")
    ax2.set_ylabel("Jumlah Mahasiswa"); ax2.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return simpan_tampil(fig, "05-clustering-sebaran.png")

def g_profil(agg):
    feats = ["ipk", "kehadiran", "jam_belajar", "nilai_tugas"]
    prof = agg.groupby("nama_klaster")[feats].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    xpos = np.arange(len(feats))
    w = 0.8 / len(prof)
    for i, (nama, row) in enumerate(prof.iterrows()):
        ax.bar(xpos + i * w, row.values, w, label=nama, color=PALET[i % len(PALET)])
    ax.set_xticks(xpos + w * (len(prof) - 1) / 2); ax.set_xticklabels(feats)
    ax.set_title("Profil Rata-rata per Klaster (indikator perilaku)")
    ax.set_ylabel("Nilai rata-rata"); ax.legend()
    fig.tight_layout()
    return simpan_tampil(fig, "06-profil-klaster.png")

def g_fpgrowth(frequent, total):
    top = sorted(frequent.items(), key=lambda kv: kv[1], reverse=True)[:10]
    labels = [" + ".join(t) for t, _ in top]
    supp = [c / total * 100 for _, c in top]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(labels[::-1], supp[::-1], color=TEAL, edgecolor="white")
    ax.set_xlabel("Support (%)"); ax.set_title("FP-Growth — 10 Frequent Itemset Teratas")
    fig.tight_layout()
    return simpan_tampil(fig, "07-fp-growth-frequent.png")

def g_rules(rules, total):
    fig, ax = plt.subplots(figsize=(11, 6))
    top = rules[:12]
    conf = [r["confidence"] * 100 for r in top]
    lift = [r["lift"] for r in top]
    labels = [f"{r['antecedent']}  →  {r['consequent']}" for r in top]
    ax.scatter(conf, lift, s=90, color=AMBER, edgecolors=NAVY, zorder=3)
    for i, txt in enumerate(labels):
        ax.annotate(txt, (conf[i], lift[i]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Confidence (%)"); ax.set_ylabel("Lift")
    ax.axhline(1, color=RED, linestyle="--", linewidth=1)
    ax.set_title(f"Aturan Asosiasi FP-Growth — Confidence vs Lift (total {len(rules)} aturan)")
    fig.tight_layout()
    return simpan_tampil(fig, "08-aturan-asosiasi.png")

def g_forecast_tren(hasil):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(hasil["minggu"], hasil["kehadiran"], "o-", color=TEAL, label="Kehadiran (aktual)")
    ax.plot(hasil["minggu_for"], hasil["kehadiran_for"], "o--", color=RED, label="Kehadiran (forecast)")
    ax.plot(hasil["minggu"], hasil["jam_belajar"], "s-", color=NAVY, label="Jam belajar (aktual)")
    ax.plot(hasil["minggu_for"], hasil["jam_belajar_for"], "s--", color=AMBER, label="Jam belajar (forecast)")
    ax.axvline(hasil["minggu"][-1], color=GREY, linestyle=":")
    ax.set_xlabel("Minggu"); ax.set_ylabel("Rata-rata (skala)")
    ax.set_title(f"Forecasting Tren Perilaku — MSE kehadiran: {hasil['mse_k']:.5f}")
    ax.legend()   # *** ERROR RUNTIME #9: ejaan metode legend salah ***
    # CLUE #9: metode menampilkan legenda di matplotlib ditulis `legend`.
    # Satu huruf tertukar -> "AttributeError: 'Axes' has no 'lengend'".
    fig.tight_layout()
    return simpan_tampil(fig, "09-forecast-tren.png")

def g_forecast_ipk(agg):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(agg["ipk"], agg["ipk_forecast"], s=12, alpha=0.5, color=TEAL)
    lim = [0, 4.2]
    ax.plot(lim, lim, "r--", linewidth=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("IPK rataan minggu (aktual)")
    ax.set_ylabel("IPK prediksi akhir semester (minggu ke-15)")
    ax.set_title("Prediksi IPK per Mahasiswa -> Hasil Siap Forecasting")
    fig.tight_layout()
    return simpan_tampil(fig, "10-forecast-actual.png")

def g_kesimpulan(agg):
    k = agg.groupby("nama_klaster")[["ipk", "ipk_forecast", "kehadiran"]].mean().round(3)
    fig, ax = plt.subplots(figsize=(9, 5))
    k[["ipk", "ipk_forecast"]].plot(kind="bar", ax=ax, color=[NAVY, AMBER], width=0.7)
    ax.set_title("KESIMPULAN — Rekap Klaster & Forecast IPK (diproyeksikan ke depan)")
    ax.set_ylabel("IPK rata-rata"); ax.set_xticklabels(k.index, rotation=20)
    ax.legend(["IPK kini", "IPK forecast akhir"])
    fig.tight_layout()
    return simpan_tampil(fig, "11-kesimpulan.png")

# ====================================================================
def g_korelasi(df):
    """PEMAHAMAN DATA: matriks korelasi antar indikator perilaku (heatmap)."""
    num = df[NUM_COLS].apply(pd.to_numeric, errors="coerce")
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(9, 7.2))
    im = ax.imshow(corr.values, cmap="YlGnBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
    ax.set_title("Matriks Korelasi Antar Indikator Perilaku")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return simpan_tampil(fig, "01b-korelasi-variabel.png", "Korelasi variabel")

def g_missing(df, dfc):
    """PEMBERSIHAN: missing value per kolom + reduksi baris sebelum/sesudah."""
    miss_rows = {c: int(df[c].isna().sum()) for c in NUM_COLS}
    total = len(df); total_miss = sum(miss_rows.values())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    cols = list(miss_rows.keys()); vals = list(miss_rows.values())
    bars = ax.bar(cols, vals, color=RED, alpha=0.85)
    ax.set_title(f"Missing Value per Kolom (total {total_miss:,} sel / {total:,} baris)")
    ax.set_ylabel("Jumlah NaN"); ax.tick_params(axis="x", rotation=45)
    for b, v in zip(bars, vals):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v),
                    ha="center", va="bottom", fontsize=8)
    ax2 = axes[1]
    lbl = ["Raw (ada NaN+outlier)", "Setelah bersih"]
    b2 = ax2.bar(lbl, [total, len(dfc)], color=[NAVY, TEAL])
    ax2.set_title("Baris Data: Sebelum vs Sesudah Pembersihan")
    ax2.set_ylabel("Jumlah baris")
    for i, v in enumerate([total, len(dfc)]):
        ax2.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.suptitle("TAHAP 3 — Missing Value & Reduksi Baris (outlier dibuang)",
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return simpan_tampil(fig, "03b-missing-cleaning.png", "Missing & pembersihan")

def g_fp_klaster(dfc, nama_nama, min_sup=0.04, k=3):
    """ASSOSIASI: top-k frequent itemset per klaster (wajah khas tiap segmen)."""
    data = {}
    for nama in nama_nama:
        sub = dfc[dfc["nama_klaster"] == nama]
        if len(sub) == 0:
            continue
        tr = sub["aktivitas"].map(lambda s: set(
            [x.strip() for x in str(s).split(",") if x.strip()])).tolist()
        f, t = fp_growth(tr, min_support=min_sup)
        top = sorted(f.items(), key=lambda kv: kv[1], reverse=True)[:k]
        data[nama] = ([" + ".join(it) for it, _ in top],
                      [c / t * 100 for _, c in top])
    if not data:
        return None
    klaster = list(data.keys())
    xg = np.arange(len(klaster))
    fig, ax = plt.subplots(figsize=(11, 5.8))
    w = 0.92 / k; m = (k - 1) * w / 2
    for j in range(k):
        vals = [data[n][1][j] if j < len(data[n][1]) else 0 for n in klaster]
        lbls = [data[n][0][j] if j < len(data[n][0]) else "" for n in klaster]
        ax.bar(xg + j * w - m, vals, w, color=PALET[j % len(PALET)],
               label=f"Top ke-{j + 1}")
        for x, v, l in zip(xg, vals, lbls):
            if v > 1:
                ax.text(x + j * w - m, v + 0.6, l, ha="center", fontsize=7)
    ax.set_xticks(xg); ax.set_xticklabels(klaster)
    ax.set_ylabel("Support (%)")
    ax.set_title(f"FP-Growth — Top {k} Frequent Itemset per Klaster "
                 f"(min-sup {min_sup*100:.0f}%)")
    ax.legend()
    fig.tight_layout()
    return simpan_tampil(fig, "07b-fp-per-klaster.png", "FP-Growth per klaster")

# BAGIAN 7 - RANGKUMAN SEMUA HASIL  (ditampilkan di akhir program)
# ====================================================================
def _pecah_aktivitas(s):
    return set(x.strip() for x in str(s).split(",") if x.strip())

def rangkuman_final(df, dfc, agg, best_k, mask_out, info,
                    total_tr, freq, rules, hasil, rekap, segmen_terbaik,
                    min_sup=0.03, min_conf=0.45):
    """Cetak rekap LENGKAP semua hasil analisis dlm satu blok:
    ingest, outlier, pembersihan, clustering, FP-Growth, forecasting, kesimpulan."""
    banner("RANGKUMAN SEMUA HASIL ANALISIS (LENGKAP)")

    n_mhs = df["id_mahasiswa"].nunique()
    n_ming = int(df["minggu"].max())
    out_tot = int(mask_out.sum()); out_pct = mask_out.mean() * 100

    # ---- [1] INGESTI ----
    print("\n[1] DATA INGESTI / EKSTRAKSI")
    print(f"    baris raw    : {len(df):,} (mahasiswa x minggu)")
    print(f"    mahasiswa    : {n_mhs:,} mahasiswa")
    print(f"    periode      : {n_ming} minggu/semester")
    print(f"    kolom        : {', '.join(df.columns)}")
    print(f"    sumber       : {CSV_PATH}")

    # ---- [2] OUTLIER ----
    print("\n[2] DETEKSI ANOMALI / OUTLIER  (IQR + Z-Score)")
    print(f"    total baris outlier : {out_tot:,} ({out_pct:.2f}%) dari {len(df):,} baris")
    for c, v in info.items():
        print(f"      {c:<20} outlier={v['n_outlier']:>5}   batas={v['batas']}")

    # ---- [3] PEMBERSIHAN ----
    print("\n[3] PEMBERSIHAN DATA (missing value + buang outlier)")
    print(f"    sebelum       : {len(df):,} baris")
    print(f"    sesudah       : {len(dfc):,} baris (dihilangkan {len(df)-len(dfc):,} baris, "
          f"{(len(df)-len(dfc))/len(df)*100:.2f}%)")

    # ---- [4] CLUSTERING ----
    print("\n[4] CLUSTERING  (K-Means, elbow)")
    print(f"    k optimal (elbow) : {best_k} klaster")
    ringkas = agg.groupby("nama_klaster")[[
        "ipk", "kehadiran", "jam_belajar", "nilai_tugas"]].mean().round(3)
    ukuran = agg["nama_klaster"].value_counts().rename("jumlah")
    print("    ringkasan klaster (jumlah + rata-rata indikator):")
    print(pd.concat([ukuran, ringkas], axis=1).to_string())

    # ---- [5] FP-GROWTH ----
    print("\n[5] FP-GROWTH  (pola asosiasi aktivitas)")
    print(f"    transaksi                 : {total_tr:,}")
    print(f"    frequent itemset (support>={min_sup*100:.0f}%) : {len(freq):,}")
    for t, c in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:5]:
        print(f"      {{ {', '.join(t)} }} -> support {(c/total_tr*100):.2f}%")
    print(f"    aturan asosiasi (conf>={min_conf*100:.0f}%)  : {len(rules)} aturan; top 5:")
    for r in rules[:5]:
        print(f"      [{r['antecedent']}] -> [{r['consequent']}]  "
              f"conf={r['confidence']:.1%} lift={r['lift']:.2f}")
    print("    pola khas per klaster (top 3):")
    for nama in agg["nama_klaster"].unique():
        sub = dfc[dfc["nama_klaster"] == nama]
        if len(sub) == 0:
            continue
        tr = sub["aktivitas"].map(_pecah_aktivitas).tolist()
        f, t = fp_growth(tr, min_support=0.04)
        ktop = sorted(f.items(), key=lambda kv: kv[1], reverse=True)[:3]
        pola = "; ".join(f"{{{', '.join(k)}}}({(c/t*100):.0f}%)" for k, c in ktop)
        print(f"      {nama:<14}: {pola}")

    # ---- [6] FORECASTING ----
    print("\n[6] FORECASTING  (time series + regresi per mahasiswa)")
    print(f"    MSE validasi (kehadiran)          : {hasil['mse_k']:.5f}")
    print("    prediksi 2 minggu ke depan:")
    for m, kk, bb in zip(hasil["minggu_for"], hasil["kehadiran_for"],
                         hasil["jam_belajar_for"]):
        print(f"      Minggu {m}: kehadiran ≈ {kk*100:.1f}%  |  jam belajar ≈ {bb:.1f} jam")

    # ---- [7] KESIMPULAN ----
    print("\n[7] KESIMPULAN / REKAP FINAL")
    print("    rekap IPK per klaster (kini vs forecast akhir semester):")
    print(rekap.to_string())
    print(f"    segmen paling berpotensi (IPK forecast tertinggi): {segmen_terbaik}")
    print(f"    semua grafik & CSV tersimpan di: {HASIL_DIR}")

# ====================================================================
# MAIN
# ====================================================================
def main():
    banner("PRAKTIKUM 10 — ANALISA PERILAKU MAHASISWA (Data Mining)")

    # ---------- TAHAP 1 : INGESTI (ekstraksi data) ----------
    banner("TAHAP 1 — EKSTRAKSI / INGESTI DATA")
    if not os.path.exists(CSV_PATH):
        banner("> Membuat data simulasi data_prilaku.csv ...")
        df_raw = buat_data()
        df_raw.to_csv(CSV_PATH, index=False)
        print(f"> File dibuat: {CSV_PATH}")
# *** ERROR RUNTIME #3 (baca file) ***
# Proses INGESTI di atas baru saja MENULIS file ke variabel CSV_PATH
# (lihat blok `if not os.path.exists(CSV_PATH)`). Tapi baris pembacaan
# di bawah MEMBACA nama file yang BERBEDA huruf/dgn referensi itu.
# Python akan gagal dgn "FileNotFoundError". Cocokkan nama file yg dibaca
# dgn nama yg benar2 dibuat (data_prilaku.csv, lihat var CSV_PATH).
    df = pd.read_csv(CSV_PATH)
    df["id_mahasiswa"] = df["id_mahasiswa"].astype(str)
    print(f"> Jumlah baris        : {len(df):,} (mahasiswa x minggu)")
    print(f"> Jumlah mahasiswa    : {df['id_mahasiswa'].nunique():,}")
    print(f"> Jumlah minggu       : {int(df['minggu'].max())} minggu/semester")
    print(f"> Kolom               : {list(df.columns)}")
    print("> 5 baris pertama:")
# *** ERROR SINTALS #3 ***
# Panggilan `print(...)` di bawah TIDAK SEIMBANG kurungnya: ada SATU
# kurung tutup yang kurang. Python butuh setiap `(` punya pasangan `)`.
    print(df.head().to_string(index=False))
    p1 = g_data_masuk(df); print(f"> Grafik : {p1}")
    p1b = g_korelasi(df); print(f"> Grafik : {p1b}")

    # ---------- TAHAP 2 : DETEKSI ANOMALI / OUTLIER ----------
    banner("TAHAP 2 — DETEKSI ANOMALI / OUTLIER (IQR + Z-Score)")
    mask_out, info = deteksi_outlier(df, NUM_COLS)
    print("  Kolom                Outlier   Batas wajar [Q1-1.5IQR, Q3+1.5IQR]")
    for c, v in info.items():
        print(f"  {c:<22}  {v['n_outlier']:>5}      {v['batas']}")
    print(f"> Total baris terdeteksi outlier: {int(mask_out.sum()):,} "
          f"({mask_out.mean()*100:.2f}%)")
    p2 = g_outlier(df, mask_out, info); print(f"> Grafik : {p2}")

    # ---------- TAHAP 3 : PEMBERSIHAN ----------
    banner("TAHAP 3 — PEMBERSIHAN DATA (missing value + buang outlier)")
    dfc = df.dropna(subset=NUM_COLS).copy()
    mask_c, _ = deteksi_outlier(dfc, NUM_COLS)
    dfc = dfc[~mask_c].copy()
    print(f"> Setelah drop missing value + outlier: {len(dfc):,} baris "
          f"(dari {len(df):,})")
    print(f"> Anomali dibersihkan: {len(df)-len(dfc):,} baris "
          f"({(len(df)-len(dfc))/len(df)*100:.2f}%)")
    p3 = g_bersih(df, dfc); print(f"> Grafik : {p3}")
    p3b = g_missing(df, dfc); print(f"> Grafik : {p3b}")

    # ---------- TAHAP 4 : CLUSTERING ----------
    banner("TAHAP 4 — CLUSTERING PERILAKU MAHASISWA (K-Means)")
    agg, km, ks, sse, best_k, label_nama = klaster_mahasiswa(dfc)
    p4 = g_elbow(ks, sse)
    print(f"> Optimal k (elbow)   : {best_k}")
    print("> Ringkasan klaster (rata-rata):")
    rg = agg.groupby("nama_klaster")[["ipk", "kehadiran", "jam_belajar",
                                      "nilai_tugas"]].mean().round(3)
    print(rg.to_string())
    p5 = g_cluster(agg, best_k); print(f"> Grafik : {p5}")
    p6 = g_profil(agg); print(f"> Grafik : {p6}")

    # ---------- TAHAP 5 : FP-GROWTH ----------
    banner("TAHAP 5 — FP-GROWTH (pola asosiasi aktivitas per klaster)")
    # peta setiap minggu -> klaster mahasiswanya
    label_map = dict(zip(agg["id_mahasiswa"], agg["nama_klaster"]))
    dfc = dfc.merge(agg[["id_mahasiswa", "nama_klaster"]], on="id_mahasiswa",
                    how="left")
    MIN_SUP = 0.03; MIN_CONF = 0.45
    transaksi = dfc["aktivitas"].map(lambda s: set(
        [x.strip() for x in str(s).split(",") if x.strip()])).tolist()
    freq, total = fp_growth(transaksi, min_support=MIN_SUP)
    rules = generate_rules(freq, min_conf=MIN_CONF, total=total)
    print(f"> Jumlah transaksi (minggu-mahasiswa) : {total:,}")
    print(f"> Periode transaksi            : {len(transaksi):,}")
    print(f"  Frequent itemset (support ≥ {MIN_SUP*100:.0f}%): {len(freq):,} itemset")
    top = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:8]
    for t, c in top:
        print(f"    {{ {', '.join(t)} }}  -> support {(c/total*100):.2f}%")
    print(f"> Aturan asosiasi (confidence ≥ {MIN_CONF*100:.0f}%): {len(rules)} aturan")
    for r in rules[:8]:
        print(f"    [{r['antecedent']}] -> [{r['consequent']}]   "
              f"conf={r['confidence']:.1%} lift={r['lift']:.2f}")
    p7 = g_fpgrowth(freq, total); print(f"> Grafik : {p7}")
    p8 = g_rules(rules, total); print(f"> Grafik : {p8}")

    # FP-Growth PER KLASTER (wajah spesifik tiap segmen)
    _klaster_nama = list(agg["nama_klaster"].unique())
    print("\n> Pola khas FP-Growth per klaster (top 3 itemset):")
    for nama in _klaster_nama:
        sub = dfc[dfc["nama_klaster"] == nama]
        if len(sub) == 0:
            continue
        tr = sub["aktivitas"].map(lambda s: set(
            [x.strip() for x in str(s).split(",") if x.strip()])).tolist()
        f, t = fp_growth(tr, min_support=0.04)
        ktop = sorted(f.items(), key=lambda kv: kv[1], reverse=True)[:3]
        pola = "; ".join(f"{{{', '.join(k)}}}({(c/t*100):.0f}%)" for k, c in ktop)
        print(f"    {nama:<14}: {pola}")
    p8b = g_fp_klaster(dfc, _klaster_nama)
    if p8b:
        print(f"> Grafik : {p8b}")
    # simpan rules
    pd.DataFrame(rules).to_csv(os.path.join(HASIL_DIR, "aturan_asosiasi.csv"),
                               index=False)
    print(f"> CSV aturan : {os.path.join(HASIL_DIR, 'aturan_asosiasi.csv')}")

    # ---------- TAHAP 6 : FORECASTING ----------
    banner("TAHAP 6 — FORECASTING (prediksi ke depan & prediksi IPK akhir)")
    hasil = forecasting_tren(dfc)
    print(f"> Forecast 2 minggu berikutnya:")
    for m, kk, bb in zip(hasil["minggu_for"], hasil["kehadiran_for"],
                         hasil["jam_belajar_for"]):
        print(f"    Minggu {m}: kehadiran ≈ {kk*100:.1f}%  |  jam belajar ≈ {bb:.1f} jam")
    print(f"> MSE validasi (kehadiran minggu 1..{int(dfc['minggu'].max())}): "
          f"{hasil['mse_k']:.5f}")
    p9 = g_forecast_tren(hasil); print(f"> Grafik : {p9}")

    ipk_for = forecast_ipk_per_mahasiswa(dfc)
    agg = agg.set_index("id_mahasiswa")
    agg["ipk_forecast"] = ipk_for.reindex(agg.index).values
    agg = agg.reset_index()
    p10 = g_forecast_ipk(agg); print(f"> Grafik : {p10}")

    # ---------- TAHAP 7 : KESIMPULAN ----------
    banner("TAHAP 7 — KESIMPULAN (rekap klaster & hasil siap forecasting)")
    print("> Rekap IPK per klaster (kini vs forecast akhir):")
    rekap = agg.groupby("nama_klaster")[["ipk", "ipk_forecast"]].mean().round(3)
    print(rekap.to_string())
    segmen_terbaik = rekap["ipk_forecast"].idxmax()
    print(f"\n> Segmen paling berpotensi (IPK forecast tertinggi): {segmen_terbaik}")
    print("> Kesimpulan: hasil clustering + aturan FP-Growth + model "
          "forecasting ini\n  siap dipakai untuk memprediksi performa/risiko "
          "mahasiswa ke depan.")
    agg.to_csv(os.path.join(HASIL_DIR, "hasil_klaster_forecast.csv"), index=False)
    p11 = g_kesimpulan(agg); print(f"> Grafik : {p11}")
    print(f"> CSV hasil: {os.path.join(HASIL_DIR, 'hasil_klaster_forecast.csv')}")

    # ---------- TAHAP 8 : TAMPILKAN SEMUA HASIL ----------
    rangkuman_final(df, dfc, agg, best_k, mask_out, info, total, freq, rules,
                    hasil, rekap, segmen_terbaik)

    # ---------- TAHAP 9 : FORECASTING FILE KEDUA ----------
    forecasting_mahasiswa_baru(dfc)

    tampilkan_semua()

    print("\n" + "=" * 70)
    print("  SELESAI — semua grafik & CSV tersimpan di skrip/hasil/")
    print("=" * 70)



# ====================================================================
# BAGIAN 9 - FORECASTING FILE KEDUA (forcasting_mahasiswa.csv)
# Prediksi: ipk, lama_studi_semester, lulus_tepat_waktu
# ====================================================================
def forecasting_mahasiswa_baru(dfc):
    """Baca forcasting_mahasiswa.csv dan prediksi ipk, lama_studi_semester,
    serta lulus_tepat_waktu menggunakan model regresi dari data bersih Tahap 3."""
    kandidat = [
        os.path.join(BASE_DIR, "forcasting_mahasiswa.csv"),
        os.path.join(BASE_DIR, "forecasting_mahasiswa.csv"),
    ]
    path_csv2 = next((p for p in kandidat if os.path.exists(p)), None)
    if path_csv2 is None:
        print("\n> [info] File forcasting_mahasiswa.csv tidak ditemukan di:", BASE_DIR)
        return None

    banner("TAHAP 9 — FORECASTING MAHASISWA BARU (forcasting_mahasiswa.csv)")
    df2 = pd.read_csv(path_csv2)
    print(f"> File dibaca : {os.path.basename(path_csv2)} ({len(df2)} mahasiswa)")

    # Pemetaan fitur forcasting_mahasiswa.csv ke skala fitur data_prilaku.csv
    df_feat = pd.DataFrame({
        "kehadiran": (df2["tingkat_kehadiran_persen"] / 100.0).clip(0, 1),
        "jam_belajar": (df2["studi_jam_per_minggu"] / 7.0).clip(0, 12),
        "jam_sosial": df2["jam_sosmed_per_hari"].clip(0, 8),
        "jam_tidur": df2["jam_tidur_per_malam"].clip(4, 10),
        "nilai_tugas": (
            0.25 * df2["nilai_kuis_rata"]
            + 0.25 * df2["nilai_uts"]
            + 0.30 * df2["nilai_uas"]
            + 0.20 * df2["persentase_tugas_dikumpulkan"]
        ).clip(0, 100),
    })

    # Latih model LinearRegression pada data bersih (dfc) untuk prediksi IPK
    fitur_cols = ["kehadiran", "jam_belajar", "jam_sosial", "jam_tidur", "nilai_tugas"]
    model_ipk = LinearRegression().fit(dfc[fitur_cols].values, dfc["ipk"].values)
    r2_ipk = model_ipk.score(dfc[fitur_cols].values, dfc["ipk"].values)
    ipk_pred = np.clip(model_ipk.predict(df_feat[fitur_cols].values), 0.0, 4.0).round(2)
    print(f"> Model regresi IPK (fitur irisan) R² : {r2_ipk:.4f}")

    # Estimasi lama_studi_semester (standar S1 = 8 semester)
    # Catatan: data_prilaku.csv tidak memiliki label historis lama_studi_semester /
    # lulus_tepat_waktu, sehingga estimasi diturunkan dari IPK prediksi & indikator risiko.
    lama_studi = []
    for i, row in df2.iterrows():
        ipk_i = ipk_pred[i]
        keh_i = df_feat.loc[i, "kehadiran"]
        bolos_i = row["bolos_per_bulan"]
        sem_i = int(row["semester"])
        delay = 0
        if ipk_i < 2.2:
            delay += 3
        elif ipk_i < 2.6:
            delay += 2
        elif ipk_i < 3.0:
            delay += 1
        if keh_i < 0.65 or bolos_i >= 5:
            delay += 1
        if row["nilai_uas"] < 45:
            delay += 1
        lama_studi.append(max(8, sem_i, min(14, 8 + delay)))

    hasil_df = df2[["nim", "gender", "prodi", "semester"]].copy()
    hasil_df["ipk"] = ipk_pred
    hasil_df["lama_studi_semester"] = lama_studi
    hasil_df["lulus_tepat_waktu"] = (hasil_df["lama_studi_semester"] <= 8).astype(int)
    hasil_df["status_lulus"] = np.where(
        hasil_df["lulus_tepat_waktu"] == 1, "Tepat Waktu", "Berisiko Terlambat"
    )

    print("\n> HASIL FORECASTING:")
    print(hasil_df.to_string(index=False))

    out_csv = os.path.join(HASIL_DIR, "hasil_forecasting_mahasiswa.csv")
    hasil_df.to_csv(out_csv, index=False)
    print(f"\n> CSV forecasting tersimpan : {out_csv}")

    # Visualisasi hasil forecasting mahasiswa baru
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    labels = hasil_df["nim"].astype(str)
    warna_lulus = [TEAL if v == 1 else RED for v in hasil_df["lulus_tepat_waktu"]]

    axes[0].bar(labels, hasil_df["ipk"], color=NAVY, alpha=0.88)
    axes[0].axhline(3.0, color=AMBER, linestyle="--", linewidth=1, label="Batas 3.00")
    axes[0].set_ylim(0, 4.2)
    axes[0].set_title("Forecasting IPK per NIM")
    axes[0].set_ylabel("IPK Prediksi")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend()
    for i, v in enumerate(hasil_df["ipk"]):
        axes[0].text(i, v + 0.06, f"{v:.2f}", ha="center", fontsize=8)

    axes[1].bar(labels, hasil_df["lama_studi_semester"], color=warna_lulus, alpha=0.88)
    axes[1].axhline(8, color=TEAL, linestyle="--", linewidth=1, label="Target tepat waktu (8 sem)")
    axes[1].set_ylim(0, 15.5)
    axes[1].set_title("Estimasi Lama Studi (Hijau=Tepat, Merah=Terlambat)")
    axes[1].set_ylabel("Semester")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend()
    for i, v in enumerate(hasil_df["lama_studi_semester"]):
        axes[1].text(i, v + 0.25, f"{v} sem", ha="center", fontsize=8)

    fig.suptitle("TAHAP 9 — FORECASTING MAHASISWA BARU (forcasting_mahasiswa.csv)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    simpan_tampil(fig, "12-forecasting-mahasiswa.png", "Forecasting mahasiswa baru")
    return hasil_df

if __name__ == "__main__":
    main()