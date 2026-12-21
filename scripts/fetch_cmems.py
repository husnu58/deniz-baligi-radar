"""Deniz Balığı Radar — Copernicus Marine verisini marine.json dosyasına yazar.

Her mera için en yakın deniz hücresinden şunlar alınır:
  • saatlik yüzey akıntısı (hız, yön)       — uo, vo
  • saatlik deniz suyu sıcaklığı            — thetao
  • saatlik tuzluluk                         — so
  • son günlük klorofil (plankton) değeri   — CHL (uydu gözlemi, 1 km)
Fiziksel veriler için Marmara/Boğaz 500 m modeli ile Karadeniz 2.5 km modeli
birlikte açılır. Kuzey Boğaz (Karadeniz çıkışı) meralarında 2.5 km modeli,
diğerlerinde 500 m modeli önce denenir; biri o mera için deniz hücresi
bulamazsa diğerine geçilir.

GitHub Actions'ta 6 saatte bir çalışır. Gerekli ortam değişkenleri:
  COPERNICUSMARINE_SERVICE_USERNAME, COPERNICUSMARINE_SERVICE_PASSWORD
"""
import json
import math
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import copernicusmarine

# index.html içindeki SPOTS listesiyle AYNI SIRADA olmalı (sayfa sıra numarasıyla eşleştirir).
SPOTS = [
    (41.1675, 29.0565),  # 0 Sarıyer Sahil
    (41.1385, 29.0590),  # 1 Tarabya Koyu
    (41.1050, 29.0560),  # 2 Emirgan Sahil
    (41.0850, 29.0560),  # 3 Rumelihisarı
    (41.0770, 29.0440),  # 4 Bebek Sahil
    (41.0680, 29.0445),  # 5 Arnavutköy
    (41.0560, 29.0335),  # 6 Kuruçeşme
    (41.0472, 29.0272),  # 7 Ortaköy
    (41.0330, 28.9935),  # 8 Kabataş - Fındıklı Parkı
    (41.0200, 28.9730),  # 9 Galata Köprüsü
    (41.0150, 28.9850),  # 10 Sarayburnu
    (41.0010, 28.9530),  # 11 Yenikapı
    (40.9740, 28.8710),  # 12 Bakırköy Sahil
    (40.9640, 28.7900),  # 13 Florya
    (41.1350, 29.0920),  # 14 Beykoz Sahil
    (41.0990, 29.0650),  # 15 Kanlıca
    (41.0830, 29.0670),  # 16 Anadoluhisarı
    (41.0510, 29.0510),  # 17 Çengelköy Sahil
    (41.0581, 29.0520),  # 18 Üsküdar - Kuleli Önü
    (41.0450, 29.0430),  # 19 Beylerbeyi
    (41.0270, 29.0110),  # 20 Üsküdar Şemsipaşa
    (40.9990, 29.0170),  # 21 Haydarpaşa Mendirek
    (40.9810, 29.0230),  # 22 Moda Sahil
    (40.9690, 29.0360),  # 23 Fenerbahçe
    (40.9620, 29.0630),  # 24 Caddebostan
    (40.9530, 29.0950),  # 25 Bostancı İskele
    (40.8860, 29.1870),  # 26 Kartal Sahil
]
NORTH_LAT = 41.13  # bu enlemin kuzeyi "Kuzey Boğaz / Karadeniz çıkışı" sayılır

BOX = dict(minimum_longitude=28.65, maximum_longitude=29.35,
           minimum_latitude=40.80, maximum_latitude=41.35)

# (değişken, [500 m Marmara veri seti adayları], [2.5 km Karadeniz veri seti adayları])
PHYS = {
    "cur": (["uo", "vo"], ["cmems_mod_blk_phy-cur_anfc_mrm-500m_PT1H-i"],
            ["cmems_mod_blk_phy-cur_anfc_2.5km_PT1H-m"]),
    "tem": (["thetao"], ["cmems_mod_blk_phy-tem_anfc_mrm-500m_PT1H-i", "cmems_mod_blk_phy-temp_anfc_mrm-500m_PT1H-i"],
            ["cmems_mod_blk_phy-temp_anfc_2.5km_PT1H-m", "cmems_mod_blk_phy-tem_anfc_2.5km_PT1H-m"]),
    "sal": (["so"], ["cmems_mod_blk_phy-sal_anfc_mrm-500m_PT1H-i"],
            ["cmems_mod_blk_phy-sal_anfc_2.5km_PT1H-m"]),
}
CHL_SET = "cmems_obs-oc_blk_bgc-plankton_nrt_l4-gapfree-multi-1km_P1D"

PHYS_MAX_DEG = 0.06  # fiziksel modelde meradan en fazla ~6 km uzaktaki deniz hücresi
CHL_MAX_DEG = 0.08   # klorofil için ~8 km


def try_open(candidates, variables, start, end, depth=True):
    """Adaylardan açılabilen ilk veri setini döndürür: (ad, xarray.Dataset) ya da (None, None)."""
    for ds_id in candidates:
        kw = dict(dataset_id=ds_id, variables=variables, start_datetime=start, end_datetime=end, **BOX)
        if depth:
            kw.update(minimum_depth=0, maximum_depth=5)
        try:
            ds = copernicusmarine.open_dataset(**kw)
            print(f"Açıldı: {ds_id}")
            return ds_id, ds
        except Exception as exc:
            print(f"[UYARI] Açılamadı: {ds_id} — {str(exc)[:300]}")
    return None, None


def surface(da):
    return da.isel(depth=0) if "depth" in da.dims else da


def nearest_sea(field2d, lat, lon, max_deg):
    """NaN olmayan (deniz) en yakın hücrenin (i, j) indeksini döndürür, yoksa None."""
    vals = field2d.values
    lats = field2d["latitude"].values
    lons = field2d["longitude"].values
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    dist = (lat_grid - lat) ** 2 + ((lon_grid - lon) * math.cos(math.radians(lat))) ** 2
    dist[np.isnan(vals)] = np.inf
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    return (int(i), int(j)) if dist[i, j] <= max_deg ** 2 else None


def local_hours(times):
    """UTC zamanları İstanbul saatine (UTC+3) 'YYYY-MM-DDTHH:00' olarak çevirir.
    Saatlik ortalamalar HH:30'da damgalı gelir; floor ile ait olduğu saate yazılır."""
    ts = pd.to_datetime(times).floor("h") + pd.Timedelta(hours=3)
    return [t.strftime("%Y-%m-%dT%H:00") for t in ts]


def clean(arr, digits):
    return [None if not np.isfinite(x) else round(float(x), digits) for x in arr]


class Source:
    """Bir veri setinin yüzey alanları (belleğe yüklenmiş) ve yerel saatleri."""
    def __init__(self, ds_id, ds, variables):
        self.id = ds_id
        self.fields = {v: surface(ds[v]).load() for v in variables}
        self.times = local_hours(ds["time"].values)

    def series(self, lat, lon):
        first = next(iter(self.fields.values()))
        ij = nearest_sea(first.isel(time=0), lat, lon, PHYS_MAX_DEG)
        if ij is None:
            return None
        return {v: f.values[:, ij[0], ij[1]] for v, f in self.fields.items()}


def main():
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = (now - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S")
    end = (now + timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%S")

    # Fiziksel alanlar: her tür için hem 500 m hem 2.5 km model açılır.
    sources = {}
    for key, (variables, mrm_ids, blk_ids) in PHYS.items():
        pair = {}
        for name, ids in (("mrm", mrm_ids), ("blk", blk_ids)):
            ds_id, ds = try_open(ids, variables, start, end)
            if ds is not None:
                pair[name] = Source(ds_id, ds, variables)
        sources[key] = pair

    # Klorofil: son 5 günün günlük uydu ürünü; en son gün kullanılır.
    chl_id, chl_ds = try_open([CHL_SET], ["CHL"],
                              (now - timedelta(days=5)).strftime("%Y-%m-%dT00:00:00"),
                              now.strftime("%Y-%m-%dT23:59:59"), depth=False)
    chl = None
    if chl_ds is not None:
        chl = surface(chl_ds["CHL"]).load()

    if not any(sources.values()) and chl is None:
        sys.exit("Hiçbir Copernicus veri seti açılamadı (kullanıcı adı/şifre doğru mu?).")

    out = {"updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "Copernicus Marine Service (CMEMS)",
           "datasets": {k: {n: s.id for n, s in p.items()} for k, p in sources.items()},
           "spots": {}}
    if chl_id:
        out["datasets"]["chl"] = chl_id

    for k, (lat, lon) in enumerate(SPOTS):
        order = ("blk", "mrm") if lat >= NORTH_LAT else ("mrm", "blk")
        entry = {}
        for key, pair in sources.items():
            for name in order:
                src = pair.get(name)
                s = src.series(lat, lon) if src else None
                if s is None:
                    continue
                if key == "cur":
                    uu, vv = s["uo"], s["vo"]
                    entry["cur"] = {"t": src.times, "src": name,
                                    "cv": clean(np.sqrt(uu ** 2 + vv ** 2) * 3.6, 2),               # km/s
                                    "cd": clean((np.degrees(np.arctan2(uu, vv)) + 360) % 360, 0)}  # aktığı yön
                elif key == "tem":
                    entry["sst"] = {"t": src.times, "src": name, "v": clean(s["thetao"], 1)}
                else:
                    entry["sal"] = {"t": src.times, "src": name, "v": clean(s["so"], 1)}
                break
        if chl is not None:
            # En son günden geriye doğru, mera yakınında bulut boşluğu olmayan ilk değer
            for ti in range(chl.sizes["time"] - 1, -1, -1):
                day = chl.isel(time=ti)
                ij = nearest_sea(day, lat, lon, CHL_MAX_DEG)
                if ij is not None:
                    entry["chl"] = {"v": round(float(day.values[ij]), 2),
                                    "date": pd.to_datetime(day["time"].values).strftime("%Y-%m-%d")}
                    break
        if entry:
            out["spots"][str(k)] = entry
        print(f"Mera {k}: " + ", ".join(entry.keys()))

    if not out["spots"]:
        sys.exit("Hiçbir mera için deniz hücresi bulunamadı.")
    with open("marine.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"marine.json yazıldı: {len(out['spots'])} mera.")


if __name__ == "__main__":
    main()
