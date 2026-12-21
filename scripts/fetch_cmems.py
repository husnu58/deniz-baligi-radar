"""Deniz Balığı Radar — Copernicus Marine verisini marine.json dosyasına yazar.

Her mera için en yakın deniz hücresinden saatlik yüzey akıntısı (hız, yön)
ve deniz suyu sıcaklığı alınır. Önce Marmara/Boğaz için 500 m'lik model,
açılamazsa Karadeniz'in 2.5 km'lik modeli kullanılır.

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

BOX = dict(minimum_longitude=28.70, maximum_longitude=29.30,
           minimum_latitude=40.80, maximum_latitude=41.25)
CURRENT_SETS = ["cmems_mod_blk_phy-cur_anfc_mrm-500m_PT1H-i",
                "cmems_mod_blk_phy-cur_anfc_2.5km_PT1H-m"]
TEMP_SETS = [("cmems_mod_blk_phy-tem_anfc_mrm-500m_PT1H-i", "thetao"),
             ("cmems_mod_blk_phy-temp_anfc_2.5km_PT1H-m", "thetao")]
MAX_DIST_DEG = 0.06  # meradan en fazla ~6 km uzaktaki deniz hücresi kabul edilir


def open_first(candidates, variables_for, start, end):
    """Listede açılabilen ilk veri setini döndürür."""
    for item in candidates:
        ds_id, variables = (item, variables_for) if isinstance(item, str) else (item[0], [item[1]])
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=ds_id, variables=variables,
                start_datetime=start, end_datetime=end,
                minimum_depth=0, maximum_depth=3, **BOX)
            print(f"Açıldı: {ds_id}")
            return ds_id, ds
        except Exception as exc:  # bir sonraki veri setini dene
            print(f"Açılamadı: {ds_id} — {str(exc)[:300]}")
    return None, None


def surface(da):
    return da.isel(depth=0) if "depth" in da.dims else da


def nearest_sea(field2d, lat, lon):
    """NaN olmayan (deniz) en yakın hücrenin (i, j) indeksini döndürür."""
    vals = field2d.values
    lats = field2d["latitude"].values
    lons = field2d["longitude"].values
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    dist = (lat_grid - lat) ** 2 + ((lon_grid - lon) * math.cos(math.radians(lat))) ** 2
    dist[np.isnan(vals)] = np.inf
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    return (int(i), int(j)) if dist[i, j] <= MAX_DIST_DEG ** 2 else None


def local_hours(times):
    """UTC zaman dizisini İstanbul saatine (UTC+3) 'YYYY-MM-DDTHH:00' olarak çevirir."""
    # Saatlik ortalamalar HH:30'da damgalı gelir; floor ile ait olduğu saate yazılır.
    ts = pd.to_datetime(times).floor("h") + pd.Timedelta(hours=3)
    return [t.strftime("%Y-%m-%dT%H:00") for t in ts]


def clean(arr, digits):
    return [None if not np.isfinite(x) else round(float(x), digits) for x in arr]


def main():
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = (now - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S")
    end = (now + timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%S")

    cur_id, cur = open_first(CURRENT_SETS, ["uo", "vo"], start, end)
    tem_id, tem = open_first(TEMP_SETS, None, start, end)
    if cur is None and tem is None:
        sys.exit("Hiçbir Copernicus veri seti açılamadı (kullanıcı adı/şifre doğru mu?).")

    out = {"updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "Copernicus Marine Service (CMEMS)",
           "datasets": {"current": cur_id, "temperature": tem_id},
           "spots": {}}

    if cur is not None:
        u = surface(cur["uo"]).load()
        v = surface(cur["vo"]).load()
        cur_times = local_hours(u["time"].values)
    if tem is not None:
        t = surface(tem["thetao"]).load()
        tem_times = local_hours(t["time"].values)

    for k, (lat, lon) in enumerate(SPOTS):
        entry = {}
        if cur is not None:
            ij = nearest_sea(u.isel(time=0), lat, lon)
            if ij:
                uu = u.values[:, ij[0], ij[1]]
                vv = v.values[:, ij[0], ij[1]]
                speed_kmh = np.sqrt(uu ** 2 + vv ** 2) * 3.6
                toward_deg = (np.degrees(np.arctan2(uu, vv)) + 360) % 360  # akıntının aktığı yön
                entry["cur"] = {"t": cur_times, "cv": clean(speed_kmh, 2), "cd": clean(toward_deg, 0)}
        if tem is not None:
            ij = nearest_sea(t.isel(time=0), lat, lon)
            if ij:
                entry["sst"] = {"t": tem_times, "v": clean(t.values[:, ij[0], ij[1]], 1)}
        if entry:
            out["spots"][str(k)] = entry
        print(f"Mera {k}: {'akıntı ' if 'cur' in entry else ''}{'sıcaklık' if 'sst' in entry else ''}".strip())

    if not out["spots"]:
        sys.exit("Hiçbir mera için deniz hücresi bulunamadı.")
    with open("marine.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"marine.json yazıldı: {len(out['spots'])} mera.")


if __name__ == "__main__":
    main()
