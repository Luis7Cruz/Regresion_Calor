"""
FASE 1 (EXTRACT): Descarga de datos CRUDOS a resolución NATIVA EXACTA de 10.0 m/píxel (Sentinel-2)
con mosaico automático de escenas adyacentes del mismo día (para eliminar cortes de borde orbital).
Fuentes 100% públicas y sin API key (Microsoft Planetary Computer + Open-Meteo).
"""
import os
import time
import requests
import numpy as np
import pandas as pd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import transform, transform_bounds

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_URL  = "https://planetarycomputer.microsoft.com/api/sas/v1/token/"

# 10 escenas sincronizadas sobre 5 ciudades mexicanas (centro lon/lat + zona UTM)
# Ventana exacta: 15,360 m x 15,360 m -> 1536 x 1536 píxeles = EXACTAMENTE 10.0 m/píxel!
SCENES = [
    # (ciudad, fecha_landsat, fecha_s2, center_lon, center_lat, utm_crs)
    ("CDMX",        "2024-02-20", "2024-02-20", -99.133, 19.410, "EPSG:32614"),
    ("CDMX",        "2024-11-26", "2024-11-26", -99.133, 19.410, "EPSG:32614"),
    ("CDMX",        "2025-11-21", "2025-11-21", -99.133, 19.410, "EPSG:32614"),
    ("Monterrey",   "2024-02-02", "2024-02-03", -100.310, 25.685, "EPSG:32614"),
    ("Monterrey",   "2024-06-17", "2024-06-17", -100.310, 25.685, "EPSG:32614"),
    ("Monterrey",   "2025-08-31", "2025-08-31", -100.310, 25.685, "EPSG:32614"),
    ("Guadalajara", "2025-01-26", "2025-01-26", -103.335, 20.675, "EPSG:32613"),
    ("Puebla",      "2025-04-27", "2025-04-27", -98.200, 19.045, "EPSG:32614"),
    ("Puebla",      "2025-12-16", "2025-12-16", -98.200, 19.045, "EPSG:32614"),
    ("Mexicali",    "2024-04-03", "2024-04-04", -115.455, 32.635, "EPSG:32611"),
]

W = H = 1536
PIXEL_SIZE_M = 10.0  # Resolución nativa EXACTA de Sentinel-2 (10 m/píxel -> 15.36 km x 15.36 km)
HALF_EXTENT_M = (W * PIXEL_SIZE_M) / 2.0

sas_cache = {}
def sign_href(href, collection):
    if collection not in sas_cache:
        r = requests.get(SAS_URL + collection, timeout=25)
        r.raise_for_status()
        sas_cache[collection] = r.json()["token"]
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{sas_cache[collection]}"

def bbox_overlap_frac(item_bbox, target_bbox):
    ix0 = max(item_bbox[0], target_bbox[0])
    iy0 = max(item_bbox[1], target_bbox[1])
    ix1 = min(item_bbox[2], target_bbox[2])
    iy1 = min(item_bbox[3], target_bbox[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area = (target_bbox[2] - target_bbox[0]) * (target_bbox[3] - target_bbox[1])
    return inter / max(area, 1e-9)

def get_matching_items(collection, bbox, date_str=None, max_items=3):
    body = {"collections": [collection], "bbox": bbox, "limit": 30}
    if date_str is not None:
        body["datetime"] = f"{date_str}T00:00:00Z/{date_str}T23:59:59Z"
    r = requests.post(STAC_URL, json=body, timeout=30)
    r.raise_for_status()
    feats = r.json().get("features", [])
    if collection == "landsat-c2-l2":
        feats = [f for f in feats if "lwir11" in f["assets"]]
    if not feats:
        raise RuntimeError(f"Sin escenas para {collection} en {date_str}")
    feats.sort(key=lambda f: (-round(bbox_overlap_frac(f["bbox"], bbox), 2), f["properties"].get("eo:cloud_cover", 0)))
    return feats[:max_items]

def get_weather(lat, lon, date_str):
    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat:.4f}&longitude={lon:.4f}&start_date={date_str}&end_date={date_str}"
        f"&daily=temperature_2m_max,relative_humidity_2m_mean,shortwave_radiation_sum,wind_speed_10m_max"
    )
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    d = r.json()["daily"]
    return {
        "temp_max": float(d["temperature_2m_max"][0]),
        "rh_mean": float(d["relative_humidity_2m_mean"][0]),
        "radiation": float(d["shortwave_radiation_sum"][0]),
        "wind_max": float(d["wind_speed_10m_max"][0]),
    }

def read_raw_aligned(href, collection, dst_crs, dst_transform, resampling=Resampling.bilinear):
    for attempt in range(4):
        try:
            signed = sign_href(href, collection)
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF"):
                with rasterio.open(signed) as src:
                    with WarpedVRT(src, crs=dst_crs, transform=dst_transform, width=W, height=H, resampling=resampling) as vrt:
                        return vrt.read(1)
        except Exception:
            if attempt == 3:
                raise
            sas_cache.pop(collection, None)
            time.sleep(2 * (attempt + 1))

def read_mosaic_band(items, asset_key, collection, dst_crs, dst_transform, dtype, resampling=Resampling.bilinear):
    """Lee el mejor tile y, si tiene huecos (valor 0 o NaN por borde orbital), rellena con tiles adyacentes del mismo día."""
    out = read_raw_aligned(items[0]["assets"][asset_key]["href"], collection, dst_crs, dst_transform, resampling).astype(dtype)
    for extra in items[1:]:
        missing = (out == 0) if np.issubdtype(dtype, np.integer) else (~np.isfinite(out))
        if missing.mean() < 0.005:
            break
        nxt = read_raw_aligned(extra["assets"][asset_key]["href"], collection, dst_crs, dst_transform, resampling).astype(dtype)
        out = np.where(missing, nxt, out)
    return out

def run_extract(base_dir=r"C:\workspace\modelado_final\01_descargas"):
    scenes_dir = os.path.join(base_dir, "raw_scenes")
    os.makedirs(scenes_dir, exist_ok=True)

    catalog_rows = []
    weather_rows = []
    dem_cache = {}

    for idx, (city, ls_date, s2_date, clon, clat, utm_crs) in enumerate(SCENES, 1):
        scene_key = f"{city}_{ls_date}"
        out_npz = os.path.join(scenes_dir, f"{scene_key}_raw.npz")

        # Construir bbox UTM exacto de 15,360 m x 15,360 m (10.00 m/px exactos)
        cx_utm, cy_utm = transform("EPSG:4326", utm_crs, [clon], [clat])
        minx, maxx = cx_utm[0] - HALF_EXTENT_M, cx_utm[0] + HALF_EXTENT_M
        miny, maxy = cy_utm[0] - HALF_EXTENT_M, cy_utm[0] + HALF_EXTENT_M
        dst_transform = from_bounds(minx, miny, maxx, maxy, W, H)
        bbox_lonlat = list(transform_bounds(utm_crs, "EPSG:4326", minx, miny, maxx, maxy))

        w_data = get_weather(clat, clon, ls_date)
        weather_rows.append({"scene_key": scene_key, "city": city, "date": ls_date, "lat_center": clat, "lon_center": clon, **w_data})

        if os.path.exists(out_npz):
            print(f"[{idx}/{len(SCENES)}] Ya descargado (10m): {scene_key}", flush=True)
            catalog_rows.append({"scene_key": scene_key, "city": city, "ls_date": ls_date, "s2_date": s2_date, "utm_crs": utm_crs, "pixel_size_m": PIXEL_SIZE_M, "status": "cached"})
            continue

        print(f"[{idx}/{len(SCENES)}] Descargando CRUDOS 10.0 m/px (con mosaico): {scene_key}...", flush=True)
        s2_items = get_matching_items("sentinel-2-l2a", bbox_lonlat, s2_date, max_items=3)
        ls_items = get_matching_items("landsat-c2-l2", bbox_lonlat, ls_date, max_items=3)

        s2_raw = np.stack([
            read_mosaic_band(s2_items, b, "sentinel-2-l2a", utm_crs, dst_transform, np.uint16, Resampling.bilinear)
            for b in ["B02", "B03", "B04", "B08", "B11"]
        ], axis=0)

        lwir_raw = read_mosaic_band(ls_items, "lwir11", "landsat-c2-l2", utm_crs, dst_transform, np.uint16, Resampling.bilinear)
        # QA pixel debe mosaquearse con exactamente el mismo criterio de cobertura de lwir11
        qa_pixel = read_raw_aligned(ls_items[0]["assets"]["qa_pixel"]["href"], "landsat-c2-l2", utm_crs, dst_transform, Resampling.nearest).astype(np.uint16)
        lwir_first = read_raw_aligned(ls_items[0]["assets"]["lwir11"]["href"], "landsat-c2-l2", utm_crs, dst_transform, Resampling.bilinear).astype(np.uint16)
        missing_ls = lwir_first == 0
        for extra in ls_items[1:]:
            if missing_ls.mean() < 0.005:
                break
            qa_nxt = read_raw_aligned(extra["assets"]["qa_pixel"]["href"], "landsat-c2-l2", utm_crs, dst_transform, Resampling.nearest).astype(np.uint16)
            lw_nxt = read_raw_aligned(extra["assets"]["lwir11"]["href"], "landsat-c2-l2", utm_crs, dst_transform, Resampling.bilinear).astype(np.uint16)
            fill = missing_ls & (lw_nxt > 0)
            qa_pixel = np.where(fill, qa_nxt, qa_pixel)
            missing_ls = missing_ls & (~fill)

        if city not in dem_cache:
            dem_items = get_matching_items("cop-dem-glo-30", bbox_lonlat, None, max_items=3)
            dem_raw = read_mosaic_band(dem_items, "data", "cop-dem-glo-30", utm_crs, dst_transform, np.float32, Resampling.bilinear)
            dem_cache[city] = dem_raw
        else:
            dem_raw = dem_cache[city]

        np.savez_compressed(
            out_npz,
            s2_raw=s2_raw,
            lwir_raw=lwir_raw,
            qa_pixel=qa_pixel,
            dem_raw=dem_raw,
            bbox=np.array(bbox_lonlat, dtype=np.float64),
            pixel_size_m=np.array(PIXEL_SIZE_M, dtype=np.float64),
        )

        nodata_pct = float((lwir_raw == 0).mean() * 100)
        cloud_pct  = float((((qa_pixel & ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4))) != 0) & (lwir_raw > 0)).mean() * 100)
        catalog_rows.append({
            "scene_key": scene_key, "city": city, "ls_date": ls_date, "s2_date": s2_date,
            "s2_tiles_used": len(s2_items), "ls_tiles_used": len(ls_items),
            "s2_id": s2_items[0]["id"], "ls_id": ls_items[0]["id"],
            "utm_crs": utm_crs, "pixel_size_m": PIXEL_SIZE_M,
            "ls_nodata_%": round(nodata_pct, 2), "ls_cloud_qa_%": round(cloud_pct, 2),
            "status": "downloaded",
        })
        print(f"  -> {os.path.basename(out_npz)} ({os.path.getsize(out_npz)/1e6:.1f} MB) | sin_cobertura={nodata_pct:.1f}% | nubes_QA={cloud_pct:.1f}%", flush=True)

    pd.DataFrame(catalog_rows).to_csv(os.path.join(base_dir, "raw_catalog.csv"), index=False)
    pd.DataFrame(weather_rows).to_csv(os.path.join(base_dir, "raw_weather.csv"), index=False)
    print(f"\nEXTRACCIÓN 10m COMPLETA: {len(catalog_rows)} escenas crudas en '{base_dir}'", flush=True)

if __name__ == "__main__":
    run_extract()
