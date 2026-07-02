"""
Fetch Sentinel-1 (SAR) and Sentinel-2 (optical) imagery for a given AOI
and date range using Google Earth Engine.

Usage:
    python fetch_sentinel_data.py --aoi ../config/sample_aoi.geojson \
        --start 2026-01-01 --end 2026-03-01 --out ../data/raw

Prereqs:
    - Run `earthengine authenticate` once
    - config/credentials.yaml filled in with your GEE project_id
"""

import argparse
import json
import yaml
import ee


def load_config(path="../config/credentials.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def init_ee(project_id: str):
    ee.Initialize(project=project_id)


def load_aoi(geojson_path: str) -> ee.Geometry:
    with open(geojson_path) as f:
        gj = json.load(f)
    # Supports a single Feature or FeatureCollection with one polygon
    if gj.get("type") == "FeatureCollection":
        coords = gj["features"][0]["geometry"]["coordinates"]
    else:
        coords = gj["geometry"]["coordinates"]
    return ee.Geometry.Polygon(coords)


def get_sentinel2(aoi: ee.Geometry, start: str, end: str, cloud_pct: int = 20):
    """Cloud-filtered, median-composited Sentinel-2 SR collection."""
    return (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        .median()
        .clip(aoi)
    )


def get_sentinel1(aoi: ee.Geometry, start: str, end: str):
    """VV+VH polarized Sentinel-1 GRD, speckle handled downstream."""
    return (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"])
        .median()
        .clip(aoi)
    )


def compute_indices(s2_image: ee.Image) -> ee.Image:
    """NDVI (vegetation vigor) + NDMI (moisture content)."""
    ndvi = s2_image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndmi = s2_image.normalizedDifference(["B8", "B11"]).rename("NDMI")
    return s2_image.addBands([ndvi, ndmi])


def export_to_drive(image: ee.Image, aoi: ee.Geometry, description: str, folder: str):
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=description,
        folder=folder,
        region=aoi,
        scale=10,
        maxPixels=1e13,
    )
    task.start()
    print(f"Started export task: {description} -> Google Drive/{folder}")
    return task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aoi", required=True, help="Path to AOI GeoJSON")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--out", default="bhaskara_vision_exports", help="Drive export folder")
    parser.add_argument("--config", default="../config/credentials.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    init_ee(cfg["google_earth_engine"]["project_id"])

    aoi = load_aoi(args.aoi)

    print("Fetching Sentinel-2 optical composite...")
    s2 = get_sentinel2(aoi, args.start, args.end)
    s2_with_indices = compute_indices(s2)

    print("Fetching Sentinel-1 SAR composite...")
    s1 = get_sentinel1(aoi, args.start, args.end)

    export_to_drive(s2_with_indices, aoi, "sentinel2_indices", args.out)
    export_to_drive(s1, aoi, "sentinel1_sar", args.out)

    print("Done. Check Earth Engine Tasks tab or Google Drive for output.")


if __name__ == "__main__":
    main()
