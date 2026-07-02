# Bhaskara Vision

AI-driven earth-observation pipeline fusing optical (Sentinel-2) and radar (Sentinel-1)
satellite data for crop type classification, phenological stage mapping, moisture
stress detection, and irrigation advisory generation.

## Pipeline Stages

1. `data_ingestion/` — Pull Sentinel-1/2 tiles via Google Earth Engine for a given AOI + date range
2. `preprocessing/` — Cloud masking, speckle filtering, index computation (NDVI, NDMI, backscatter)
3. `models/` — Crop classification (RF/XGBoost) + phenology stage estimation
4. `advisory_engine/` — Stress index fusion + irrigation recommendation rules
5. `dashboard/` — Frontend visualization (map + stress heatmap + advisory cards)

## Setup

```bash
pip install -r requirements.txt
```

Then fill in `config/credentials.yaml` (see `config/credentials.yaml.example`) with:
- Google Earth Engine project ID
- (Optional) Mapbox token for dashboard basemap

Authenticate Earth Engine once locally:
```bash
earthengine authenticate
```

## Quick Start

```bash
python data_ingestion/fetch_sentinel_data.py --aoi config/sample_aoi.geojson --start 2026-01-01 --end 2026-03-01
```

## Status

🚧 Hackathon build in progress — Team Bhaskara Vision
