#!/usr/bin/env python3
"""Prepare the original UAV-VisLoc release for zero-shot image retrieval.

The original release contains UAV trajectories, one large satellite GeoTIFF
per site, per-frame coordinates, and a CSV describing each satellite map's
geographic extent. This script converts it into the numeric-class layout used
by the local DINO DTF-RCV-NDC retrieval code:

    <output>/test/query_drone/<label>/uav.jpg
    <output>/test/gallery_satellite/<label>/satellite.png
    <output>/metadata.csv

The default "anchor" protocol makes one satellite crop centered at every
selected UAV coordinate. It is intended for pipeline validation. Since nearby
anchors can depict the same place, final reporting should use the companion
geodesic evaluator rather than treating every non-identical label as a wholly
incorrect location.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from tqdm import tqdm


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LAT_ALIASES = ("latitude", "lat", "gps_latitude", "center_latitude")
LON_ALIASES = ("longitude", "lon", "lng", "gps_longitude", "center_longitude")
HEIGHT_ALIASES = ("height", "altitude", "alt", "shooting_height")
HEADING_ALIASES = ("phi", "heading", "yaw", "kappa")
FILE_ALIASES = ("filename", "file", "image", "imagename", "image_name", "name")


@dataclass(frozen=True)
class FrameRecord:
    site: str
    order: int
    filename: str
    image_path: Path
    latitude: float
    longitude: float
    height: float | None
    heading: float | None


@dataclass(frozen=True)
class GeoExtent:
    latitude_min: float
    latitude_max: float
    longitude_min: float
    longitude_max: float


def canonical(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def parse_sites(value: str) -> set[str] | None:
    values = {part.strip().zfill(2) for part in value.split(",") if part.strip()}
    return values or None


def sniff_rows(path: Path) -> list[list[str]]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    return [
        [cell.strip() for cell in row]
        for row in csv.reader(text.splitlines(), delimiter=delimiter)
        if any(cell.strip() for cell in row)
    ]


def resolve_dataset_root(root: Path) -> Path:
    root = root.expanduser().resolve()
    candidates = [root]
    candidates.extend(path for path in root.rglob("*") if path.is_dir())
    for candidate in candidates:
        names = {canonical(path.name) for path in candidate.glob("*.csv")}
        numeric_sites = [
            path for path in candidate.iterdir()
            if path.is_dir() and path.name.isdigit()
        ] if candidate.is_dir() else []
        if numeric_sites and any("satellite" in name and "range" in name for name in names):
            return candidate
    raise FileNotFoundError(
        f"Cannot locate the UAV-VisLoc root below {root}. Expected numeric site "
        "folders and satellite_coordinates_range.csv."
    )


def find_range_csv(root: Path) -> Path:
    candidates = sorted(root.glob("*.csv"))
    for path in candidates:
        name = canonical(path.name)
        if "satellite" in name and ("range" in name or "coordinate" in name):
            return path
    raise FileNotFoundError(f"Satellite coordinate-range CSV not found in {root}")


def numeric_values(row: Iterable[str]) -> list[float]:
    values = []
    for cell in row:
        try:
            values.append(float(cell))
        except ValueError:
            continue
    return values


def plausible_lat_lon_pairs(values: list[float]) -> list[tuple[float, float]]:
    pairs = []
    for index in range(len(values) - 1):
        lat, lon = values[index], values[index + 1]
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            # UAV-VisLoc's original 11 sites are in China. Requiring a
            # meaningful longitude also avoids confusing dates/headings with GPS.
            if abs(lon) >= 60.0:
                pairs.append((lat, lon))
    return pairs


def infer_site_from_cells(cells: list[str]) -> str | None:
    for cell in cells:
        match = re.search(r"satellite[_\s-]*0*([0-9]{1,2})", cell, re.I)
        if match:
            return match.group(1).zfill(2)
        match = re.fullmatch(r"\s*0*([0-9]{1,2})\s*", cell)
        if match:
            return match.group(1).zfill(2)
    return None


def load_extents(path: Path) -> dict[str, GeoExtent]:
    coordinates: dict[str, list[tuple[float, float]]] = {}
    current_site: str | None = None
    for row in sniff_rows(path):
        site = infer_site_from_cells(row) or current_site
        if site is None:
            continue
        pairs = plausible_lat_lon_pairs(numeric_values(row))
        if not pairs:
            continue
        current_site = site
        coordinates.setdefault(site, []).extend(pairs)
    extents = {}
    for site, pairs in coordinates.items():
        latitudes = [pair[0] for pair in pairs]
        longitudes = [pair[1] for pair in pairs]
        if max(latitudes) <= min(latitudes) or max(longitudes) <= min(longitudes):
            continue
        extents[site] = GeoExtent(
            min(latitudes), max(latitudes), min(longitudes), max(longitudes)
        )
    if not extents:
        raise RuntimeError(
            f"Could not parse geographic extents from {path}. Run with "
            "--inspect_only and inspect the printed CSV rows."
        )
    return extents


def header_index(header: list[str], aliases: tuple[str, ...]) -> int | None:
    normalized = [canonical(value) for value in header]
    for alias in aliases:
        alias = canonical(alias)
        if alias in normalized:
            return normalized.index(alias)
    for index, value in enumerate(normalized):
        if any(alias in value for alias in aliases):
            return index
    return None


def image_lookup(drone_root: Path) -> dict[str, Path]:
    return {
        path.name.lower(): path
        for path in drone_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def parse_site_frames(site_dir: Path) -> list[FrameRecord]:
    site = site_dir.name.zfill(2)
    csv_candidates = [
        path for path in site_dir.glob("*.csv")
        if canonical(path.stem) in {canonical(site), str(int(site))}
    ]
    if not csv_candidates:
        csv_candidates = sorted(site_dir.glob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"No per-frame CSV in {site_dir}")
    rows = sniff_rows(csv_candidates[0])
    if not rows:
        raise RuntimeError(f"Empty metadata CSV: {csv_candidates[0]}")

    drone_candidates = [site_dir / "drone", site_dir / "Drone"]
    drone_root = next((path for path in drone_candidates if path.is_dir()), None)
    if drone_root is None:
        drone_root = next(
            (path for path in site_dir.iterdir() if path.is_dir() and "drone" in path.name.lower()),
            None,
        )
    if drone_root is None:
        raise FileNotFoundError(f"Drone image folder not found in {site_dir}")
    lookup = image_lookup(drone_root)

    header = rows[0]
    file_idx = header_index(header, FILE_ALIASES)
    lat_idx = header_index(header, LAT_ALIASES)
    lon_idx = header_index(header, LON_ALIASES)
    height_idx = header_index(header, HEIGHT_ALIASES)
    heading_idx = header_index(header, HEADING_ALIASES)
    has_header = file_idx is not None and lat_idx is not None and lon_idx is not None
    data_rows = rows[1:] if has_header else rows

    records = []
    for order, row in enumerate(data_rows):
        if has_header:
            if max(file_idx, lat_idx, lon_idx) >= len(row):
                continue
            filename = row[file_idx]
            try:
                latitude = float(row[lat_idx])
                longitude = float(row[lon_idx])
            except ValueError:
                continue
            height = (
                float(row[height_idx])
                if height_idx is not None and height_idx < len(row) and row[height_idx]
                else None
            )
            heading = (
                float(row[heading_idx])
                if heading_idx is not None and heading_idx < len(row) and row[heading_idx]
                else None
            )
        else:
            filename = next(
                (
                    cell for cell in row
                    if Path(cell).suffix.lower() in IMAGE_SUFFIXES
                    or cell.lower() in lookup
                ),
                row[0],
            )
            values = numeric_values(row[1:])
            pairs = plausible_lat_lon_pairs(values)
            if not pairs:
                continue
            latitude, longitude = pairs[0]
            pair_start = next(
                index for index in range(len(values) - 1)
                if values[index] == latitude and values[index + 1] == longitude
            )
            height = values[pair_start + 2] if pair_start + 2 < len(values) else None
            heading = values[pair_start + 3] if pair_start + 3 < len(values) else None

        image = lookup.get(Path(filename).name.lower())
        if image is None:
            stem = Path(filename).stem.lower()
            image = next((path for name, path in lookup.items() if Path(name).stem.lower() == stem), None)
        if image is None:
            continue
        records.append(
            FrameRecord(
                site=site,
                order=order,
                filename=image.name,
                image_path=image,
                latitude=latitude,
                longitude=longitude,
                height=height,
                heading=heading,
            )
        )
    if not records:
        raise RuntimeError(f"No valid image/coordinate rows parsed in {csv_candidates[0]}")
    return records


def find_satellite(site_dir: Path, site: str) -> Path:
    candidates = sorted(
        path for path in site_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )
    preferred = [
        path for path in candidates
        if site in path.stem or f"satellite{int(site)}" in path.stem.lower()
    ]
    if preferred:
        return preferred[0]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No satellite GeoTIFF in {site_dir}")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371008.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    value = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * radius * math.asin(min(1.0, math.sqrt(value)))


def estimate_gsd(extent: GeoExtent, width: int, height: int) -> tuple[float, float]:
    mid_lat = 0.5 * (extent.latitude_min + extent.latitude_max)
    mid_lon = 0.5 * (extent.longitude_min + extent.longitude_max)
    width_m = haversine_m(
        mid_lat, extent.longitude_min, mid_lat, extent.longitude_max
    )
    height_m = haversine_m(
        extent.latitude_min, mid_lon, extent.latitude_max, mid_lon
    )
    return width_m / max(width, 1), height_m / max(height, 1)


def coordinate_to_pixel(
    latitude: float,
    longitude: float,
    extent: GeoExtent,
    width: int,
    height: int,
) -> tuple[float, float]:
    x = (
        (longitude - extent.longitude_min)
        / (extent.longitude_max - extent.longitude_min)
        * (width - 1)
    )
    y = (
        (extent.latitude_max - latitude)
        / (extent.latitude_max - extent.latitude_min)
        * (height - 1)
    )
    return x, y


def crop_with_padding(
    image: Image.Image,
    center_x: float,
    center_y: float,
    crop_width: int,
    crop_height: int,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    left = int(round(center_x - crop_width / 2.0))
    top = int(round(center_y - crop_height / 2.0))
    right = left + crop_width
    bottom = top + crop_height
    clipped = (
        max(0, left),
        max(0, top),
        min(image.width, right),
        min(image.height, bottom),
    )
    canvas = Image.new("RGB", (crop_width, crop_height), color=(0, 0, 0))
    if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
        patch = image.crop(clipped).convert("RGB")
        canvas.paste(patch, (clipped[0] - left, clipped[1] - top))
    return canvas, (left, top, right, bottom)


def materialize_query(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if mode == "symlink":
        destination.symlink_to(source.resolve())
    elif mode == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def uniform_subsample(records: list[FrameRecord], maximum: int) -> list[FrameRecord]:
    if maximum <= 0 or maximum >= len(records):
        return records
    indices = np.rint(np.linspace(0, len(records) - 1, maximum)).astype(int)
    return [records[index] for index in sorted(set(indices.tolist()))]


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser("Prepare UAV-VisLoc anchor retrieval protocol")
    parser.add_argument("--data_root", default="./data/UAV_VisLoc_dataset")
    parser.add_argument("--output_root", default="./data/UAV_VisLoc_Retrieval")
    parser.add_argument("--sites", type=parse_sites, default=None, help="e.g. 03 or 01,03")
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--max_queries", type=int, default=0)
    parser.add_argument("--crop_meters", type=float, default=512.0)
    parser.add_argument("--altitude_adaptive", action="store_true")
    parser.add_argument("--camera_hfov_deg", type=float, default=65.0)
    parser.add_argument("--min_crop_meters", type=float, default=192.0)
    parser.add_argument("--max_crop_meters", type=float, default=1024.0)
    parser.add_argument("--output_size", type=int, default=1024)
    parser.add_argument("--query_link_mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    parser.add_argument("--inspect_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.frame_stride < 1:
        raise ValueError("--frame_stride must be >= 1")
    if args.output_size < 64:
        raise ValueError("--output_size is unexpectedly small")

    root = resolve_dataset_root(Path(args.data_root))
    range_csv = find_range_csv(root)
    extents = load_extents(range_csv)
    site_dirs = sorted(
        path for path in root.iterdir()
        if path.is_dir() and path.name.isdigit()
        and (args.sites is None or path.name.zfill(2) in args.sites)
    )
    print(f"Resolved UAV-VisLoc root: {root}")
    print(f"Range CSV: {range_csv}")
    print(f"Parsed extents: {sorted(extents)}")
    print(f"Selected sites: {[path.name for path in site_dirs]}")
    print("Range CSV preview:")
    for row in sniff_rows(range_csv)[:5]:
        print("  ", row)
    if args.inspect_only:
        for site_dir in site_dirs:
            csv_files = sorted(site_dir.glob("*.csv"))
            print(f"\n[{site_dir.name}] CSV={csv_files[:2]}")
            if csv_files:
                for row in sniff_rows(csv_files[0])[:5]:
                    print("  ", row)
            print("  TIFF:", [path.name for path in site_dir.glob("*.tif*")])
            print("  drone images:", sum(1 for path in site_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES))
        return

    selected: list[FrameRecord] = []
    trajectory_rows: list[dict] = []
    site_satellites: dict[str, Path] = {}
    for site_dir in site_dirs:
        site = site_dir.name.zfill(2)
        if site not in extents:
            print(f"[skip] site {site}: no parsed satellite extent")
            continue
        all_frames = parse_site_frames(site_dir)
        for frame in all_frames:
            trajectory_rows.append({
                "site": frame.site,
                "site_order": frame.order,
                "filename": frame.filename,
                "uav_path": os.fspath(frame.image_path),
                "latitude": f"{frame.latitude:.10f}",
                "longitude": f"{frame.longitude:.10f}",
                "height_m": "" if frame.height is None else f"{frame.height:.4f}",
                "heading_deg": "" if frame.heading is None else f"{frame.heading:.4f}",
            })
        frames = all_frames[:: args.frame_stride]
        selected.extend(frames)
        site_satellites[site] = find_satellite(site_dir, site)
        print(f"[site {site}] selected frames={len(frames)}, satellite={site_satellites[site]}")
    selected = uniform_subsample(selected, args.max_queries)
    if not selected:
        raise RuntimeError("No UAV frames selected")

    output = Path(args.output_root).expanduser().resolve()
    query_root = output / "test" / "query_drone"
    gallery_root = output / "test" / "gallery_satellite"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    labels = {}
    next_label = 1

    grouped: dict[str, list[FrameRecord]] = {}
    for record in selected:
        grouped.setdefault(record.site, []).append(record)
    for site, records in grouped.items():
        satellite_path = site_satellites[site]
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(satellite_path) as satellite:
            width, height = satellite.size
            gsd_x, gsd_y = estimate_gsd(extents[site], width, height)
            print(
                f"[site {site}] satellite={width}x{height}, "
                f"derived GSD={gsd_x:.4f}/{gsd_y:.4f} m/px"
            )
            for record in tqdm(records, desc=f"site {site}: satellite anchor crops"):
                key = (record.site, record.filename.lower())
                label = labels.setdefault(key, next_label)
                if label == next_label:
                    next_label += 1
                meters = args.crop_meters
                if args.altitude_adaptive and record.height is not None:
                    meters = 2.0 * abs(record.height) * math.tan(
                        math.radians(args.camera_hfov_deg) / 2.0
                    )
                    meters = min(max(meters, args.min_crop_meters), args.max_crop_meters)
                crop_width = max(32, int(round(meters / gsd_x)))
                crop_height = max(32, int(round(meters / gsd_y)))
                center_x, center_y = coordinate_to_pixel(
                    record.latitude,
                    record.longitude,
                    extents[site],
                    width,
                    height,
                )
                patch, bounds = crop_with_padding(
                    satellite, center_x, center_y, crop_width, crop_height
                )
                patch = patch.resize(
                    (args.output_size, args.output_size), Image.Resampling.LANCZOS
                )
                query_destination = query_root / f"{label:06d}" / record.image_path.name
                satellite_destination = gallery_root / f"{label:06d}" / "satellite.png"
                if args.overwrite or not query_destination.exists():
                    materialize_query(record.image_path, query_destination, args.query_link_mode)
                satellite_destination.parent.mkdir(parents=True, exist_ok=True)
                if args.overwrite or not satellite_destination.is_file():
                    patch.save(satellite_destination, compress_level=3)
                rows.append({
                    "label": label,
                    "site": site,
                    "site_order": record.order,
                    "filename": record.filename,
                    "uav_path": os.fspath(record.image_path),
                    "query_path": os.fspath(query_destination),
                    "satellite_path": os.fspath(satellite_destination),
                    "latitude": f"{record.latitude:.10f}",
                    "longitude": f"{record.longitude:.10f}",
                    "height_m": "" if record.height is None else f"{record.height:.4f}",
                    "heading_deg": "" if record.heading is None else f"{record.heading:.4f}",
                    "crop_meters": f"{meters:.3f}",
                    "satellite_center_x": f"{center_x:.3f}",
                    "satellite_center_y": f"{center_y:.3f}",
                    "crop_left": bounds[0],
                    "crop_top": bounds[1],
                    "crop_right": bounds[2],
                    "crop_bottom": bounds[3],
                    "gsd_x_m": f"{gsd_x:.6f}",
                    "gsd_y_m": f"{gsd_y:.6f}",
                })

    write_csv(output / "metadata.csv", rows)
    write_csv(output / "trajectory_frames.csv", trajectory_rows)
    config = vars(args).copy()
    config.update({
        "data_root": os.fspath(root),
        "output_root": os.fspath(output),
        "sites": sorted(args.sites) if args.sites else "all",
        "selected_queries": len(rows),
        "protocol": "query-coordinate-centered satellite anchor gallery",
        "warning": (
            "Nearby anchors may overlap. Report geodesic-radius metrics in "
            "addition to exact-label retrieval."
        ),
    })
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=True, indent=2)
    print(f"\nPrepared {len(rows)} query/gallery anchors")
    print(f"Dataset root: {output}")
    print(f"Metadata: {output / 'metadata.csv'}")


if __name__ == "__main__":
    main()
