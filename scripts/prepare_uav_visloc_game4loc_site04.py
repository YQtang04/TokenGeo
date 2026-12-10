#!/usr/bin/env python3
"""Build a Game4Loc-aligned, fixed-gallery UAV-VisLoc protocol for one site.

The script follows the public Game4Loc UAV-VisLoc preprocessing choices:

* 256 x 256 satellite tiles at the third- and second-finest pyramid levels;
* positives with footprint/tile IoU > 0.39;
* positive-or-semi-positive tiles with IoU > 0.14;
* one localization query for every valid UAV anchor frame.

Unlike the earlier anchor-crop diagnostic, the satellite gallery is generated
independently of individual queries. No query-centered gallery crop is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from PIL import Image
from tqdm import tqdm

import prepare_uav_visloc_retrieval as legacy


TILE_SIZE = 256
POSITIVE_IOU = 0.39
SEMI_IOU = 0.14
EARTH_RADIUS_M = 6378137.0


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def materialize(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if mode == "symlink":
        destination.symlink_to(source.resolve())
    elif mode == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    return 0.5 * abs(
        sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
        )
    )


def clip_polygon_axis(
    polygon: list[tuple[float, float]],
    axis: int,
    boundary: float,
    keep_greater: bool,
) -> list[tuple[float, float]]:
    if not polygon:
        return []

    def inside(point: tuple[float, float]) -> bool:
        value = point[axis]
        return value >= boundary if keep_greater else value <= boundary

    output: list[tuple[float, float]] = []
    previous = polygon[-1]
    previous_inside = inside(previous)
    for current in polygon:
        current_inside = inside(current)
        if current_inside != previous_inside:
            delta = current[axis] - previous[axis]
            ratio = 0.0 if abs(delta) < 1e-12 else (
                boundary - previous[axis]
            ) / delta
            intersection = (
                previous[0] + ratio * (current[0] - previous[0]),
                previous[1] + ratio * (current[1] - previous[1]),
            )
            output.append(intersection)
        if current_inside:
            output.append(current)
        previous = current
        previous_inside = current_inside
    return output


def clip_polygon_to_box(
    polygon: list[tuple[float, float]],
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> list[tuple[float, float]]:
    clipped = polygon
    clipped = clip_polygon_axis(clipped, 0, left, True)
    clipped = clip_polygon_axis(clipped, 0, right, False)
    clipped = clip_polygon_axis(clipped, 1, top, True)
    clipped = clip_polygon_axis(clipped, 1, bottom, False)
    return clipped


def footprint_latlon(
    latitude: float,
    longitude: float,
    altitude_m: float,
    heading_deg: float,
    horizontal_fov_deg: float,
    vertical_fov_deg: float,
) -> list[tuple[float, float]]:
    half_h = altitude_m * math.tan(math.radians(horizontal_fov_deg) / 2.0)
    half_v = altitude_m * math.tan(math.radians(vertical_fov_deg) / 2.0)
    heading = math.radians((90.0 - heading_deg) % 360.0)
    cosine, sine = math.cos(heading), math.sin(heading)
    offsets = (
        (-half_h * cosine - half_v * sine, -half_h * sine + half_v * cosine),
        (half_h * cosine - half_v * sine, half_h * sine + half_v * cosine),
        (half_h * cosine + half_v * sine, half_h * sine - half_v * cosine),
        (-half_h * cosine + half_v * sine, -half_h * sine - half_v * cosine),
    )
    result = []
    for dx, dy in offsets:
        d_lat = dy / EARTH_RADIUS_M
        d_lon = dx / (
            EARTH_RADIUS_M * math.cos(math.radians(latitude))
        )
        result.append(
            (
                latitude + math.degrees(d_lat),
                longitude + math.degrees(d_lon),
            )
        )
    return result


def official_geo_to_original_pixel(
    latitude: float,
    longitude: float,
    extent: legacy.GeoExtent,
    original_width: int,
    original_height: int,
) -> tuple[int, int]:
    """Match the public Game4Loc UAV-VisLoc pixel discretization."""
    center_latitude = 0.5 * (extent.latitude_max + extent.latitude_min)
    x_range = (
        EARTH_RADIUS_M
        * (extent.longitude_max - extent.longitude_min)
        * math.cos(math.radians(center_latitude))
    )
    y_range = EARTH_RADIUS_M * (
        extent.latitude_min - extent.latitude_max
    )
    x_offset = (
        EARTH_RADIUS_M
        * (longitude - extent.longitude_min)
        * math.cos(math.radians(0.5 * (extent.latitude_max + latitude)))
    )
    y_offset = EARTH_RADIUS_M * (latitude - extent.latitude_max)
    return (
        int((x_offset / x_range) * original_width),
        int((y_offset / y_range) * original_height),
    )


def pixel_to_latlon(
    x: float,
    y: float,
    extent: legacy.GeoExtent,
    scaled_width: int,
    scaled_height: int,
) -> tuple[float, float]:
    latitude = extent.latitude_max - (
        y / scaled_height
    ) * (extent.latitude_max - extent.latitude_min)
    longitude = extent.longitude_min + (
        x / scaled_width
    ) * (extent.longitude_max - extent.longitude_min)
    return latitude, longitude


def pyramid_levels(width: int, height: int) -> tuple[int, tuple[int, int]]:
    max_zoom = math.ceil(math.log(max(width, height) / TILE_SIZE, 2))
    if max_zoom < 2:
        raise ValueError(
            f"Satellite raster is too small for two Game4Loc levels: {width}x{height}"
        )
    return max_zoom, (max_zoom - 2, max_zoom - 1)


def tile_name(site: str, zoom: int, tile_x: int, tile_y: int) -> str:
    return f"{site}_{zoom}_{tile_x:03d}_{tile_y:03d}.png"


def generate_satellite_tiles(
    satellite_path: Path,
    gallery_root: Path,
    site: str,
    extent: legacy.GeoExtent,
    overwrite: bool,
) -> tuple[list[dict], dict[int, tuple[int, int, int]]]:
    Image.MAX_IMAGE_PIXELS = None
    manifest: list[dict] = []
    level_meta: dict[int, tuple[int, int, int]] = {}
    with Image.open(satellite_path) as original:
        original = original.convert("RGB")
        width, height = original.size
        max_zoom, levels = pyramid_levels(width, height)
        for zoom in levels:
            scale = 2 ** (max_zoom - zoom)
            scaled_width = math.ceil(width / scale)
            scaled_height = math.ceil(height / scale)
            level_meta[zoom] = (scale, scaled_width, scaled_height)
            resized = original.resize(
                (scaled_width, scaled_height), Image.Resampling.LANCZOS
            )
            tiles_x = math.ceil(scaled_width / TILE_SIZE)
            tiles_y = math.ceil(scaled_height / TILE_SIZE)
            for tile_y in tqdm(
                range(tiles_y), desc=f"site {site}: satellite tiles z={zoom}"
            ):
                for tile_x in range(tiles_x):
                    name = tile_name(site, zoom, tile_x, tile_y)
                    destination = gallery_root / name
                    left = tile_x * TILE_SIZE
                    top = tile_y * TILE_SIZE
                    right = min(left + TILE_SIZE, scaled_width)
                    bottom = min(top + TILE_SIZE, scaled_height)
                    if overwrite or not destination.is_file():
                        patch = Image.new(
                            "RGB", (TILE_SIZE, TILE_SIZE), (0, 0, 0)
                        )
                        patch.paste(
                            resized.crop((left, top, right, bottom)), (0, 0)
                        )
                        patch.save(destination, compress_level=3)
                    center = pixel_to_latlon(
                        left + TILE_SIZE / 2.0,
                        top + TILE_SIZE / 2.0,
                        extent,
                        scaled_width,
                        scaled_height,
                    )
                    top_left = pixel_to_latlon(
                        left,
                        top,
                        extent,
                        scaled_width,
                        scaled_height,
                    )
                    manifest.append({
                        "gallery_index": len(manifest),
                        "site": site,
                        "filename": name,
                        "path": os.fspath(destination),
                        "zoom": zoom,
                        "tile_x": tile_x,
                        "tile_y": tile_y,
                        "center_latitude": f"{center[0]:.10f}",
                        "center_longitude": f"{center[1]:.10f}",
                        "topleft_latitude": f"{top_left[0]:.10f}",
                        "topleft_longitude": f"{top_left[1]:.10f}",
                        "valid_width": right - left,
                        "valid_height": bottom - top,
                    })
            del resized
    return manifest, level_meta


def candidate_tiles_for_frame(
    frame: legacy.FrameRecord,
    extent: legacy.GeoExtent,
    level_meta: dict[int, tuple[int, int, int]],
    original_width: int,
    original_height: int,
    site: str,
    horizontal_fov_deg: float,
    vertical_fov_deg: float,
) -> tuple[list[str], list[float], list[str], list[float]]:
    if frame.height is None or frame.heading is None:
        return [], [], [], []
    footprint = footprint_latlon(
        frame.latitude,
        frame.longitude,
        abs(float(frame.height)),
        float(frame.heading),
        horizontal_fov_deg,
        vertical_fov_deg,
    )
    positives: list[tuple[str, float]] = []
    semis: list[tuple[str, float]] = []
    footprint_original = [
        official_geo_to_original_pixel(
            latitude,
            longitude,
            extent,
            original_width,
            original_height,
        )
        for latitude, longitude in footprint
    ]
    center_original = official_geo_to_original_pixel(
        frame.latitude,
        frame.longitude,
        extent,
        original_width,
        original_height,
    )
    for zoom, (scale, scaled_width, scaled_height) in level_meta.items():
        polygon = [
            (math.ceil(x / scale), math.ceil(y / scale))
            for x, y in footprint_original
        ]
        footprint_area = polygon_area(polygon)
        if footprint_area <= 1e-6:
            continue
        center_x, center_y = (
            math.ceil(center_original[0] / scale),
            math.ceil(center_original[1] / scale),
        )
        center_tile_x = int(center_x // TILE_SIZE)
        center_tile_y = int(center_y // TILE_SIZE)
        tiles_x = math.ceil(scaled_width / TILE_SIZE)
        tiles_y = math.ceil(scaled_height / TILE_SIZE)
        for tile_y in range(
            max(0, center_tile_y - 5), min(tiles_y, center_tile_y + 6)
        ):
            for tile_x in range(
                max(0, center_tile_x - 5), min(tiles_x, center_tile_x + 6)
            ):
                left, top = tile_x * TILE_SIZE, tile_y * TILE_SIZE
                clipped = clip_polygon_to_box(
                    polygon,
                    left,
                    top,
                    left + TILE_SIZE,
                    top + TILE_SIZE,
                )
                intersection = polygon_area(clipped)
                if intersection <= 0.0:
                    continue
                tile_area = float(TILE_SIZE * TILE_SIZE)
                iou = intersection / (
                    footprint_area + tile_area - intersection
                )
                name = tile_name(site, zoom, tile_x, tile_y)
                if iou > POSITIVE_IOU:
                    positives.append((name, iou))
                if iou > SEMI_IOU:
                    semis.append((name, iou))
    positives.sort(key=lambda item: (-item[1], item[0]))
    semis.sort(key=lambda item: (-item[1], item[0]))
    return (
        [item[0] for item in positives],
        [item[1] for item in positives],
        [item[0] for item in semis],
        [item[1] for item in semis],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        "Prepare Game4Loc-aligned UAV-VisLoc site protocol"
    )
    parser.add_argument(
        "--data_root", default="./data/UAV_VisLoc_dataset"
    )
    parser.add_argument(
        "--output_root",
        default="./data/UAV_VisLoc_Game4Loc_Site04",
    )
    parser.add_argument("--site", default="04")
    parser.add_argument("--tile_size", type=int, default=TILE_SIZE)
    parser.add_argument("--positive_iou", type=float, default=POSITIVE_IOU)
    parser.add_argument("--semi_iou", type=float, default=SEMI_IOU)
    parser.add_argument("--horizontal_fov_deg", type=float, default=36.0)
    parser.add_argument("--vertical_fov_deg", type=float, default=52.0)
    parser.add_argument(
        "--query_link_mode",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
    )
    parser.add_argument("--overwrite_tiles", action="store_true")
    args = parser.parse_args()

    if args.tile_size != TILE_SIZE:
        raise ValueError(
            f"Game4Loc compatibility requires --tile_size={TILE_SIZE}"
        )
    if abs(args.positive_iou - POSITIVE_IOU) > 1e-12:
        raise ValueError(
            f"Game4Loc compatibility requires --positive_iou={POSITIVE_IOU}"
        )
    if abs(args.semi_iou - SEMI_IOU) > 1e-12:
        raise ValueError(
            f"Game4Loc compatibility requires --semi_iou={SEMI_IOU}"
        )

    site = args.site.zfill(2)
    root = legacy.resolve_dataset_root(Path(args.data_root))
    extents = legacy.load_extents(legacy.find_range_csv(root))
    if site not in extents:
        raise KeyError(f"Site {site} has no satellite extent in {root}")
    site_dir = root / site
    if not site_dir.is_dir():
        alternative = root / str(int(site))
        site_dir = alternative if alternative.is_dir() else site_dir
    if not site_dir.is_dir():
        raise FileNotFoundError(site_dir)

    frames = legacy.parse_site_frames(site_dir)
    satellite_path = legacy.find_satellite(site_dir, site)
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(satellite_path) as satellite:
        original_width, original_height = satellite.size
    output = Path(args.output_root).expanduser().resolve()
    drone_root = output / "drone" / "images"
    gallery_root = output / "satellite"
    drone_root.mkdir(parents=True, exist_ok=True)
    gallery_root.mkdir(parents=True, exist_ok=True)

    print(f"Raw root: {root}")
    print(f"Site: {site} | UAV frames: {len(frames)}")
    print(f"Satellite raster: {satellite_path}")
    gallery_rows, level_meta = generate_satellite_tiles(
        satellite_path,
        gallery_root,
        site,
        extents[site],
        args.overwrite_tiles,
    )
    gallery_by_name = {row["filename"]: row for row in gallery_rows}
    gallery_names = set(gallery_by_name)

    query_json: list[dict] = []
    metadata_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    skipped_missing_geometry = 0
    skipped_without_positive = 0
    for frame in frames:
        trajectory_rows.append({
            "site": site,
            "site_order": frame.order,
            "filename": frame.filename,
            "uav_path": os.fspath(frame.image_path.resolve()),
            "latitude": f"{frame.latitude:.10f}",
            "longitude": f"{frame.longitude:.10f}",
            "height_m": "" if frame.height is None else f"{frame.height:.4f}",
            "heading_deg": "" if frame.heading is None else f"{frame.heading:.4f}",
        })
        if frame.height is None or frame.heading is None:
            skipped_missing_geometry += 1
            continue
        positive_names, positive_weights, semi_names, semi_weights = (
            candidate_tiles_for_frame(
                frame,
                extents[site],
                level_meta,
                original_width,
                original_height,
                site,
                args.horizontal_fov_deg,
                args.vertical_fov_deg,
            )
        )
        positive_names = [name for name in positive_names if name in gallery_names]
        semi_names = [name for name in semi_names if name in gallery_names]
        if not positive_names:
            skipped_without_positive += 1
            continue

        query_index = len(query_json)
        query_id = f"{site}_{Path(frame.filename).stem}"
        prepared_name = f"{query_id}{frame.image_path.suffix.lower()}"
        destination = drone_root / prepared_name
        if not destination.exists():
            materialize(frame.image_path, destination, args.query_link_mode)
        positive_weight_by_name = dict(zip(positive_names, positive_weights))
        semi_weight_by_name = dict(zip(semi_names, semi_weights))
        positive_weights = [positive_weight_by_name[name] for name in positive_names]
        semi_weights = [semi_weight_by_name[name] for name in semi_names]

        query_json.append({
            "str_i": site,
            "drone_img_dir": "drone/images",
            "drone_img_name": prepared_name,
            "drone_loc_lat_lon": [frame.latitude, frame.longitude],
            "sate_img_dir": "satellite",
            "pair_pos_sate_img_list": positive_names,
            "pair_pos_sate_weight_list": positive_weights,
            "pair_pos_sate_loc_lat_lon_list": [
                [
                    float(gallery_by_name[name]["center_latitude"]),
                    float(gallery_by_name[name]["center_longitude"]),
                ]
                for name in positive_names
            ],
            "pair_pos_semipos_sate_img_list": semi_names,
            "pair_pos_semipos_sate_weight_list": semi_weights,
            "pair_pos_semipos_sate_loc_lat_lon_list": [
                [
                    float(gallery_by_name[name]["center_latitude"]),
                    float(gallery_by_name[name]["center_longitude"]),
                ]
                for name in semi_names
            ],
            "drone_metadata": {
                "height": frame.height,
                "drone_roll": None,
                "drone_pitch": None,
                "drone_yaw": frame.heading,
                "cam_roll": None,
                "cam_pitch": None,
                "cam_yaw": frame.heading,
            },
        })
        metadata_rows.append({
            "label": query_index + 1,
            "query_id": query_id,
            "site": site,
            "site_order": frame.order,
            "filename": frame.filename,
            "prepared_drone_name": prepared_name,
            "uav_path": os.fspath(frame.image_path.resolve()),
            "query_path": os.fspath(destination),
            "latitude": f"{frame.latitude:.10f}",
            "longitude": f"{frame.longitude:.10f}",
            "height_m": f"{float(frame.height):.4f}",
            "heading_deg": f"{float(frame.heading):.4f}",
            "positive_gallery_names": "|".join(positive_names),
            "positive_gallery_count": len(positive_names),
            "semipositive_gallery_names": "|".join(semi_names),
            "semipositive_gallery_count": len(semi_names),
        })

    protocol_json = output / f"cross-area-site{site}-drone2sate-test.json"
    with protocol_json.open("w", encoding="utf-8") as handle:
        json.dump(query_json, handle, ensure_ascii=True, indent=2)
    write_csv(output / "metadata.csv", metadata_rows)
    write_csv(output / "trajectory_frames.csv", trajectory_rows)
    write_csv(output / "satellite_gallery.csv", gallery_rows)

    positive_counts = [
        int(row["positive_gallery_count"]) for row in metadata_rows
    ]
    semi_counts = [
        int(row["semipositive_gallery_count"]) for row in metadata_rows
    ]
    config = {
        **vars(args),
        "data_root": os.fspath(root),
        "output_root": os.fspath(output),
        "satellite_path": os.fspath(satellite_path),
        "extent": asdict(extents[site]),
        "pyramid_levels": sorted(level_meta),
        "queries": len(metadata_rows),
        "gallery": len(gallery_rows),
        "raw_trajectory_frames": len(trajectory_rows),
        "skipped_missing_geometry": skipped_missing_geometry,
        "skipped_without_positive": skipped_without_positive,
        "positive_count_min": min(positive_counts) if positive_counts else 0,
        "positive_count_mean": (
            sum(positive_counts) / len(positive_counts)
            if positive_counts else 0.0
        ),
        "positive_count_max": max(positive_counts) if positive_counts else 0,
        "semipositive_count_mean": (
            sum(semi_counts) / len(semi_counts) if semi_counts else 0.0
        ),
        "protocol": (
            "Game4Loc-aligned fixed multiscale gallery; site-04 zero-shot "
            "cross-area test; no query-centered gallery crops"
        ),
    }
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=True, indent=2)

    print("\n" + "=" * 120)
    print("UAV-VisLoc | Game4Loc-aligned fixed-gallery protocol")
    print(
        f"site={site}, queries={len(metadata_rows)}, gallery={len(gallery_rows)}, "
        f"levels={sorted(level_meta)}"
    )
    print(
        f"positive IoU>{POSITIVE_IOU}, semi-positive IoU>{SEMI_IOU}; "
        f"missing geometry={skipped_missing_geometry}, "
        f"without positive={skipped_without_positive}"
    )
    if positive_counts:
        print(
            "Positive tiles/query: "
            f"min={min(positive_counts)}, "
            f"mean={sum(positive_counts) / len(positive_counts):.2f}, "
            f"max={max(positive_counts)}"
        )
    print(f"Protocol JSON: {protocol_json}")
    print(f"Output: {output}")
    print("=" * 120)


if __name__ == "__main__":
    main()
