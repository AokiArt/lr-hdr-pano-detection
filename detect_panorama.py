#!/usr/bin/env python3
"""Detect panorama stitching photo groups in Lightroom catalog.

Step 1 (default): Time clustering by EXIF identity (same camera + ISO + aperture
+ shutter). Candidates saved to JSON, no color marking.

Step 2 (--validate): Within each cluster:
  1. Laplacian blur detection → photos < median × 0.4 removed from cluster
  2. Pairwise ORB + RANSAC homography → average inlier displacement classifies:
     - ≤ 1.5% → duplicate (keep sharpest by Laplacian)
     - 1.5%-5% → neither duplicate nor panorama (no action)
     - 5%-25% → panorama member ✓ (up to 52.5% for aerial/drone photos)
     - > 25% → stray (> 52.5% for aerial)
  3. Scale check: homography scale must be in [0.85, 1.15] for panorama edge
     (rejects different-focal-length or stepping-back photos).
  4. Build displacement graph → connected components = panorama groups.
Confirmed groups marked RED ('红色') in Lightroom catalog.

No inter-cluster merge — each EXIF cluster is processed independently.

Usage:
  # Step 1: detect panorama candidates
  python detect_panorama.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1"

  # Step 1 + Step 2: full detection with ORB validation
  python detect_panorama.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1" \\
    --validate

  # Dry-run: detect without modifying catalog
  python detect_panorama.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1" \\
    --dry-run
"""

import argparse
import json
import os
import sqlite3
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maximum time gap within a cluster (seconds)
CLUSTER_GAP_MAX = 9.0

# Minimum photos to form a cluster
MIN_CLUSTER_SIZE = 2

# Minimum photos for a panorama group after filtering
MIN_PANORAMA_SIZE = 2

# ORB displacement thresholds (average inlier displacement / max(w,h))
# Same metric as detect_HDR.py orb_similarity
DUPLICATE_DISPLACEMENT_MAX = 0.015  # ≤ 1.5% → same-photo duplicate (remove one)
CENTER_DISPLACEMENT_MIN = 0.015     # ≤ 1.5% → same composition (center didn't move → exclude)
PANORAMA_DISPLACEMENT_MIN = 0.05    # 5%-30% → panorama edge
PANORAMA_DISPLACEMENT_MAX = 0.31    # > 31% → stray (too far apart to stitch)
PANORAMA_DISPLACEMENT_MAX_AERIAL = 0.525  # > 52.5% → stray for aerial (drone) photos

# inliers ≥ this → trust displacement + center only, skip scale
INLIERS_DISP_ONLY = 30
PANO_COLOR = "红色"  # color label for confirmed panorama groups

# Scale ratio from homography (sqrt(H[0,0]² + H[1,0]²)).
# Must be near 1.0 for panorama — different focal lengths or stepping forward/back
# change the effective scale and break the pure-rotation assumption.
SCALE_MIN = 0.85                    # scale below this → different focal length / stepped back
SCALE_MAX = 1.15                    # scale above this → different focal length / stepped forward

# Laplacian variance ratio threshold for blur detection.
# Photos with Laplacian < median * threshold are removed from the cluster.
# 0.3 = photo must have < 30% of median Laplacian to be considered blurry.
BLUR_RATIO_THRESHOLD = 0.4

# ORB feature count
ORB_NFEATURES = 500

# ---------------------------------------------------------------------------
# Aerial (drone) photo detection
# ---------------------------------------------------------------------------

def is_aerial_photo(photo):
    """Detect drone/aerial photos by EXIF Make + Model.

    DJI drones use two naming schemes:
      - Make = "DJI",     Model = FC9284 / FC8284 / …
      - Make = "Hasselblad", Model = L3D-100c / L2D-20c / …  (L<digit>D-<digit>+c)
    Ground Hasselblad models always start with "Hasselblad X…" or "Hasselblad H…".
    """
    import re

    exif = photo.get("exif", {}) if isinstance(photo, dict) else {}
    make = (exif.get("make", "") or "").strip()
    model = (exif.get("camera_model", "") or "").strip()

    if make.upper() == "DJI":
        return True
    if re.match(r'^L\dD-\d+[Cc]?$', model):
        return True
    if re.match(r'^FC\d+$', model):
        return True
    return False


def _panorama_displacement_max(photo_a, photo_b):
    """Return appropriate PANORAMA_DISPLACEMENT_MAX for a pair of photos.

    If both are aerial, use the higher threshold (52.5%).
    Otherwise use the ground threshold (25%).
    """
    if is_aerial_photo(photo_a) and is_aerial_photo(photo_b):
        return PANORAMA_DISPLACEMENT_MAX_AERIAL
    return PANORAMA_DISPLACEMENT_MAX


# ---------------------------------------------------------------------------
# EXIF extraction (shared with detect_HDR.py pattern)
# ---------------------------------------------------------------------------

APERTURE_TAGS = [
    "EXIF FNumber",
    "EXIF ApertureValue",
    "MakerNote FNumber",
    "Image FNumber",
]

SHUTTER_TAGS = [
    "EXIF ExposureTime",
    "EXIF ShutterSpeedValue",
]

ISO_TAGS = [
    "EXIF ISOSpeedRatings",
    "EXIF ISOSpeed",
    "MakerNote ISOSpeed",
    "Image ISOSpeedRatings",
]

MAKE_TAGS = [
    "Image Make",
]

MODEL_TAGS = [
    "Image Model",
]

FOCAL_LENGTH_TAGS = [
    "EXIF FocalLength",
    "Image FocalLength",
    "MakerNote FocalLength",
]


def extract_exif(file_path):
    """Extract key EXIF fields from a RAW/JPEG file.

    Returns dict with: camera_model, iso, aperture, shutter, focal_length,
    or None if file cannot be read. Unreadable values default to 0/empty string.
    """
    import exifread

    try:
        with open(file_path, "rb") as f:
            tags = exifread.process_file(f, details=False, stop_tag=lambda t: False)
    except Exception:
        return None

    if not tags:
        return None

    make = ""
    for tag_name in MAKE_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            make = str(val).strip()
            if make:
                break

    camera_model = ""
    for tag_name in MODEL_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            camera_model = str(val).strip()
            if camera_model:
                break

    def _to_float(v):
        try:
            return float(str(v))
        except (ValueError, TypeError):
            return None

    iso = None
    for tag_name in ISO_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            iso = _to_float(val)
            if iso is not None:
                break

    aperture = None
    for tag_name in APERTURE_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            aperture = _to_float(val)
            if aperture is not None:
                break

    shutter = None
    for tag_name in SHUTTER_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            try:
                import fractions
                shutter = float(fractions.Fraction(str(val)))
                break
            except (ValueError, TypeError, ZeroDivisionError):
                continue

    focal_length = None
    for tag_name in FOCAL_LENGTH_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            focal_length = _to_float(val)
            if focal_length is not None:
                break

    return {
        "make": make,
        "camera_model": camera_model,
        "iso": iso,
        "aperture": aperture,
        "shutter": shutter,
        "focal_length": focal_length,
    }


def _exif_full_key(photo):
    """EXIF identity for panorama: same camera + ISO + aperture + shutter + focal length."""
    exif = photo["exif"]
    return (
        exif.get("camera_model", ""),
        round(exif.get("iso", 0) or 0, 1),
        round(exif.get("aperture", 0) or 0, 2),
        round(exif.get("shutter", 0) or 0, 6),
        round(exif.get("focal_length", 0) or 0, 1),
    )


# ---------------------------------------------------------------------------
# Time parsing
# ---------------------------------------------------------------------------

def _parse_time(ts_str):
    """Parse Lightroom catalog timestamp to datetime."""
    try:
        return datetime.strptime(ts_str.strip()[:19], "%Y-%m-%dT%H:%M:%S").replace(
            tzinfo=timezone.utc
        )
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Lightroom catalog operations
# ---------------------------------------------------------------------------

def get_photos_from_catalog(catalog_path, folder_filter=None):
    """Query photos from Lightroom catalog, sorted by capture time."""
    conn = sqlite3.connect(catalog_path)
    conn.row_factory = sqlite3.Row

    if folder_filter:
        query = """
            SELECT i.id_local, i.captureTime, i.fileFormat,
                   f.idx_filename, fo.pathFromRoot, rf.absolutePath, rf.name AS volume
            FROM Adobe_images i
            JOIN AgLibraryFile f ON i.rootFile = f.id_local
            JOIN AgLibraryFolder fo ON f.folder = fo.id_local
            JOIN AgLibraryRootFolder rf ON fo.rootFolder = rf.id_local
            WHERE i.fileFormat != 'JPG'
              AND (fo.pathFromRoot LIKE ? OR rf.absolutePath LIKE ?
                   OR rf.name LIKE ?)
            ORDER BY i.captureTime
        """
        like = f"%{folder_filter}%"
        rows = conn.execute(query, (like, like, like)).fetchall()
    else:
        query = """
            SELECT i.id_local, i.captureTime, i.fileFormat,
                   f.idx_filename, fo.pathFromRoot, rf.absolutePath, rf.name AS volume
            FROM Adobe_images i
            JOIN AgLibraryFile f ON i.rootFile = f.id_local
            JOIN AgLibraryFolder fo ON f.folder = fo.id_local
            JOIN AgLibraryRootFolder rf ON fo.rootFolder = rf.id_local
            WHERE i.fileFormat != 'JPG'
            ORDER BY i.captureTime
        """
        rows = conn.execute(query).fetchall()

    conn.close()

    photos = []
    for row in rows:
        d = dict(row)
        fp = os.path.join(
            d.get("absolutePath") or "",
            d.get("pathFromRoot") or "",
            d.get("idx_filename") or "",
        )
        if not os.path.exists(fp):
            import subprocess
            result = subprocess.run(
                ["mdfind", "-name", d["idx_filename"]],
                capture_output=True, text=True,
            )
            found = result.stdout.strip().split("\n")
            fp = found[0] if found and found[0] else None
            if not fp or not os.path.exists(fp):
                continue

        photos.append({
            "id_local": d["id_local"],
            "capture_time": _parse_time(d.get("captureTime", "")),
            "file_path": fp,
            "file_name": d["idx_filename"],
        })

    return photos


def mark_color(catalog_path, photo_ids, color):
    """Set color label on photos in Lightroom catalog.

    Args:
        color: '黄色' (candidate), '红色' (confirmed), or '无' (clear)
    """
    if not photo_ids:
        return
    conn = sqlite3.connect(catalog_path)
    placeholders = ",".join("?" * len(photo_ids))
    conn.execute(
        f"UPDATE Adobe_images SET colorLabels = ? "
        f"WHERE id_local IN ({placeholders})",
        [color] + list(photo_ids),
    )
    conn.commit()
    conn.close()


def stack_group(catalog_path, group, group_index):
    """Create a stack in Lightroom catalog for a panorama group."""
    try:
        conn = sqlite3.connect(catalog_path)
        stack_uuid = str(uuid.uuid4()).upper()

        conn.execute(
            "INSERT INTO AgLibraryFolderStack (id_global, collapsed) VALUES (?, 1)",
            (stack_uuid,),
        )
        stack_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        for pos, photo in enumerate(group, 1):
            conn.execute(
                "INSERT INTO AgLibraryFolderStackImage (image, position, stack) "
                "VALUES (?, ?, ?)",
                (photo["id_local"], pos, stack_id),
            )

        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"  ERROR stacking group {group_index + 1}: {e}")
        return False


def unstack_photos(catalog_path, photo_ids):
    """Remove stack entries for given photos from Lightroom catalog."""
    if not photo_ids:
        return
    conn = sqlite3.connect(catalog_path)
    placeholders = ",".join("?" * len(photo_ids))
    conn.execute(
        f"DELETE FROM AgLibraryFolderStackImage WHERE image IN ({placeholders})",
        list(photo_ids),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Image preview extraction
# ---------------------------------------------------------------------------

def prepare_preview(file_path, max_size=1024):
    """Extract embedded JPEG preview from RAW, return OpenCV grayscale numpy array."""
    from io import BytesIO
    from PIL import Image
    import numpy as np
    import cv2

    ext = os.path.splitext(file_path)[1].lower()
    img = None

    if ext in (".dng", ".arw", ".nef", ".cr2", ".cr3", ".orf", ".rw2"):
        try:
            import rawpy
            with rawpy.imread(file_path) as raw:
                thumb = raw.extract_thumb()
                if hasattr(thumb, 'format') and str(thumb.format) == "ThumbFormat.JPEG":
                    pil = Image.open(BytesIO(thumb.data)).convert("L")
                    img = np.array(pil)
        except Exception:
            pass
        if img is None:
            try:
                import rawpy
                with rawpy.imread(file_path) as raw:
                    rgb = raw.postprocess(use_camera_wb=True, half_size=True,
                                          no_auto_bright=True, output_bps=8)
                    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            except Exception:
                pass

    if img is None:
        try:
            pil = Image.open(file_path).convert("L")
            img = np.array(pil)
        except Exception:
            return None

    h, w = img.shape
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


# ---------------------------------------------------------------------------
# ORB + RANSAC matching
# ---------------------------------------------------------------------------

def orb_overlap(gray_a, gray_b):
    """ORB + RANSAC homography with average inlier displacement and center displacement.

    Projects ALL RANSAC inlier points through homography H,
    computes each point's displacement, returns mean / max(w,h).
    Also computes center-point displacement to detect same-composition shots
    (e.g. stepping back without rotating the camera).

    Returns:
      (num_matches, num_inliers, displacement_ratio, scale_ratio, center_disp_ratio)
    """
    import cv2
    import numpy as np

    orb = cv2.ORB_create(nfeatures=ORB_NFEATURES)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    if des_a is None or des_b is None or len(des_a) < 4 or len(des_b) < 4:
        return 0, 0, float('inf'), 0.0, 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des_a, des_b)

    if len(matches) < 4:
        return len(matches), 0, float('inf'), 0.0, 0.0

    src_pts = np.float32([kp_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = int(np.sum(mask)) if H is not None else 0

    if H is not None and inliers > 0:
        h, w = gray_a.shape
        max_dim = float(max(w, h))
        # Average displacement of ALL inlier points
        inlier_mask = mask.ravel() == 1
        inlier_src = src_pts[inlier_mask]
        inlier_warped = cv2.perspectiveTransform(inlier_src, H)
        diffs = inlier_warped - inlier_src
        disp_per_point = np.sqrt(diffs[:, 0, 0] ** 2 + diffs[:, 0, 1] ** 2)
        avg_disp = float(np.mean(disp_per_point))
        disp_ratio = avg_disp / max_dim if max_dim > 0 else float('inf')
        scale_ratio = np.sqrt(abs(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]))
        # Center-point displacement: detects same-composition shots (stepping back
        # without rotating).  Pure rotation moves the image center significantly;
        # stepping back keeps the center nearly stationary (≤ 1.5%).
        cx, cy = w / 2.0, h / 2.0
        center_pt = np.array([[[cx, cy]]], dtype=np.float32)
        center_warped = cv2.perspectiveTransform(center_pt, H)
        center_disp = float(np.linalg.norm(center_warped[0, 0] - np.array([cx, cy])))
        center_disp_ratio = center_disp / max_dim if max_dim > 0 else 0.0
        return len(matches), inliers, disp_ratio, scale_ratio, center_disp_ratio
    else:
        return len(matches), inliers, -1.0, -1.0, 0.0


# ---------------------------------------------------------------------------
# Laplacian sharpness
# ---------------------------------------------------------------------------

def laplacian_variance(gray):
    """Compute Laplacian variance (sharpness). Higher = sharper."""
    import cv2
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


# ---------------------------------------------------------------------------
# Step 1: Time clustering by EXIF identity
# ---------------------------------------------------------------------------

def cluster_by_exif_time(photos):
    """Cluster photos by EXIF identity + time continuity (≤ CLUSTER_GAP_MAX).

    Photos must have identical camera + ISO + aperture + shutter + focal length,
    and consecutive photos within CLUSTER_GAP_MAX seconds. Unreadable values
    default to 0 and match other 0's (e.g. manual lens photos cluster together).

    Returns list of clusters, each cluster = list of photo dicts.
    """
    if len(photos) < 2:
        return []

    clusters = []
    current = [photos[0]]

    for i in range(1, len(photos)):
        prev = current[-1]
        curr = photos[i]

        prev_t = prev["capture_time"]
        curr_t = curr["capture_time"]

        if prev_t is None or curr_t is None:
            _close_cluster(clusters, current)
            current = [curr]
            continue

        gap = (curr_t - prev_t).total_seconds()
        if gap < 0 or gap > CLUSTER_GAP_MAX:
            _close_cluster(clusters, current)
            current = [curr]
            continue

        # EXIF must match identically (including shutter — unlike brackets)
        if _exif_full_key(prev) != _exif_full_key(curr):
            _close_cluster(clusters, current)
            current = [curr]
            continue

        current.append(curr)

    _close_cluster(clusters, current)
    return clusters


def _close_cluster(clusters, current):
    if len(current) >= MIN_CLUSTER_SIZE:
        clusters.append(list(current))
    current.clear()


# ---------------------------------------------------------------------------
# Step 2: Cluster-internal ORB classification + graph building
# ---------------------------------------------------------------------------

def analyze_cluster(cluster, preview_cache):
    """Analyze one cluster with ORB pairwise matching.

    Steps:
      1. Load previews for all photos in cluster
      2. Laplacian → detect + REMOVE blur (score < median × threshold)
      3. Pairwise ORB + RANSAC → average inlier displacement
      4. Resolve ≤1.5% duplicates (keep sharpest by Laplacian)
      5. Build displacement graph (edges in [5%, 25%]) → connected components
      6. Identify strays (no edge in [5%, 25%] to anyone)

    Returns:
      dict with: panorama_groups, blur_photos, stray_photos, duplicate_photos,
                 pair_details
    """
    if len(cluster) < 2:
        return {"panorama_groups": [], "blur_photos": [], "stray_photos": [],
                "duplicate_photos": [], "pair_details": {}}

    # Load previews
    previews = {}
    for photo in cluster:
        img = preview_cache.get(photo["file_path"])
        if img is None:
            img = prepare_preview(photo["file_path"])
            preview_cache[photo["file_path"]] = img
        previews[photo["id_local"]] = img

    valid = {pid: img for pid, img in previews.items() if img is not None}
    valid_pids = list(valid.keys())

    n_total = len(cluster)
    n_valid = len(valid_pids)
    if n_valid < n_total:
        print(f"  Preview: {n_valid}/{n_total} loaded successfully, {n_total - n_valid} failed")
    if n_valid < 2:
        return {"panorama_groups": [], "blur_photos": [], "stray_photos": [],
                "duplicate_photos": [], "pair_details": {}}

    # Photo lookup
    pid_to_photo = {p["id_local"]: p for p in cluster}

    # --- Laplacian blur detection ---
    lap_scores = {}
    for pid in valid_pids:
        lap_scores[pid] = laplacian_variance(valid[pid])

    blur_photos = []
    if lap_scores:
        scores = list(lap_scores.values())
        med = sorted(scores)[len(scores) // 2]
        if med > 0:
            for pid, score in lap_scores.items():
                if score < med * BLUR_RATIO_THRESHOLD:
                    blur_photos.append({
                        "photo_id": pid,
                        "file_name": pid_to_photo[pid]["file_name"],
                        "laplacian": round(score, 1),
                        "cluster_median": round(med, 1),
                    })

    # Remove blurry photos from the working set — they don't participate in
    # ORB matching or panorama graph building.
    blur_pids = {b["photo_id"] for b in blur_photos}
    if blur_pids:
        valid_pids = [pid for pid in valid_pids if pid not in blur_pids]

    # --- Pairwise ORB matching ---
    pair_details = {}
    for i in range(len(valid_pids)):
        for j in range(i + 1, len(valid_pids)):
            a, b = valid_pids[i], valid_pids[j]
            matches, inliers, disp, scale, center_disp = orb_overlap(valid[a], valid[b])
            # Normalize key to (min_id, max_id) so lookups are order-independent
            key = (min(a, b), max(a, b))
            pair_details[key] = {
                "matches": matches, "inliers": inliers,
                "displacement": round(disp, 4),
                "scale": round(scale, 4),
                "center_displacement": round(center_disp, 4),
            }

    # --- Resolve same-photo duplicates (disp ≤ 1.5%) ---
    # Build duplicate graph → keep one per duplicate group.
    dup_graph = defaultdict(set)
    for (a, b), info in pair_details.items():
        disp = info["displacement"]
        if disp >= 0 and disp <= DUPLICATE_DISPLACEMENT_MAX:
            dup_graph[a].add(b)
            dup_graph[b].add(a)

    dup_visited = set()
    dup_components = []
    for pid in valid_pids:
        if pid not in dup_visited:
            comp = []
            stack = [pid]
            while stack:
                node = stack.pop()
                if node not in dup_visited:
                    dup_visited.add(node)
                    comp.append(node)
                    for neighbor in dup_graph[node]:
                        if neighbor not in dup_visited:
                            stack.append(neighbor)
            dup_components.append(comp)

    # Keep sharpest (highest Laplacian), remove rest
    removed_duplicates = []
    pids_to_remove = set()
    for comp in dup_components:
        if len(comp) >= 2:
            comp_sorted = sorted(
                comp,
                key=lambda pid: lap_scores.get(pid, 0),
                reverse=True,
            )
            keep = comp_sorted[0]
            for pid in comp_sorted[1:]:
                pids_to_remove.add(pid)
                key = (min(pid, keep), max(pid, keep))
                disp = pair_details[key]["displacement"]
                removed_duplicates.append({
                    "photo_id": pid,
                    "file_name": pid_to_photo[pid]["file_name"],
                    "duplicate_of": pid_to_photo[keep]["file_name"],
                    "displacement": disp,
                })

    # Remove duplicates from the working set
    valid_pids = [pid for pid in valid_pids if pid not in pids_to_remove]

    # --- Build displacement graph ---
    graph = defaultdict(set)
    for (a, b), info in pair_details.items():
        if a in pids_to_remove or b in pids_to_remove:
            continue
        disp = info["displacement"]
        center_disp = info["center_displacement"]
        scale = info["scale"]
        inliers = info["inliers"]
        max_disp = _panorama_displacement_max(pid_to_photo[a], pid_to_photo[b])
        if disp < 0 or disp < PANORAMA_DISPLACEMENT_MIN or disp > max_disp:
            continue
        if center_disp < CENTER_DISPLACEMENT_MIN:
            continue
        # Scale check: skip when many inliers (like HDR detect_HDR.py)
        if inliers < INLIERS_DISP_ONLY and not (SCALE_MIN <= scale <= SCALE_MAX):
            continue
        graph[a].add(b)
        graph[b].add(a)

    # Find connected components
    visited = set()
    components = []
    for pid in valid_pids:
        if pid not in visited:
            comp = []
            stack = [pid]
            while stack:
                node = stack.pop()
                if node not in visited:
                    visited.add(node)
                    comp.append(node)
                    for neighbor in graph[node]:
                        if neighbor not in visited:
                            stack.append(neighbor)
            components.append(comp)

    # Components with ≥ MIN_PANORAMA_SIZE = panorama groups
    panorama_groups = [comp for comp in components if len(comp) >= MIN_PANORAMA_SIZE]

    # Diagnostic summary
    n_pairs = len(pair_details)
    n_edge = sum(1 for v in graph.values() if v)  # nodes with edges
    print(f"  Pairs: {n_pairs} evaluated, {len(components)} component(s), "
          f"{len(panorama_groups)} panorama group(s)")

    # Collect all pids that belong to panorama groups
    panorama_pids = set()
    for comp in panorama_groups:
        panorama_pids.update(comp)

    # --- Identify strays: photos NOT in any panorama group, AND
    #     no panorama-range edge (displacement in [5%, 25%]) to anyone ---
    stray_photos = []
    for pid in valid_pids:
        if pid in panorama_pids:
            continue
        has_edge = False
        for other in valid_pids:
            if other == pid:
                continue
            key = (min(pid, other), max(pid, other))
            if key in pair_details:
                info = pair_details[key]
                disp = info["displacement"]
                scale = info["scale"]
                max_disp = _panorama_displacement_max(pid_to_photo[pid], pid_to_photo[other])
                if (disp >= 0
                        and PANORAMA_DISPLACEMENT_MIN <= disp <= max_disp
                        and SCALE_MIN <= scale <= SCALE_MAX):
                    has_edge = True
                    break
        if not has_edge:
            min_disp = float('inf')
            for other in valid_pids:
                if other == pid:
                    continue
                key = (min(pid, other), max(pid, other))
                if key in pair_details:
                    d = pair_details[key]["displacement"]
                    if d >= 0 and d < min_disp:
                        min_disp = d
            stray_photos.append({
                "photo_id": pid,
                "file_name": pid_to_photo[pid]["file_name"],
                "min_displacement": round(min_disp, 4) if min_disp != float('inf') else None,
            })

    return {
        "panorama_groups": panorama_groups,
        "blur_photos": blur_photos,
        "stray_photos": stray_photos,
        "duplicate_photos": removed_duplicates,
        "pair_details": {f"{a},{b}": v for (a, b), v in pair_details.items()},
        "lap_scores": {str(k): round(v, 1) for k, v in lap_scores.items()},
    }


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_cluster_summary(clusters):
    """Print human-readable summary of clusters (Step 1 output)."""
    print(f"\n{'=' * 60}")
    print(f"Step 1: Time Clustering by EXIF Identity")
    print(f"{'=' * 60}")
    print(f"Found {len(clusters)} candidate cluster(s)\n")

    for ci, cluster in enumerate(clusters):
        n = len(cluster)
        times = [p["capture_time"] for p in cluster]
        t0 = times[0].strftime("%H:%M:%S") if times[0] else "?"
        t1 = times[-1].strftime("%H:%M:%S") if times[-1] else "?"
        names = ", ".join(p["file_name"] for p in cluster)
        exif = cluster[0]["exif"]
        shutter_str = f"1/{int(1/exif['shutter'])}" if exif.get("shutter", 0) > 0 else "?"
        fl = exif.get("focal_length")
        fl_str = f"{int(fl)}mm" if fl else "?"

        print(f"  Cluster {ci + 1}: {n} photos  [{t0} → {t1}]")
        print(f"    Files:   {names}")
        print(f"    Settings: ISO={exif.get('iso','?')} "
              f"F/{exif.get('aperture','?')} "
              f"Shutter={shutter_str} "
              f"FL={fl_str}")

        # Gaps
        gaps = []
        for j in range(1, len(cluster)):
            t_a = cluster[j - 1]["capture_time"]
            t_b = cluster[j]["capture_time"]
            if t_a and t_b:
                gaps.append(f"{(t_b - t_a).total_seconds():.1f}s")
        print(f"    Gaps:     {' → '.join(gaps) if gaps else 'N/A'}")

    print()


def print_panorama_results(all_results):
    """Print panorama detection results (Step 2 output)."""
    print(f"\n{'=' * 60}")
    print(f"Step 2: Panorama Detection Results")
    print(f"{'=' * 60}")

    total_groups = 0
    total_photos = 0
    total_blur = 0
    total_stray = 0
    total_dup = 0

    for ci, result in enumerate(all_results):
        groups = result.get("panorama_groups", [])
        blurs = result.get("blur_photos", [])
        strays = result.get("stray_photos", [])
        dups = result.get("duplicate_photos", [])

        print(f"\n── Cluster {ci + 1} ──")

        if groups:
            for gi, group in enumerate(groups):
                names = [result.get("_pid_to_name", {}).get(str(pid), str(pid))
                         for pid in group]
                print(f"  ✓ Panorama Group {gi + 1}: {len(group)} photos")
                print(f"    {', '.join(names)}")
                total_groups += 1
                total_photos += len(group)

        if blurs:
            print(f"  ⚠ Blur → REMOVED ({len(blurs)}):")
            for b in blurs:
                print(f"    {b['file_name']}: Laplacian={b['laplacian']} "
                      f"(median={b['cluster_median']})")
            total_blur += len(blurs)

        if strays:
            print(f"  ✗ Stray ({len(strays)}):")
            for s in strays:
                print(f"    {s['file_name']}: min_displacement={s['min_displacement']}")
            total_stray += len(strays)

        if dups:
            print(f"  ⚡ Duplicate ({len(dups)}):")
            for d in dups:
                print(f"    {d['file_name']} ≈ {d['duplicate_of']} (disp={d['displacement']:.4f})")
            total_dup += len(dups)

        if not groups and not blurs and not strays and not dups:
            print(f"  (no panorama groups, no issues)")

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Panorama groups: {total_groups} ({total_photos} photos)")
    print(f"  Blur detected:   {total_blur}")
    print(f"  Stray photos:    {total_stray}")
    print(f"  Duplicates:      {total_dup}")
    print()


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------

def step1_cluster(catalog_path, folder_filter, output_path, dry_run=False):
    """Step 1: Time clustering, mark yellow in LR."""
    print(f"Catalog: {catalog_path}")
    if folder_filter:
        print(f"Folder filter: {folder_filter}")
    if dry_run:
        print("DRY RUN MODE — catalog will NOT be modified\n")

    # 1. Load photos
    print("[1/4] Loading photos from catalog...")
    photos = get_photos_from_catalog(catalog_path, folder_filter)
    print(f"  Found {len(photos)} non-JPG photos")

    if len(photos) < 2:
        print("  Not enough photos")
        return None

    # 2. Extract EXIF
    print("[2/4] Extracting EXIF data...")
    for i, photo in enumerate(photos):
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(photos)}")
        photo["exif"] = extract_exif(photo["file_path"])

    valid = [p for p in photos if p["exif"] is not None]
    print(f"  EXIF extracted: {len(valid)} valid / {len(photos)} total")

    if len(valid) < 2:
        print("  Not enough photos with valid EXIF")
        return None

    # 3. Cluster
    print("[3/4] Clustering by EXIF identity + time...")
    clusters = cluster_by_exif_time(valid)
    print(f"  Found {len(clusters)} candidate cluster(s)")

    if not clusters:
        print("  No panorama candidates detected")
        return None

    print_cluster_summary(clusters)

    # 4. Save cluster data for Step 2 (no color marking — only Step 2 marks red)
    print("[4/4] Saving cluster data...")
    save_clusters(clusters, output_path)
    return clusters


def step2_validate(cluster_data_path, catalog_path, dry_run=False):
    """Step 2: ORB validation within clusters, mark confirmed groups red."""
    if not os.path.exists(cluster_data_path):
        print(f"ERROR: Cluster data not found: {cluster_data_path}")
        print("Run Step 1 first to generate cluster data.")
        sys.exit(1)

    with open(cluster_data_path) as f:
        data = json.load(f)

    clusters = data.get("clusters", [])
    print(f"\n{'=' * 60}")
    print(f"Step 2: ORB Validation + Panorama Classification")
    print(f"{'=' * 60}")
    print(f"Blur:     Laplacian < median × {BLUR_RATIO_THRESHOLD} → removed from cluster")
    print(f"Duplicate: ≤ {DUPLICATE_DISPLACEMENT_MAX:.1%} displacement → keep sharpest")
    print(f"Panorama:  {PANORAMA_DISPLACEMENT_MIN:.0%}–{PANORAMA_DISPLACEMENT_MAX:.0%} displacement "
          f"(aerial: ≤{PANORAMA_DISPLACEMENT_MAX_AERIAL:.1%}) "
          f"+ scale [{SCALE_MIN:.2f}–{SCALE_MAX:.2f}]")
    print(f"Stray:    > {PANORAMA_DISPLACEMENT_MAX:.0%} (or >{PANORAMA_DISPLACEMENT_MAX_AERIAL:.1%} for aerial) "
          f"or scale out of [{SCALE_MIN:.2f}–{SCALE_MAX:.2f}]")
    print(f"Clusters to analyze: {len(clusters)}")

    preview_cache = {}
    all_results = []

    for ci, cdata in enumerate(clusters):
        photos = cdata["photos"]
        print(f"\n── Cluster {ci + 1} ({len(photos)} photos) ──")

        for p in photos:
            # Reconstruct minimal photo dict
            p["capture_time"] = (_parse_time(p["capture_time"])
                                 if p.get("capture_time") else None)

        # Pre-flight: check how many previews will load
        preview_ok = 0
        for p in photos:
            fp = p.get("file_path", "")
            if fp and os.path.exists(fp):
                preview_ok += 1
            else:
                print(f"  MISSING: {p.get('file_name', '?')} → {fp}")
        if preview_ok < len(photos):
            print(f"  Files found: {preview_ok}/{len(photos)}")

        result = analyze_cluster(photos, preview_cache)

        # Attach name lookup for display
        result["_pid_to_name"] = {str(p["id_local"]): p["file_name"] for p in photos}
        all_results.append(result)

    # Collect panorama groups directly from cluster results (no inter-cluster merge).
    all_pano_groups = []

    for ci, result in enumerate(all_results):
        cdata = clusters[ci]
        photos = cdata["photos"]
        pid_to_photo = {p["id_local"]: p for p in photos}

        for comp in result.get("panorama_groups", []):
            group_photos = [pid_to_photo[pid] for pid in comp if pid in pid_to_photo]
            if len(group_photos) >= MIN_PANORAMA_SIZE:
                all_pano_groups.append(group_photos)

    print_panorama_results(all_results)

    print(f"\n  Total panorama groups found: {len(all_pano_groups)}")
    print(f"  PANO_COLOR = {PANO_COLOR!r}")

    # --- Collect all photo IDs across all clusters ---
    all_cluster_pids = set()
    for cdata in clusters:
        for p in cdata["photos"]:
            all_cluster_pids.add(p["id_local"])

    # Collect confirmed panorama photo IDs
    all_confirmed_pids = set()
    for group in all_pano_groups:
        all_confirmed_pids.update(p["id_local"] for p in group)

    # --- Unstack ALL cluster photos, then re-stack only confirmed groups ---
    if not dry_run and all_cluster_pids:
        unstack_photos(catalog_path, all_cluster_pids)
        print(f"  Unstacked {len(all_cluster_pids)} photo(s) from all clusters")

    # --- Apply to catalog: stack + mark confirmed panorama groups ---
    if not dry_run and all_pano_groups:
        print(f"Applying panorama groups... (PANO_COLOR={PANO_COLOR!r})")

        for gi, group in enumerate(all_pano_groups):
            pids = [p["id_local"] for p in group]
            # Stack + mark red
            if stack_group(catalog_path, group, gi):
                mark_color(catalog_path, pids, PANO_COLOR)
                names = ", ".join(p["file_name"] for p in group)
                print(f"  Group {gi + 1}: {len(pids)} photos → stacked + red [{names}]")

        print(f"\n  Total: {len(all_pano_groups)} panorama group(s), "
              f"{len(all_confirmed_pids)} photos marked red")
    elif dry_run:
        print("\nDRY RUN — catalog not modified")
        print(f"  Would unstack {len(all_cluster_pids)} photo(s) from all clusters")
        for gi, group in enumerate(all_pano_groups):
            names = ", ".join(p["file_name"] for p in group)
            print(f"  Would mark group {gi + 1}: {names}")

    # --- Clean up photos that were in clusters but NOT in any final panorama group ---
    if not dry_run:
        leftover_pids = all_cluster_pids - all_confirmed_pids
        if leftover_pids:
            mark_color(catalog_path, list(leftover_pids), "")
            unstack_photos(catalog_path, list(leftover_pids))
            print(f"  Cleaned up {len(leftover_pids)} non-panorama photo(s) from clusters")
    else:
        leftover_pids = all_cluster_pids - all_confirmed_pids
        if leftover_pids:
            print(f"  Would clean up {len(leftover_pids)} non-panorama photo(s) from clusters")

    # Save results
    save_validation_results(all_results, all_pano_groups, cluster_data_path)


def save_clusters(clusters, output_path):
    """Save cluster data to JSON for Step 2 consumption."""
    data = {
        "num_clusters": len(clusters),
        "clusters": [],
    }
    for ci, cluster in enumerate(clusters):
        cdata = {
            "cluster_index": ci,
            "num_photos": len(cluster),
            "photos": [],
        }
        for photo in cluster:
            cdata["photos"].append({
                "id_local": photo["id_local"],
                "file_path": photo["file_path"],
                "file_name": photo["file_name"],
                "capture_time": photo["capture_time"].isoformat()
                if photo["capture_time"] else None,
                "exif": {
                    k: (float(v) if isinstance(v, (int, float)) else str(v))
                    for k, v in photo["exif"].items()
                },
            })
        data["clusters"].append(cdata)

    with open(output_path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Cluster data saved to: {output_path}")


def save_validation_results(all_results, pano_groups, cluster_data_path):
    """Save Step 2 results alongside cluster data."""
    out_path = cluster_data_path.replace(".json", "_results.json")

    groups_data = []
    for gi, group in enumerate(pano_groups):
        groups_data.append({
            "group_index": gi,
            "num_photos": len(group),
            "photos": [
                {
                    "id_local": p["id_local"],
                    "file_name": p["file_name"],
                    "file_path": p["file_path"],
                }
                for p in group
            ],
        })

    output = {
        "num_panorama_groups": len(pano_groups),
        "panorama_groups": groups_data,
        "per_cluster_details": [],
    }
    for ci, result in enumerate(all_results):
        output["per_cluster_details"].append({
            "cluster_index": ci,
            "panorama_groups": result.get("panorama_groups", []),
            "blur_photos": result.get("blur_photos", []),
            "stray_photos": result.get("stray_photos", []),
            "duplicate_photos": result.get("duplicate_photos", []),
            "laplacian_scores": result.get("lap_scores", {}),
        })

    with open(out_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Results saved to: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    global CLUSTER_GAP_MAX

    parser = argparse.ArgumentParser(
        description="Detect panorama stitching groups in Lightroom catalog.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Step 1: detect panorama candidates (no color marking)
  python detect_panorama.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1"

  # Step 1 + Step 2: full detection with ORB validation (marks red)
  python detect_panorama.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1" \\
    --validate

  # Dry-run: detect without modifying catalog
  python detect_panorama.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1" \\
    --dry-run

  # Custom cluster gap threshold
  python detect_panorama.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1" \\
    --cluster-gap 10 \\
    --validate
        """,
    )
    parser.add_argument(
        "--catalog", "-c",
        required=True,
        help="Path to Lightroom catalog (.lrcat file)",
    )
    parser.add_argument(
        "--folder", "-f",
        default=None,
        help="Folder name filter (e.g. '1222/CARD1')",
    )
    parser.add_argument(
        "--validate", "-v",
        action="store_true",
        help="Run Step 2 + Step 3: ORB validation + inter-cluster merge",
    )
    parser.add_argument(
        "--dry-run", "-n",
        action="store_true",
        help="Detect but do NOT modify the Lightroom catalog",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Path to save cluster data JSON (default: <catalog_dir>/panorama_clusters.json)",
    )
    parser.add_argument(
        "--cluster-gap",
        type=float,
        default=CLUSTER_GAP_MAX,
        help=f"Max time gap within cluster in seconds (default: {CLUSTER_GAP_MAX})",
    )

    args = parser.parse_args()

    catalog_path = os.path.expanduser(args.catalog)
    if not os.path.exists(catalog_path):
        print(f"ERROR: Catalog not found: {catalog_path}")
        sys.exit(1)

    if args.output:
        output_path = os.path.expanduser(args.output)
    else:
        output_dir = os.path.dirname(catalog_path)
        output_path = os.path.join(output_dir, "panorama_clusters.json")

    CLUSTER_GAP_MAX = args.cluster_gap

    if args.validate:
        step2_validate(output_path, catalog_path, dry_run=args.dry_run)
    else:
        step1_cluster(catalog_path, args.folder, output_path, dry_run=args.dry_run)
        if not args.dry_run:
            print("\nStep 1 complete. Candidates saved to JSON.")
            print("Run with --validate to run ORB verification (Step 2 + Step 3)")
            print("and mark confirmed groups red.")


