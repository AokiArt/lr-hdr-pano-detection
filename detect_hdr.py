#!/usr/bin/env python3
"""Detect exposure bracketing groups in Lightroom catalog.

Step 1 (default): Scan photos by EXIF + time interval pattern, identify bracketed
groups, stack each group in Lightroom and mark green.

Step 2 (--validate): Check each group for blurry shots (Laplacian variance)
and scene mismatches (SSIM structure comparison), flag anomalies.

Usage:
  python detect_HDR.py \
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \
    --folder "1222/CARD1"

  python detect_HDR.py \
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \
    --folder "1222/CARD1" \
    --validate
"""

import argparse
import json
import math
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone

# Step 1 only needs: Python 3 + exifread
# Step 2 (--validate) additionally needs: numpy, Pillow, scikit-image

# ---------------------------------------------------------------------------
# Dependencies (step 2 deps loaded on demand)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# ISO must match exactly within this tolerance
ISO_TOLERANCE = 0.01

# Minimum photos to form a group
MIN_GROUP_SIZE = 2

# Maximum gap between two consecutive bracket photos (seconds)
# If gap exceeds this, photos are split into separate groups.
# 15s handles night scenes where the brightest bracket has a long
# exposure (e.g. 6s) and its capture time naturally lags behind.
MAX_BRACKET_GAP = 15.0

# Laplacian variance ratio threshold for blur detection
BLUR_RATIO_THRESHOLD = 0.3

# Scene mismatch detection using homography decomposition (Stage 4)
# Displacement ratio = total_displacement / max(w, h). Resolution-independent.
MAX_DISPLACEMENT_RATIO = 0.015    # 1.5% — above this → different framing
SCALE_RATIO_MIN = 0.85            # scale from homography must be in [0.85, 1.15]
SCALE_RATIO_MAX = 1.15            # wide range — only catches extreme zoom (e.g. portrait↔landscape)
INLIERS_DISP_ONLY = 30             # inliers ≥ this → trust displacement alone, skip scale
                                   # below this → require both disp + scale (scale as backup
                                   # for sparse inliers clustered near image center)

# Minimum EV range within a bracket group (stops).
# Groups where the max shutter difference between any two photos is less
# than this are not real brackets (e.g. 1/15s vs 1/25s = 0.74 EV).
MIN_EV_RANGE = 1.0

ORPHAN_TIME_WINDOW = 30  # seconds — orphan must be within this many seconds
HDR_COLOR = "绿色"  # color label for confirmed HDR brackets
                          # of a group's first or last photo to be eligible for adoption


# ---------------------------------------------------------------------------
# EXIF extraction
# ---------------------------------------------------------------------------

# Try to find these aperture tags in order of preference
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

EXPOSURE_MODE_TAGS = [
    "EXIF ExposureMode",
    "MakerNote ExposureMode",
]

CAMERA_TAGS = [
    "Image Model",
    "EXIF LensModel",
]

FOCAL_LENGTH_TAGS = [
    "EXIF FocalLength",
    "Image FocalLength",
    "MakerNote FocalLength",
]


def extract_exif(file_path):
    """Extract key EXIF fields from a RAW/JPEG file.

    Returns dict with: camera_model, iso, aperture, shutter, exposure_mode,
    or None if file cannot be read.
    """
    import exifread

    try:
        with open(file_path, "rb") as f:
            tags = exifread.process_file(f, details=False, stop_tag=lambda t: False)
    except Exception:
        return None

    if not tags:
        return None

    # Camera model
    camera_model = ""
    for tag_name in CAMERA_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            camera_model = str(val).strip()
            if camera_model:
                break

    # Helper: exifread returns IfdTag objects — must convert via str first
    def _to_float(v):
        try:
            return float(str(v))
        except (ValueError, TypeError):
            return None

    # ISO
    iso = None
    for tag_name in ISO_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            iso = _to_float(val)
            if iso is not None:
                break

    # Aperture
    aperture = None
    for tag_name in APERTURE_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            aperture = _to_float(val)
            if aperture is not None:
                break

    # Shutter speed (as a float, e.g. 1/100 → 0.01)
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

    # Exposure mode
    exposure_mode = ""
    for tag_name in EXPOSURE_MODE_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            exposure_mode = str(val).strip()
            break

    # Focal length
    focal_length = None
    for tag_name in FOCAL_LENGTH_TAGS:
        val = tags.get(tag_name)
        if val is not None:
            focal_length = _to_float(val)
            if focal_length is not None:
                break

    return {
        "camera_model": camera_model,
        "iso": iso,
        "aperture": aperture,
        "shutter": shutter,
        "exposure_mode": exposure_mode,
        "focal_length": focal_length,
    }


def _try_rawpy_exif(file_path):
    """Fallback EXIF extraction via rawpy for RAW files."""
    try:
        import rawpy
        with rawpy.imread(file_path) as raw:
            return {
                "camera_model": str(raw.camera_whitebalance[1]) if hasattr(raw, 'camera_whitebalance') else "",
                "iso": float(getattr(raw, 'iso_speed', 0) or 0),
                "aperture": float(getattr(raw, 'aperture', 0) or 0),
                "shutter": float(getattr(raw, 'shutter', 0) or 0),
                "exposure_mode": "",
                "focal_length": None,
            }
    except Exception:
        return None


def _exif_key(photo):
    """Build EXIF identity key for matching: (model, iso, aperture, focal_length)."""
    exif = photo["exif"]
    return (
        exif.get("camera_model", ""),
        round(exif.get("iso", 0) or 0, 1),
        round(exif.get("aperture", 0) or 0, 2),
        round(exif.get("focal_length", 0) or 0, 1),
    )


# ---------------------------------------------------------------------------
# Time gap analysis
# ---------------------------------------------------------------------------

def _parse_time(ts_str):
    """Parse Lightroom catalog timestamp to datetime.

    Format: "2025-12-22T10:20:29.402"
    Parsed to second precision — gaps may be bursts (~0s) or manual (~5s).
    """
    try:
        return datetime.strptime(ts_str.strip()[:19], "%Y-%m-%dT%H:%M:%S").replace(
            tzinfo=timezone.utc
        )
    except (ValueError, IndexError):
        return None


def compute_gaps(photos):
    """Compute time gaps (seconds) between consecutive photos."""
    gaps = []
    for i in range(1, len(photos)):
        t0 = photos[i - 1]["capture_time"]
        t1 = photos[i]["capture_time"]
        if t0 and t1:
            gaps.append((t1 - t0).total_seconds())
    return gaps



# ---------------------------------------------------------------------------
# Grouping algorithm
# ---------------------------------------------------------------------------

def detect_groups(photos):
    """Main grouping algorithm.

    Scans photos chronologically. Groups photos that share:
      - Same camera model
      - Same ISO (within tolerance)
      - Same aperture
      - Unique shutter speeds within the group
      - Consecutive photos within MAX_BRACKET_GAP seconds

    Args:
        photos: list of dicts sorted by capture_time, each with:
            id_local, file_path, capture_time, exif

    Returns:
        list of groups, each group = list of photo dicts
    """
    if len(photos) < 2:
        return [], []

    groups = []
    orphans = []
    current = [photos[0]]

    for i in range(1, len(photos)):
        prev = current[-1]
        curr = photos[i]

        prev_t = prev["capture_time"]
        curr_t = curr["capture_time"]

        if prev_t is None or curr_t is None:
            _close_group(groups, current, orphans)
            current = [curr]
            continue

        gap = (curr_t - prev_t).total_seconds()
        if gap < 0:
            _close_group(groups, current, orphans)
            current = [curr]
            continue

        # Check EXIF identity
        if _exif_key(prev) != _exif_key(curr):
            _close_group(groups, current, orphans)
            current = [curr]
            continue

        # Check shutter differs from all in group
        curr_shutter = round(curr["exif"].get("shutter", 0) or 0, 6)
        group_shutters = {
            round(p["exif"].get("shutter", 0) or 0, 6) for p in current
        }

        if curr_shutter in group_shutters:
            # Same shutter speed → new bracket burst starts here
            _close_group(groups, current, orphans)
            current = [curr]
            continue

        # EXIF matches, shutter unique → check time gap
        if gap <= MAX_BRACKET_GAP:
            current.append(curr)
        else:
            # Gap too large → close current group, start new
            _close_group(groups, current, orphans)
            current = [curr]

    # Don't forget the last group
    _close_group(groups, current, orphans)

    return groups, orphans


def _close_group(groups, current, orphans=None):
    """Add current group to groups list if it has enough photos.

    Single-photo groups (< MIN_GROUP_SIZE) are saved as 'orphans' for
    potential adoption in Step 2.
    """
    if len(current) >= MIN_GROUP_SIZE:
        groups.append(list(current))
    elif orphans is not None and len(current) == 1:
        orphans.append({
            "photo": dict(current[0]),
            "adjacent_group_idx": len(groups),
        })
    current.clear()


def refine_orphans(groups, raw_orphans, time_window=ORPHAN_TIME_WINDOW):
    """Filter orphans to only those within time_window of a group's boundary.

    An orphan is eligible for adoption only if its capture time is within
    time_window seconds BEFORE the group's first photo or AFTER the group's
    last photo. If an orphan falls within the window of multiple groups,
    it is assigned to the closest one.

    Returns filtered orphans list. Groups are NOT modified.
    """
    refined = []
    for orphan in raw_orphans:
        photo = orphan["photo"]
        t = photo.get("capture_time")
        if t is None:
            continue

        best_gi = None
        best_dist = float("inf")

        for gi, group in enumerate(groups):
            first_t = group[0].get("capture_time")
            last_t = group[-1].get("capture_time")
            if first_t is None or last_t is None:
                continue

            if t < first_t:
                dist = (first_t - t).total_seconds()
            elif t > last_t:
                dist = (t - last_t).total_seconds()
            else:
                # t is within the group's own time range — shouldn't happen
                # for true orphans, but skip if it does
                continue

            if dist <= time_window and dist < best_dist:
                best_dist = dist
                best_gi = gi

        if best_gi is not None:
            refined.append({
                "photo": photo,
                "adjacent_group_idx": best_gi,
            })

    return refined


# ---------------------------------------------------------------------------
# Lightroom catalog operations
# ---------------------------------------------------------------------------

def get_photos_from_catalog(catalog_path, folder_filter=None):
    """Query photos from Lightroom catalog.

    Returns list of dicts with: id_local, capture_time, file_path, file_name
    """
    conn = sqlite3.connect(catalog_path)
    conn.row_factory = sqlite3.Row

    query = """
        SELECT i.id_local, i.captureTime, i.fileFormat,
               f.idx_filename, fo.pathFromRoot, rf.absolutePath, rf.name AS volume
        FROM Adobe_images i
        JOIN AgLibraryFile f ON i.rootFile = f.id_local
        JOIN AgLibraryFolder fo ON f.folder = fo.id_local
        JOIN AgLibraryRootFolder rf ON fo.rootFolder = rf.id_local
        WHERE i.fileFormat != 'JPG'
        ORDER BY i.captureTime, f.idx_filename
    """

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
            ORDER BY i.captureTime, f.idx_filename
        """
        like = f"%{folder_filter}%"
        rows = conn.execute(query, (like, like, like)).fetchall()
    else:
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
            # Try Spotlight search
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


def stack_and_label(catalog_path, group, group_index):
    """Create a stack in Lightroom catalog and mark photos green.

    Returns True on success.
    """
    try:
        conn = sqlite3.connect(catalog_path)
        stack_uuid = str(uuid.uuid4()).upper()

        # Create stack
        conn.execute(
            "INSERT INTO AgLibraryFolderStack (id_global, collapsed) VALUES (?, 1)",
            (stack_uuid,),
        )
        stack_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        # Add photos to stack
        for pos, photo in enumerate(group, 1):
            conn.execute(
                "INSERT INTO AgLibraryFolderStackImage (image, position, stack) "
                "VALUES (?, ?, ?)",
                (photo["id_local"], pos, stack_id),
            )

        # Mark green
        photo_ids = [p["id_local"] for p in group]
        conn.execute(
            "UPDATE Adobe_images SET colorLabels = ? "
            "WHERE id_local IN ({})".format(",".join("?" * len(photo_ids))),
            [HDR_COLOR] + photo_ids,
        )

        conn.commit()
        conn.close()
        return True

    except Exception as e:
        print(f"  ERROR stacking group {group_index + 1}: {e}")
        return False


# ---------------------------------------------------------------------------
# Step 2: Quality validation
# ---------------------------------------------------------------------------

def prepare_raw_laplacian(file_path):
    """Extract embedded JPEG preview for Laplacian blur detection.

    Uses the same 1024px preview as ORB matching, avoiding full RAW decode.
    The monotonicity check only needs relative sharpness comparison, not
    absolute sensor values, so the preview is sufficient.
    """
    return prepare_preview(file_path, max_size=1024)


def mark_rating(catalog_path, photo_ids, rating):
    """Set star rating on photos in Lightroom catalog.

    Args:
        rating: 1.0-5.0 (float), or 0.0 to clear.
    """
    if not photo_ids:
        return
    try:
        conn = sqlite3.connect(catalog_path)
        placeholders = ",".join("?" * len(photo_ids))
        conn.execute(
            f"UPDATE Adobe_images SET rating = ? "
            f"WHERE id_local IN ({placeholders})",
            [rating] + list(photo_ids),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"  WARNING: Failed to update rating: {e}")


def unstack_ungreen(catalog_path, photo_ids):
    """Remove photos from their LR stack, clear green label and star rating.

    Call this for photos that are removed from any group (scene mismatch,
    duplicate, group dissolution). Clears ALL labels: color + rating.
    """
    if not photo_ids:
        return
    try:
        conn = sqlite3.connect(catalog_path)
        pid_list = list(photo_ids)
        placeholders = ",".join("?" * len(pid_list))

        # Find stack IDs for these photos
        stack_ids = conn.execute(
            f"SELECT DISTINCT stack FROM AgLibraryFolderStackImage "
            f"WHERE image IN ({placeholders})",
            pid_list,
        ).fetchall()

        # Remove photos from stacks
        conn.execute(
            f"DELETE FROM AgLibraryFolderStackImage "
            f"WHERE image IN ({placeholders})",
            pid_list,
        )

        # Clear green label + star rating
        conn.execute(
            f"UPDATE Adobe_images SET colorLabels = '', rating = 0 "
            f"WHERE id_local IN ({placeholders})",
            pid_list,
        )

        # Clean up empty stacks
        for (sid,) in stack_ids:
            count = conn.execute(
                "SELECT COUNT(*) FROM AgLibraryFolderStackImage WHERE stack = ?",
                (sid,),
            ).fetchone()[0]
            if count == 0:
                conn.execute(
                    "DELETE FROM AgLibraryFolderStack WHERE id_local = ?",
                    (sid,),
                )

        conn.commit()
        conn.close()
    except Exception as e:
        print(f"  WARNING: Failed to unstack/ungreen: {e}")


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

    # Resize
    h, w = img.shape
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def laplacian_variance(gray):
    """Compute Laplacian variance (sharpness). Higher = sharper. Uses OpenCV."""
    import cv2
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def orb_similarity(gray_a, gray_b):
    """ORB + RANSAC homography matching with geometric decomposition.

    Returns:
      (num_matches, num_inliers, displacement_ratio, scale_ratio)
      displacement_ratio = mean inlier displacement / max(w, h) — resolution-independent.
        Uses ALL inlier points (not just center) to catch pure-rotation cases.
      scale_ratio from homography affine decomposition (1.0 = same scale)
    """
    import cv2
    import numpy as np

    orb = cv2.ORB_create(nfeatures=500)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    if des_a is None or des_b is None or len(des_a) < 4 or len(des_b) < 4:
        return 0, 0, float('inf'), 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des_a, des_b)

    if len(matches) < 4:
        return len(matches), 0, float('inf'), 0.0

    src_pts = np.float32([kp_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = int(np.sum(mask)) if H is not None else 0

    if H is not None and inliers > 0:
        h, w = gray_a.shape
        max_dim = float(max(w, h))
        # Average displacement of ALL inlier points — catches pure rotation
        # where the center stays but edges move
        inlier_mask = mask.ravel() == 1
        inlier_src = src_pts[inlier_mask]
        inlier_warped = cv2.perspectiveTransform(inlier_src, H)
        diffs = inlier_warped - inlier_src
        disp_per_point = np.sqrt(diffs[:, 0, 0] ** 2 + diffs[:, 0, 1] ** 2)
        avg_disp = float(np.mean(disp_per_point))
        disp_ratio = avg_disp / max_dim if max_dim > 0 else float('inf')

        # Scale ratio from affine part of homography
        scale = np.sqrt(abs(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]))
        return len(matches), inliers, disp_ratio, scale
    else:
        # H not computable or no inliers — photos are unrelated
        return len(matches), inliers, -1.0, -1.0


def validate_group(group, preview_cache, raw_lap_cache):
    """Validate one bracket group: check scene mismatch (ORB) first, then blur (Laplacian).

    Scene mismatch: ORB + RANSAC homography on JPEG previews at 1024px.
    Removes photos with different framing (displacement > 1.5% or scale outside [0.85,1.15]).

    Blur detection: sort remaining photos by shutter brightness.
    Laplacian should increase with brightness. If a brighter photo has lower
    Laplacian than a darker one → potentially blurry (1-star flag).

    Returns dict with: blur_flags, scene_mismatch_flags, removed_pids, remaining_pids.
    """
    import numpy as np
    import cv2

    if len(group) < 2:
        return {"blur_flags": [], "scene_mismatch_flags": [], "summary": "too small"}

    photo_map = {photo["id_local"]: photo for photo in group}

    # --- ORB scene matching (homography-based) — run FIRST to remove misaligned photos ---
    previews = {}
    for photo in group:
        img = preview_cache.get(photo["file_path"])
        if img is None:
            img = prepare_preview(photo["file_path"])
            preview_cache[photo["file_path"]] = img
        previews[photo["id_local"]] = img

    valid_previews = {k: v for k, v in previews.items() if v is not None}
    scene_flags = []
    removed_pids = set()
    remaining_pids = set()

    if len(valid_previews) >= 2:
        valid_pids = list(valid_previews.keys())

        # Pairwise ORB + homography decomposition
        pairwise = {}
        for i in range(len(valid_pids)):
            for j in range(i + 1, len(valid_pids)):
                a, b = valid_pids[i], valid_pids[j]
                matches, inliers, disp_r, scale_r = orb_similarity(
                    valid_previews[a], valid_previews[b])
                if inliers >= INLIERS_DISP_ONLY:
                    # Many inliers → displacement average is reliable,
                    # skip scale to avoid dark-image homography distortion
                    is_compat = (disp_r >= 0 and disp_r < MAX_DISPLACEMENT_RATIO)
                else:
                    # Few inliers → could cluster near center, scale needed as backup
                    is_compat = (disp_r >= 0 and scale_r >= 0
                                 and disp_r < MAX_DISPLACEMENT_RATIO
                                 and SCALE_RATIO_MIN <= scale_r <= SCALE_RATIO_MAX)
                pairwise[(min(a, b), max(a, b))] = {
                    "matches": matches,
                    "inliers": inliers,
                    "displacement_ratio": round(disp_r, 4) if disp_r >= 0 else None,
                    "scale_ratio": round(scale_r, 4) if scale_r >= 0 else None,
                    "compatible": is_compat,
                }

        # Build compatibility graph: incompatible pairs break the group
        compat_graph = {}
        for (a, b), info in pairwise.items():
            ok = info["compatible"]
            compat_graph[(a, b)] = ok
            compat_graph[(b, a)] = ok

        # Keep photos compatible with at least one other photo in the group
        remaining_pids = set()
        removed_pids = set()
        for pid in valid_pids:
            has_compat = False
            for other_pid in valid_pids:
                if other_pid == pid:
                    continue
                key = (min(pid, other_pid), max(pid, other_pid))
                if compat_graph.get(key, False):
                    has_compat = True
                    break
            if has_compat:
                remaining_pids.add(pid)
            else:
                removed_pids.add(pid)

        # Flag removed photos with geometric detail
        for pid in removed_pids:
            fname = photo_map.get(pid, {}).get("file_name", str(pid))
            pair_detail = {}
            for other_pid in valid_pids:
                if other_pid == pid:
                    continue
                key = (min(pid, other_pid), max(pid, other_pid))
                info = pairwise.get(key, {})
                other_name = photo_map.get(other_pid, {}).get("file_name", str(other_pid))
                pair_detail[other_name] = {
                    "matches": info.get("matches", 0),
                    "inliers": info.get("inliers", 0),
                    "displacement_ratio": info.get("displacement_ratio"),
                    "scale_ratio": info.get("scale_ratio"),
                    "compatible": info.get("compatible"),
                }
            # Summarise why it was removed: find the worst offending pair
            reasons = []
            for other_name, detail in pair_detail.items():
                if detail.get("compatible") is False:
                    dr = detail.get("displacement_ratio", 0) or 0
                    sr = detail.get("scale_ratio", 0) or 0
                    parts = []
                    if dr >= MAX_DISPLACEMENT_RATIO:
                        parts.append(f"位移={dr:.1%}(>{MAX_DISPLACEMENT_RATIO:.1%})")
                    if sr != 0 and (sr < SCALE_RATIO_MIN or sr > SCALE_RATIO_MAX):
                        parts.append(f"缩放={sr:.3f}(∉[{SCALE_RATIO_MIN},{SCALE_RATIO_MAX}])")
                    if parts:
                        reasons.append(f"↔{other_name}: {', '.join(parts)}")
            scene_flags.append({
                "photo_id": pid,
                "file_name": fname,
                "pairwise": pair_detail,
                "reason": "different_framing",
                "reason_detail": "; ".join(reasons) if reasons else "incompatible with all others",
            })

    # --- Laplacian blur detection (monotonicity check, uses JPEG preview) ---
    # Runs AFTER scene matching so we only flag blur on confirmed same-scene photos.
    raw_laps = {}      # pid → laplacian_var
    shutter_map = {}   # pid → shutter (from EXIF, not rawpy)
    for photo in group:
        pid = photo["id_local"]
        shutter_map[pid] = float(photo["exif"].get("shutter", 0) or 0)

        if photo["file_path"] in raw_lap_cache:
            gray = raw_lap_cache[photo["file_path"]]
        else:
            gray = prepare_raw_laplacian(photo["file_path"])
            raw_lap_cache[photo["file_path"]] = gray

        if gray is not None:
            raw_laps[pid] = laplacian_variance(gray)

    blur_flags = []
    if len(raw_laps) >= 2:
        # Sort by shutter (larger = brighter): +2EV, 0EV, -2EV, ...
        sorted_pids = sorted(raw_laps.keys(),
                             key=lambda pid: shutter_map.get(pid, 0), reverse=True)

        # Monotonicity check: each step brighter→darker, Laplacian should decrease
        for i in range(len(sorted_pids) - 1):
            pid_bright = sorted_pids[i]
            pid_dark = sorted_pids[i + 1]
            lap_bright = raw_laps[pid_bright]
            lap_dark = raw_laps[pid_dark]
            shutter_bright = shutter_map.get(pid_bright, 0)
            shutter_dark = shutter_map.get(pid_dark, 0)

            ratio = lap_bright / lap_dark if lap_dark > 0 else float('inf')
            fname = photo_map.get(pid_bright, {}).get("file_name", str(pid_bright))
            fname_dark = photo_map.get(pid_dark, {}).get("file_name", str(pid_dark))

            # Rule 1: brighter should have >= Laplacian than darker
            # If brighter is lower → brighter photo is potentially blurry
            if lap_bright < lap_dark:
                blur_flags.append({
                    "photo_id": pid_bright,
                    "file_name": fname,
                    "laplacian": round(lap_bright, 1),
                    "darker_photo": fname_dark,
                    "darker_laplacian": round(lap_dark, 1),
                    "ratio": round(ratio, 3),
                    "reason": "brighter_lower",
                })

        # Note: only the monotonicity check (Rule 1) is used. Ratio-based
        # checks are unreliable because normal 0EV/-2EV ratios range 4-9x
        # depending on camera, sensor, and scene brightness.
        #
        # The darkest photo(s) in the group are a blind spot —
        # we cannot distinguish "naturally low Laplacian due to underexposure"
        # from "blurry". They are intentionally left unflagged.

    return {
        "blur_flags": blur_flags,
        "scene_mismatch_flags": scene_flags,
        "removed_pids": list(removed_pids),
        "remaining_pids": list(remaining_pids),
        "raw_laplacian_scores": {str(k): {
            "laplacian": round(v, 1),
            "shutter": round(shutter_map.get(k, 0), 6),
        } for k, v in raw_laps.items()},
    }


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_group_summary(groups):
    """Print human-readable summary of detected groups."""
    print(f"\n{'=' * 60}")
    print(f"Detected {len(groups)} bracketing group(s)")
    print(f"{'=' * 60}")

    for gi, group in enumerate(groups):
        n = len(group)
        times = [p["capture_time"] for p in group]
        gaps = compute_gaps(group)
        shutters = [
            round(p["exif"].get("shutter", 0) or 0, 4) for p in group
        ]

        t0 = times[0].strftime("%H:%M:%S") if times[0] else "?"
        t1 = times[-1].strftime("%H:%M:%S") if times[-1] else "?"
        gap_str = ", ".join(f"{g:.2f}s" for g in gaps)
        shutter_str = ", ".join(f"1/{int(1/s):.0f}" if s > 0 else "?" for s in shutters)
        names = ", ".join(p["file_name"] for p in group)

        print(f"\n  Group {gi + 1}: {n} photos  [{t0} → {t1}]")
        print(f"    Files:   {names}")
        print(f"    Shutter: {shutter_str}")
        print(f"    Gaps:    {gap_str}")

    print()


def save_group_data(groups, orphans, output_path):
    """Save group data to JSON for step 2 consumption."""
    data = {
        "num_groups": len(groups),
        "num_orphans": len(orphans),
        "groups": [],
        "orphans": [],
    }
    for gi, group in enumerate(groups):
        group_data = {
            "group_index": gi,
            "num_photos": len(group),
            "photos": [],
        }
        for photo in group:
            group_data["photos"].append({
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
        data["groups"].append(group_data)

    for oi, orphan in enumerate(orphans):
        photo = orphan["photo"]
        data["orphans"].append({
            "adjacent_group_idx": orphan["adjacent_group_idx"],
            "photo": {
                "id_local": photo["id_local"],
                "file_path": photo["file_path"],
                "file_name": photo["file_name"],
                "capture_time": photo["capture_time"].isoformat()
                if photo["capture_time"] else None,
                "exif": {
                    k: (float(v) if isinstance(v, (int, float)) else str(v))
                    for k, v in photo["exif"].items()
                },
            },
        })

    with open(output_path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Group data saved to: {output_path}")


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------

def step1_detect(catalog_path, folder_filter, group_data_path):
    """Step 1: Detect bracket groups, save to JSON (no catalog changes)."""
    print(f"Catalog: {catalog_path}")
    if folder_filter:
        print(f"Folder filter: {folder_filter}")

    # 1. Get photos from catalog
    print("\n[1/4] Loading photos from catalog...")
    photos = get_photos_from_catalog(catalog_path, folder_filter)
    print(f"  Found {len(photos)} non-JPG photos in catalog")

    if len(photos) < 2:
        print("  Not enough photos to detect brackets")
        return

    # 2. Extract EXIF
    print("[2/4] Extracting EXIF data...")
    for i, photo in enumerate(photos):
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(photos)}")
        photo["exif"] = extract_exif(photo["file_path"])
        if photo["exif"] is None:
            photo["exif"] = _try_rawpy_exif(photo["file_path"])

    valid = [p for p in photos if p["exif"] is not None]
    print(f"  EXIF extracted: {len(valid)} valid / {len(photos)} total")

    if len(valid) < 2:
        print("  Not enough photos with valid EXIF")
        return

    # 3. Detect groups
    print("[3/4] Detecting bracket groups...")
    groups, raw_orphans = detect_groups(valid)
    print(f"  Found {len(groups)} bracket group(s), {len(raw_orphans)} single(s)")

    # Filter orphans by time proximity to group boundaries
    orphans = refine_orphans(groups, raw_orphans)
    filtered = len(raw_orphans) - len(orphans)
    if filtered > 0:
        print(f"  Time filter (±{ORPHAN_TIME_WINDOW}s): {filtered} out of range, {len(orphans)} eligible orphans")
    else:
        print(f"  Time filter (±{ORPHAN_TIME_WINDOW}s): all {len(orphans)} eligible")

    if not groups:
        print("  No bracket groups detected")

    print_group_summary(groups)
    if orphans:
        orphan_names = [o["photo"]["file_name"] for o in orphans]
        print(f"\n  Orphans (within ±{ORPHAN_TIME_WINDOW}s of group, eligible for adoption):")
        for oi, o in enumerate(orphans):
            p = o["photo"]
            print(f"    {oi + 1}. {p['file_name']}  →  group {o['adjacent_group_idx'] + 1}")

    # 4. Save group data for step 2 (no catalog changes — green labeling deferred to Step 2)
    print("\n[4/4] Saving group data...")
    save_group_data(groups, orphans, group_data_path)

    if groups:
        print(f"\nDone. {len(groups)} bracket group(s) detected, {len(orphans)} orphan(s).")
    else:
        print(f"\nDone. No bracket groups found. {len(orphans)} orphan(s) saved for review.")
    print(f"Run with --validate for Step 2 quality validation + green labeling.")


# ---------------------------------------------------------------------------
# Step 2 — Phase 1: Orphan Adoption
# ---------------------------------------------------------------------------

def _load_preview(file_path, preview_cache):
    """Load JPEG preview with caching."""
    if file_path not in preview_cache:
        preview_cache[file_path] = prepare_preview(file_path)
    return preview_cache[file_path]


def _load_raw_lap(file_path, raw_lap_cache):
    """Decode RAW and compute Laplacian variance, with caching."""
    if file_path not in raw_lap_cache:
        raw_lap_cache[file_path] = prepare_raw_laplacian(file_path)
    gray = raw_lap_cache[file_path]
    if gray is not None:
        return laplacian_variance(gray)
    return None


def adopt_orphans(orphans, groups, preview_cache):
    """Phase 1: Try to adopt orphan photos into adjacent groups using ORB.

    An orphan is adopted ONLY if its JPEG preview is geometrically compatible
    (displacement ≤ 1.5% AND scale ∈ [0.85,1.15]) with ALL photos in the
    adjacent group. Uses the same geometric compatibility check as Phase 3
    scene mismatch detection. If homography cannot be computed (matches < 4),
    the orphan is NOT adopted.

    Groups are modified in-place. Returns adoption log.
    """
    import numpy as np

    adoption_log = []

    for oi, orphan in enumerate(orphans):
        photo = orphan["photo"]
        adj_idx = orphan["adjacent_group_idx"]

        orphan_preview = _load_preview(photo["file_path"], preview_cache)
        if orphan_preview is None:
            continue

        if 0 <= adj_idx < len(groups):
            group = groups[adj_idx]
            all_compat = True

            for member in group["photos"]:
                member_preview = _load_preview(member["file_path"], preview_cache)
                if member_preview is None:
                    continue

                _, inliers, disp_r, scale_r = orb_similarity(
                    orphan_preview, member_preview)

                if disp_r >= 0:
                    # Homography computed → check geometric compatibility
                    if inliers >= INLIERS_DISP_ONLY:
                        is_compat = (disp_r < MAX_DISPLACEMENT_RATIO)
                    else:
                        is_compat = (scale_r >= 0
                                     and disp_r < MAX_DISPLACEMENT_RATIO
                                     and SCALE_RATIO_MIN <= scale_r <= SCALE_RATIO_MAX)
                    if not is_compat:
                        all_compat = False
                        break
                else:
                    # H not computable (matches < 4) → completely unrelated
                    all_compat = False
                    break

            if all_compat and len(group["photos"]) > 0:
                group["photos"].append(dict(photo))
                group["num_photos"] = len(group["photos"])
                group.setdefault("adopted_orphans", []).append(oi)
                adoption_log.append({
                    "orphan_index": oi,
                    "file_name": photo["file_name"],
                    "adopted_into_group": adj_idx,
                })

    return adoption_log


# ---------------------------------------------------------------------------
# Step 2 — Phase 2: Duplicate Shutter Resolution
# ---------------------------------------------------------------------------

def resolve_duplicate_shutters(group, raw_lap_cache):
    """Phase 2: Remove duplicate-shutter photos, keeping the sharpest.

    For each shutter value that appears more than once in the group,
    keep the photo with the highest Laplacian variance, remove the rest.
    Returns list of removed photo IDs.
    """
    # Group photos by shutter value
    shutter_groups = {}
    for photo in group["photos"]:
        shutter = round(float(photo["exif"].get("shutter", 0) or 0), 6)
        shutter_groups.setdefault(shutter, []).append(photo)

    removed_pids = []
    for shutter, photos in shutter_groups.items():
        if len(photos) <= 1:
            continue

        # Score by Laplacian sharpness
        scored = []
        for p in photos:
            lap = _load_raw_lap(p["file_path"], raw_lap_cache) or 0
            scored.append((lap, p))

        scored.sort(key=lambda x: x[0], reverse=True)
        keep_id = scored[0][1]["id_local"]

        for _lap, p in scored[1:]:
            removed_pids.append(p["id_local"])

        # Update group: remove the non-kept duplicates
        remove_ids = {p["id_local"] for _, p in scored[1:]}
        group["photos"] = [p for p in group["photos"] if p["id_local"] not in remove_ids]

    group["num_photos"] = len(group["photos"])
    return removed_pids


def step2_validate(group_data_path, catalog_path=None):
    """Step 2: Three-phase quality validation + final green labeling.

    Phase 1 — Orphan Adoption:
      Uses ORB to merge orphans (single photos from Step 1) back into
      adjacent groups when confirmed to be the same scene.

    Phase 2 — Duplicate Shutter Resolution:
      For groups that received adopted orphans, removes duplicate-shutter
      photos keeping only the sharpest (highest Laplacian).

    Phase 3 — Quality Validation:
      ORB homography max-clique → remove different-framing photos FIRST.
      Laplacian monotonicity → flag blurry with 1-star (no removal).

    Final — Green Labeling:
      Stack + mark green only surviving groups (≥2 photos).
      Dissolve and clean all labels on singleton leftovers.
    """
    if not os.path.exists(group_data_path):
        print(f"ERROR: Group data not found: {group_data_path}")
        print("Run step 1 first to generate group data.")
        sys.exit(1)

    with open(group_data_path) as f:
        data = json.load(f)

    orphans = data.get("orphans", [])
    groups = data["groups"]

    print(f"\n{'=' * 60}")
    print(f"Step 2: Quality Validation")
    print(f"{'=' * 60}")
    print(f"Groups: {len(groups)}, Orphans: {len(orphans)}")
    print()

    preview_cache = {}
    raw_lap_cache = {}
    all_issues = []
    all_blur_pids = []
    all_removed_pids = set()
    all_dup_removed_pids = set()

    # =====================================================================
    # Phase 1: Orphan Adoption
    # =====================================================================
    print(f"{'─' * 40}")
    print(f"Phase 1: Orphan Adoption")
    print(f"{'─' * 40}")
    if orphans:
        adoption_log = adopt_orphans(orphans, groups, preview_cache)
        for entry in adoption_log:
            print(f"  ✓ {entry['file_name']} → Group {entry['adopted_into_group'] + 1}")
        n_adopted = len(adoption_log)
        n_remaining = len(orphans) - n_adopted
        print(f"  Adopted: {n_adopted}, Not adopted: {n_remaining}")
    else:
        adoption_log = []
        print("  No orphans to process")
    print()

    # =====================================================================
    # Phase 2: Duplicate Shutter Resolution
    # =====================================================================
    print(f"{'─' * 40}")
    print(f"Phase 2: Duplicate Shutter Resolution")
    print(f"{'─' * 40}")
    dup_groups = 0
    total_dup_removed = 0
    for gi, gdata in enumerate(groups):
        if gdata.get("adopted_orphans"):
            name_map = {p["id_local"]: p["file_name"] for p in gdata["photos"]}
            removed = resolve_duplicate_shutters(gdata, raw_lap_cache)
            if removed:
                dup_groups += 1
                total_dup_removed += len(removed)
                all_dup_removed_pids.update(removed)
                names = [name_map.get(pid, str(pid)) for pid in removed]
                print(f"  Group {gi + 1}: removed duplicate(s) — {', '.join(names)}")
                if catalog_path:
                    unstack_ungreen(catalog_path, removed)

                # If group dropped below 2, unstack remaining singleton too
                if len(gdata["photos"]) < 2:
                    remaining_ids = [p["id_local"] for p in gdata["photos"]]
                    if remaining_ids and catalog_path:
                        unstack_ungreen(catalog_path, remaining_ids)
                        print(f"    Group dissolved — unstacked remaining photo(s)")
    if dup_groups == 0:
        print("  No groups with adopted orphans")
    else:
        print(f"  {dup_groups} group(s) cleaned, {total_dup_removed} duplicate(s) removed")
    print()

    # =====================================================================
    # EV Range Check: dissolve groups without at least 1 stop exposure spread
    # =====================================================================
    print(f"{'─' * 40}")
    print(f"EV Range Check (≥ {MIN_EV_RANGE} stop spread required)")
    print(f"{'─' * 40}")
    ev_dissolved_groups = set()
    ev_dissolved_count = 0
    for gi, gdata in enumerate(groups):
        shutters = [p["exif"].get("shutter", 0) or 0 for p in gdata["photos"]]
        valid = [s for s in shutters if s > 0]
        if len(valid) >= 2:
            ev_range = math.log2(max(valid) / min(valid))
            if ev_range < MIN_EV_RANGE:
                names = ", ".join(p["file_name"] for p in gdata["photos"])
                print(f"  Group {gi + 1}: EV range={ev_range:.1f} < {MIN_EV_RANGE} stop "
                      f"— not a bracket → dissolving [{names}]")
                dissolved_pids = [p["id_local"] for p in gdata["photos"]]
                all_removed_pids.update(dissolved_pids)
                all_dup_removed_pids.update(dissolved_pids)
                if catalog_path:
                    unstack_ungreen(catalog_path, dissolved_pids)
                ev_dissolved_groups.add(gi)
                ev_dissolved_count += 1
    if ev_dissolved_count:
        print(f"  {ev_dissolved_count} group(s) dissolved by EV range check")
    else:
        print("  All groups pass EV range check")
    print()

    # =====================================================================
    # Phase 3: Quality Validation (blur + scene mismatch)
    # =====================================================================
    print(f"{'─' * 40}")
    print(f"Phase 3: Quality Validation")
    print(f"{'─' * 40}")
    print(f"Blur:      JPEG preview → monotonicity check → 1-star flag")
    print(f"Scene:     ORB homography → "
          f"displacement < {MAX_DISPLACEMENT_RATIO:.1%} ")
    print(f"           (scale ∈ [{SCALE_RATIO_MIN},{SCALE_RATIO_MAX}] "
          f"only when inliers < {INLIERS_DISP_ONLY})")
    print(f"Blind spot: darkest photo(s) in each group cannot be blur-checked")
    print()

    for gi, gdata in enumerate(groups):
        if gi in ev_dissolved_groups:
            # Group was dissolved by EV range check — skip expensive ORB/Laplacian
            all_issues.append({
                "group_index": gi,
                "blur_flags": [],
                "scene_mismatch_flags": [],
                "removed_pids": [p["id_local"] for p in gdata["photos"]],
                "remaining_pids": [],
                "raw_laplacian_scores": {},
            })
            print(f"── Group {gi + 1} ({len(gdata['photos'])} photos) ── [EV dissolved]")
            print()
            continue

        group = gdata["photos"]
        n_orig = len(group)
        adopted_info = ""
        if gdata.get("adopted_orphans"):
            adopted_info = f" (+{len(gdata['adopted_orphans'])} adopted)"
        print(f"── Group {gi + 1} ({n_orig} photos{adopted_info}) ──")
        for p in group:
            print(f"  {p['file_name']}")

        result = validate_group(group, preview_cache, raw_lap_cache)

        # Print Laplacian scores sorted by brightness
        raw_scores = result.get("raw_laplacian_scores", {})
        if raw_scores:
            sorted_items = sorted(raw_scores.items(),
                                  key=lambda kv: kv[1]["shutter"], reverse=True)
            for pid, info in sorted_items:
                fname = next(
                    (p["file_name"] for p in group if str(p["id_local"]) == pid), pid
                )
                shutter_str = f'1/{int(1/info["shutter"])}' if info["shutter"] > 0 else '?'
                print(f"    {fname}  shutter={shutter_str}  Laplacian={info['laplacian']:.1f}")

        # --- Blur flags (1-star marking, no removal) ---
        if result["blur_flags"]:
            print(f"  ⚠ POTENTIAL BLUR:")
            for flag in result["blur_flags"]:
                if flag["reason"] == "brighter_lower":
                    print(f"    {flag['file_name']}: Laplacian={flag['laplacian']:.1f} "
                          f"< darker {flag['darker_photo']}={flag['darker_laplacian']:.1f} "
                          f"(ratio={flag['ratio']:.3f})")
            for flag in result["blur_flags"]:
                all_blur_pids.append(flag["photo_id"])

        # --- Scene mismatch (remove from group, unstack, ungreen) ---
        if result["scene_mismatch_flags"]:
            print(f"  ⚠ SCENE MISMATCH (different framing):")
            for flag in result["scene_mismatch_flags"]:
                print(f"    {flag['file_name']}: {flag.get('reason_detail', '')}")
                if flag.get("pairwise"):
                    for other, info in flag["pairwise"].items():
                        dr = info.get("displacement_ratio")
                        sr = info.get("scale_ratio")
                        dr_str = f"{dr:.1%}" if dr is not None else "?"
                        sr_str = f"{sr:.3f}" if sr is not None else "?"
                        compat = "✓" if info.get("compatible") else "✗"
                        print(f"      ↔ {other}: inliers={info['inliers']} "
                              f"位移={dr_str} 缩放={sr_str} {compat}")

            removed = result.get("removed_pids", [])
            remaining = result.get("remaining_pids", [])

            if removed and catalog_path:
                removed_photos = [p for p in group if p["id_local"] in removed]
                print(f"  Removing {len(removed)} photo(s) from group: "
                      f"{', '.join(p['file_name'] for p in removed_photos)}")
                unstack_ungreen(catalog_path, removed)
                all_removed_pids.update(removed)

                if len(remaining) >= 2:
                    remaining_photos = [p for p in group if p["id_local"] in remaining]
                    print(f"  Keeping {len(remaining)} remaining photos "
                          f"({', '.join(p['file_name'] for p in remaining_photos)})")
                else:
                    if remaining:
                        remaining_photos = [p for p in group if p["id_local"] in remaining]
                        unstack_ungreen(catalog_path, [p["id_local"] for p in remaining_photos])
                        print(f"  Group dissolved — unstacked remaining photo too")
            elif removed:
                print(f"  Would remove {len(removed)} photo(s) (dry-run, not applied)")
            else:
                print(f"  Scene mismatch detected but no photos removed")

        if not result["blur_flags"] and not result["scene_mismatch_flags"]:
            print(f"  ✓ Clean")

        print()
        all_issues.append({
            "group_index": gi,
            "blur_flags": result["blur_flags"],
            "scene_mismatch_flags": result["scene_mismatch_flags"],
            "removed_pids": result.get("removed_pids", []),
            "remaining_pids": result.get("remaining_pids", []),
            "raw_laplacian_scores": result["raw_laplacian_scores"],
        })

    # Mark potentially blurry photos with 1-star (only photos still in groups;
    # photos already removed by scene-mismatch have had all labels cleared).
    blur_pids_in_group = set(all_blur_pids) - all_removed_pids
    if blur_pids_in_group and catalog_path:
        print(f"Marking {len(blur_pids_in_group)} potentially blurry photo(s) with 1-star...")
        skipped = set(all_blur_pids) - blur_pids_in_group
        if skipped:
            print(f"  ({len(skipped)} blur photo(s) already removed "
                  f"from groups — skipping)")
        mark_rating(catalog_path, list(blur_pids_in_group), 1.0)
        print(f"  Done. Review in Lightroom (filter: rating = 1 star).")
    elif all_blur_pids:
        print(f"  {len(all_blur_pids)} potentially blurry photos detected (dry-run, not marked).")

    # =====================================================================
    # Final: Green Labeling + Singleton Cleanup
    # =====================================================================
    # Stack and mark green only surviving groups (≥2 photos).
    # Dissolve singletons — no photo should be green/red as a singleton.
    if catalog_path:
        print(f"\n{'─' * 40}")
        print(f"Final: Green Labeling")
        print(f"{'─' * 40}")

        all_surviving_pids = set()
        total_green = 0

        for gi, gdata in enumerate(groups):
            issue = all_issues[gi]
            removed = set(issue.get("removed_pids", []))
            surviving = [p for p in gdata["photos"] if p["id_local"] not in removed]

            if len(surviving) >= 2:
                if stack_and_label(catalog_path, surviving, gi):
                    all_surviving_pids.update(p["id_local"] for p in surviving)
                    total_green += 1
                    names = ", ".join(p["file_name"] for p in surviving)
                    print(f"  Group {gi + 1}: {len(surviving)} photos → green [{names}]")
            elif len(surviving) == 1:
                unstack_ungreen(catalog_path, [surviving[0]["id_local"]])
                print(f"  Group {gi + 1}: dissolved singleton → {surviving[0]['file_name']}")

        if total_green:
            print(f"  Total: {total_green} group(s) stacked + green, "
                  f"{len(all_surviving_pids)} photos")
        else:
            print("  No surviving groups (all dissolved or invalid)")

    # Summary
    total_blur = sum(1 for g in all_issues if g["blur_flags"])
    total_mismatch = sum(1 for g in all_issues if g["scene_mismatch_flags"])
    total_scene_removed = len(all_removed_pids)
    total_clean = (len(all_issues) - total_blur - total_mismatch)

    print(f"\n{'=' * 60}")
    print("STEP 2 SUMMARY")
    print(f"{'=' * 60}")
    if adoption_log:
        print(f"  Phase 1 — Orphans adopted:   {len(adoption_log)}")
    print(f"  Phase 2 — Duplicates removed: {total_dup_removed} photos in {dup_groups} group(s)")
    print(f"  Phase 3 — Groups validated:   {len(all_issues)}")
    print(f"            Clean:              {total_clean}")
    print(f"            Blur flagged (1★): {total_blur} ({len(all_blur_pids)} photos)")
    print(f"            Scene mismatch:     {total_mismatch} groups, {total_scene_removed} removed")
    print(f"  Final    — Groups green:      {total_green}")
    print()
    if all_blur_pids:
        print("  → Blurry photos marked with 1-star. Review in LR manually.")
    if total_scene_removed:
        print("  → Scene-mismatched photos removed + all labels cleared.")
    if total_dup_removed:
        print("  → Duplicate-shutter photos (from orphan adoption) removed.")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Detect exposure bracketing groups in Lightroom catalog.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Step 1: detect brackets in a folder
  python detect_HDR.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1"

  # Step 2: validate detected groups
  python detect_HDR.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1" \\
    --validate

  # Dry-run: detect without modifying catalog
  python detect_HDR.py \\
    --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \\
    --folder "1222/CARD1" \\
    --dry-run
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
        help="Folder name filter (e.g. '1222/CARD1'). "
             "Only photos whose path contains this string will be processed.",
    )
    parser.add_argument(
        "--validate", "-v",
        action="store_true",
        help="Run Step 2: quality validation on previously detected groups",
    )
    parser.add_argument(
        "--dry-run", "-n",
        action="store_true",
        help="Detect groups but do NOT modify the Lightroom catalog",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Path to save group data JSON (default: <catalog_dir>/bracket_groups.json)",
    )

    args = parser.parse_args()

    # Resolve catalog path
    catalog_path = os.path.expanduser(args.catalog)
    if not os.path.exists(catalog_path):
        print(f"ERROR: Catalog not found: {catalog_path}")
        sys.exit(1)

    # Determine output path
    if args.output:
        output_path = os.path.expanduser(args.output)
    else:
        output_dir = os.path.dirname(catalog_path)
        output_path = os.path.join(output_dir, "bracket_groups.json")

    if args.validate:
        step2_validate(output_path, catalog_path=None if args.dry_run else catalog_path)
    elif args.dry_run:
        # Run detection without modifying catalog
        print(f"DRY RUN MODE — catalog will NOT be modified\n")
        print(f"Catalog: {catalog_path}")
        if args.folder:
            print(f"Folder filter: {args.folder}")

        photos = get_photos_from_catalog(catalog_path, args.folder)
        print(f"Found {len(photos)} non-JPG photos")

        if len(photos) >= 2:
            for i, photo in enumerate(photos):
                if (i + 1) % 50 == 0:
                    print(f"  Extracting EXIF: {i + 1}/{len(photos)}")
                photo["exif"] = extract_exif(photo["file_path"])
                if photo["exif"] is None:
                    photo["exif"] = _try_rawpy_exif(photo["file_path"])

            valid = [p for p in photos if p["exif"] is not None]
            print(f"  EXIF extracted: {len(valid)} valid / {len(photos)} total")

            groups, raw_orphans = detect_groups(valid)
            print(f"\nDetected {len(groups)} bracket group(s), {len(raw_orphans)} single(s)")

            orphans = refine_orphans(groups, raw_orphans)
            filtered = len(raw_orphans) - len(orphans)
            if filtered > 0:
                print(f"  Time filter (±{ORPHAN_TIME_WINDOW}s): {filtered} out of range, {len(orphans)} eligible orphans")
            else:
                print(f"  Time filter (±{ORPHAN_TIME_WINDOW}s): all {len(orphans)} eligible")

            print_group_summary(groups)
            if orphans:
                print(f"\nOrphans (within ±{ORPHAN_TIME_WINDOW}s of group, eligible for adoption):")
                for oi, o in enumerate(orphans):
                    p = o["photo"]
                    print(f"  {oi + 1}. {p['file_name']} → group {o['adjacent_group_idx'] + 1}")
            save_group_data(groups, orphans, output_path)
        else:
            print("Not enough photos")
    else:
        step1_detect(catalog_path, args.folder, output_path)


