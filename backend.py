"""Flask backend: wraps HDR + panorama detection with SSE progress streaming."""

import json
import os
import queue
import sys
import threading
import time
import traceback
from datetime import datetime

from flask import Flask, Response, jsonify, request

# Add app dir to path so detect_hdr / detect_panorama can be imported
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import detect_hdr
import detect_panorama

app = Flask(__name__, static_folder="ui", static_url_path="/ui")

# SSE message queue shared across threads
_sse_queues: list[queue.Queue] = []
_sse_lock = threading.Lock()

# Buffered messages for late-connecting SSE clients
_msg_buffer: list[str] = []
_msg_buffer_lock = threading.Lock()


def _emit(msg: str):
    """Push a message to all connected SSE clients + buffer for late joiners."""
    payload = f"data: {json.dumps({'msg': msg})}\n\n"
    with _msg_buffer_lock:
        _msg_buffer.append(payload)
    with _sse_lock:
        for q in _sse_queues:
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass


def _print_redirect(*args, **kwargs):
    """Redirect stdout to SSE emitter during detection runs."""
    msg = " ".join(str(a) for a in args)
    _emit(msg)
    # Also print to server console
    print(msg, **kwargs)


# ---------------------------------------------------------------------------
# Config → module constants
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    # HDR
    "max_bracket_gap": 15.0,
    "min_ev_range": 1.0,
    "max_displacement_ratio": 1.5,  # UI % → backend divides by 100
    "scale_tolerance": 15,          # UI % → backend computes [1-tol, 1+tol]
    "inliers_disp_only": 30,
    "blur_ratio_threshold_hdr": 0.3,
    "orphan_time_window": 30,
    "hdr_color": "绿色",
    "hdr_blur_rating": 1,
    # Panorama
    "cluster_gap_max": 9.0,
    "panorama_disp_min": 5.0,       # UI % → backend divides by 100
    "panorama_disp_max": 31.0,      # UI % → backend divides by 100
    "panorama_disp_max_aerial": 52.5,  # UI % → backend divides by 100
    "pano_scale_tolerance": 15,     # UI % → backend computes [1-tol, 1+tol]
    "center_disp_min": 1.5,         # UI % → backend divides by 100
    "duplicate_disp_max": 1.5,      # UI % → backend divides by 100
    "blur_ratio_threshold_pano": 0.4,
    "pano_color": "红色",
    "hdr_pano_color": "紫色",
    "inliers_disp_only_pano": 30,
    # Common
    "orb_nfeatures": 500,
}


def apply_config(config: dict):
    """Apply UI config values to module-level constants."""
    c = {**DEFAULT_CONFIG, **config}

    # HDR module
    hdr_tol = c.get("scale_tolerance", 15) / 100.0  # UI sends %, backend uses decimal
    detect_hdr.MAX_BRACKET_GAP = c["max_bracket_gap"]
    detect_hdr.MAX_DISPLACEMENT_RATIO = c["max_displacement_ratio"] / 100.0  # UI % → decimal
    detect_hdr.SCALE_RATIO_MIN = 1.0 - hdr_tol
    detect_hdr.SCALE_RATIO_MAX = 1.0 + hdr_tol
    detect_hdr.INLIERS_DISP_ONLY = c["inliers_disp_only"]
    detect_hdr.MIN_EV_RANGE = c["min_ev_range"]
    detect_hdr.BLUR_RATIO_THRESHOLD = c["blur_ratio_threshold_hdr"]
    detect_hdr.ORPHAN_TIME_WINDOW = c["orphan_time_window"]

    # Panorama module
    pano_tol = c.get("pano_scale_tolerance", 15) / 100.0  # UI sends %, backend uses decimal
    detect_panorama.CLUSTER_GAP_MAX = c["cluster_gap_max"]
    detect_panorama.PANORAMA_DISPLACEMENT_MIN = c["panorama_disp_min"] / 100.0  # UI % → decimal
    detect_panorama.PANORAMA_DISPLACEMENT_MAX = c["panorama_disp_max"] / 100.0  # UI % → decimal
    detect_panorama.PANORAMA_DISPLACEMENT_MAX_AERIAL = c["panorama_disp_max_aerial"] / 100.0  # UI % → decimal
    detect_panorama.SCALE_MIN = 1.0 - pano_tol
    detect_panorama.SCALE_MAX = 1.0 + pano_tol
    detect_panorama.CENTER_DISPLACEMENT_MIN = c["center_disp_min"] / 100.0  # UI % → decimal
    detect_panorama.DUPLICATE_DISPLACEMENT_MAX = c["duplicate_disp_max"] / 100.0  # UI % → decimal
    detect_panorama.BLUR_RATIO_THRESHOLD = c["blur_ratio_threshold_pano"]
    detect_panorama.INLIERS_DISP_ONLY = c["inliers_disp_only_pano"]
    detect_panorama.ORB_NFEATURES = c["orb_nfeatures"]

    # Colors
    detect_hdr.HDR_COLOR = c.get("hdr_color", "绿色")
    detect_panorama.PANO_COLOR = c.get("pano_color", "红色")
    print(f"[apply_config] HDR_COLOR={detect_hdr.HDR_COLOR}, PANO_COLOR={detect_panorama.PANO_COLOR}")


# ---------------------------------------------------------------------------
# HDR-Pano Step 3 helper
# ---------------------------------------------------------------------------


def _build_folder_clause(folder_filter):
    """Build SQL WHERE clause fragment + params from folder_filter.

    folder_filter can be:
      - None / '' → match all (no filter)
      - str → LIKE match (backward compat)
      - list of str → prefix match each path (exact path OR path/*)
    """
    if not folder_filter:
        # None or empty string → no filter (match all)
        return "", []

    # Empty list → match nothing (safety: avoid accidentally matching all)
    if isinstance(folder_filter, list) and len(folder_filter) == 0:
        return ("AND 1=0", [])

    if isinstance(folder_filter, str):
        like = f"%{folder_filter}%"
        return (
            "AND (fo.pathFromRoot LIKE ? OR rf.absolutePath LIKE ? OR rf.name LIKE ?)",
            [like, like, like],
        )

    # list of folder paths: match exact path OR path/<anything>
    if isinstance(folder_filter, list):
        clauses = []
        params = []
        for fp in folder_filter:
            fp = fp.strip().rstrip("/")
            if not fp:
                continue
            clauses.append(
                "(fo.pathFromRoot = ? OR fo.pathFromRoot LIKE ?)"
            )
            params.extend([fp, f"{fp}/%"])
        if not clauses:
            return "", []
        return ("AND (" + " OR ".join(clauses) + ")", params)

    return "", []


def _get_non_green_photos(catalog_path, folder_filter=None):
    """Load photos from LR catalog excluding green-labeled ones."""
    import sqlite3

    conn = sqlite3.connect(catalog_path)
    conn.row_factory = sqlite3.Row

    folder_clause, folder_params = _build_folder_clause(folder_filter)

    _emit(f"  [DEBUG] _get_non_green_photos: HDR_COLOR={detect_hdr.HDR_COLOR!r}, PANO_COLOR={detect_panorama.PANO_COLOR!r}")

    query = f"""
        SELECT i.id_local, i.captureTime,
               f.idx_filename, fo.pathFromRoot, rf.absolutePath, rf.name AS volume
        FROM Adobe_images i
        JOIN AgLibraryFile f ON i.rootFile = f.id_local
        JOIN AgLibraryFolder fo ON f.folder = fo.id_local
        JOIN AgLibraryRootFolder rf ON fo.rootFolder = rf.id_local
        WHERE i.fileFormat != 'JPG'
          AND (i.colorLabels IS NULL OR i.colorLabels != ?)
          {folder_clause}
        ORDER BY i.captureTime
    """
    rows = conn.execute(query, [detect_hdr.HDR_COLOR] + folder_params).fetchall()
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
            "file_path": fp,
            "file_name": d.get("idx_filename", ""),
            "capture_time": detect_hdr._parse_time(d["captureTime"]),
            "exif": {},
        })

    # Extract EXIF with progress + error handling
    import sys as _sys
    _old_stderr = _sys.stderr
    _sys.stderr = open(os.devnull, "w")  # suppress "File format not recognized"
    try:
        for i, photo in enumerate(photos):
            if (i + 1) % 20 == 0:
                _emit(f"  Pano EXIF: {i + 1}/{len(photos)}")
            try:
                exif = detect_panorama.extract_exif(photo["file_path"])
            except Exception:
                exif = None
            if exif is None:
                exif = {}
            photo["exif"] = exif
            photo["exif"]["make"] = photo["exif"].get("make", "")
    finally:
        _sys.stderr = _old_stderr

    return photos


def _run_hdr_pano_step(catalog_path: str, bracket_json: str):
    """Detect panoramas across HDR bracket groups (step3 / HDR全景).

    For each green bracket group, picks the middle-exposure photo as
    representative. Runs pairwise ORB matching between reps. If reps
    from different groups form panorama connections, the entire bracket
    groups are merged into an HDR-Pano super-group, marked purple.
    """
    import sqlite3
    from collections import defaultdict

    if not os.path.exists(bracket_json):
        _emit("ERROR: bracket_groups.json not found. Run HDR Step 1 first.")
        return

    with open(bracket_json) as f:
        data = json.load(f)

    groups = data.get("groups", [])
    if len(groups) < 2:
        _emit(f"  Need ≥ 2 bracket groups, found {len(groups)}")
        return

    _emit(f"  Bracket groups loaded: {len(groups)}")

    # Get green-labeled photo IDs from catalog
    conn = sqlite3.connect(catalog_path)
    green_rows = conn.execute(
        "SELECT id_local FROM Adobe_images WHERE colorLabels = ?",
        (detect_hdr.HDR_COLOR,),
    ).fetchall()
    green_pids = {row[0] for row in green_rows}
    conn.close()

    # Filter groups: only keep photos still green
    valid_groups = []
    for gi, gdata in enumerate(groups):
        valid_photos = [
            p for p in gdata.get("photos", [])
            if p.get("id_local") in green_pids
        ]
        if len(valid_photos) >= 2:
            valid_groups.append({
                "group_index": gi,
                "photos": valid_photos,
            })

    if len(valid_groups) < 2:
        _emit(f"  Need ≥ 2 valid bracket groups, found {len(valid_groups)}")
        return

    _emit(f"  Valid groups (≥2 green photos): {len(valid_groups)}")

    # Pick middle-exposure rep for each group
    representatives = []
    for vg in valid_groups:
        sorted_photos = sorted(
            vg["photos"],
            key=lambda p: p.get("exif", {}).get("shutter", 0) or 0,
        )
        mid = sorted_photos[len(sorted_photos) // 2]
        representatives.append({
            "group_index": vg["group_index"],
            "rep_photo": mid,
            "all_photos": vg["photos"],
        })

    # Pairwise ORB matching
    _emit("  Running pairwise ORB matching...")
    preview_cache = {}
    graph = defaultdict(set)

    for i in range(len(representatives)):
        for j in range(i + 1, len(representatives)):
            rep_a = representatives[i]
            rep_b = representatives[j]

            fp_a = rep_a["rep_photo"].get("file_path", "")
            fp_b = rep_b["rep_photo"].get("file_path", "")

            if fp_a not in preview_cache:
                preview_cache[fp_a] = detect_panorama.prepare_preview(fp_a)
            if fp_b not in preview_cache:
                preview_cache[fp_b] = detect_panorama.prepare_preview(fp_b)

            img_a = preview_cache[fp_a]
            img_b = preview_cache[fp_b]

            if img_a is None or img_b is None:
                continue

            matches, inliers, disp, scale = detect_panorama.orb_overlap(img_a, img_b)

            is_pano = (
                disp >= 0
                and detect_panorama.PANORAMA_DISPLACEMENT_MIN <= disp <= detect_panorama.PANORAMA_DISPLACEMENT_MAX
            )

            if is_pano:
                graph[i].add(j)
                graph[j].add(i)
                fn_a = rep_a["rep_photo"]["file_name"]
                fn_b = rep_b["rep_photo"]["file_name"]
                _emit(f"    Group {rep_a['group_index']+1} ↔ Group {rep_b['group_index']+1}: "
                      f"inliers={inliers} disp={disp:.1%} ✓ PANO")

    # Find connected components
    visited = set()
    hdr_pano_groups = []
    for i in range(len(representatives)):
        if i not in visited and graph[i]:
            comp = []
            stack = [i]
            while stack:
                node = stack.pop()
                if node not in visited:
                    visited.add(node)
                    comp.append(node)
                    for neighbor in graph[node]:
                        if neighbor not in visited:
                            stack.append(neighbor)
            if len(comp) >= 2:
                hdr_pano_groups.append(comp)

    if not hdr_pano_groups:
        _emit("  No HDR-Pano groups detected")
        return

    # Apply: unstack + super-stack + mark purple
    _emit(f"  Detected {len(hdr_pano_groups)} HDR-Pano group(s)")
    hdr_pano_color = DEFAULT_CONFIG.get("hdr_pano_color", "紫色")

    for hi, comp in enumerate(hdr_pano_groups):
        all_photos = []
        group_labels = []
        for idx in comp:
            all_photos.extend(representatives[idx]["all_photos"])
            group_labels.append(str(representatives[idx]["group_index"] + 1))

        all_pids = [p["id_local"] for p in all_photos]

        # Unstack from bracket stacks
        detect_hdr.unstack_photos(catalog_path, all_pids)

        # Create super-stack
        import uuid
        stack_uuid = str(uuid.uuid4()).upper()
        conn = sqlite3.connect(catalog_path)
        conn.execute(
            "INSERT INTO AgLibraryFolderStack (id_global, collapsed) VALUES (?, 1)",
            (stack_uuid,),
        )
        stack_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        for pos, pid in enumerate(all_pids, 1):
            conn.execute(
                "INSERT INTO AgLibraryFolderStackImage (image, position, stack) "
                "VALUES (?, ?, ?)",
                (pid, pos, stack_id),
            )
        conn.commit()
        conn.close()

        detect_panorama.mark_color(catalog_path, all_pids, hdr_pano_color)
        _emit(f"  HDR-Pano {hi+1}: {len(all_pids)} photos from groups "
              f"[{', '.join(group_labels)}] → {hdr_pano_color} + super-stacked")


def _load_photos_for_folders(catalog_path, folder_filter):
    """Load photos from catalog, handling multi-folder selection.

    folder_filter can be a string, a list of strings, or None.
    """
    import sqlite3

    if isinstance(folder_filter, list) and len(folder_filter) > 0:
        all_photos = []
        seen = set()
        for ff in folder_filter:
            photos = detect_hdr.get_photos_from_catalog(catalog_path, ff)
            for p in photos:
                if p["id_local"] not in seen:
                    seen.add(p["id_local"])
                    all_photos.append(p)
        return all_photos
    else:
        return detect_hdr.get_photos_from_catalog(catalog_path, folder_filter)


def run_detection(config: dict):
    """Run detection pipeline in background thread, streaming progress via SSE.

    Steps (from UI checkboxes):
      - "hdr"      → HDR bracket step1 + validate (green)
      - "pano"     → Panorama step1 + validate (red)
      - "hdr_pano" → HDR-Pano across bracket groups (purple)

    Recommended order: hdr → pano → hdr_pano
    """
    catalog_path = os.path.expanduser(config.get("catalog_path", ""))
    folder_filter = config.get("folder_filter", "")  # str or list
    steps = config.get("steps", [])  # ["hdr", "pano"] etc.

    if not catalog_path or not os.path.exists(catalog_path):
        _emit(f"ERROR: Catalog not found: {catalog_path}")
        return

    apply_config(config)

    try:
        _emit(f"=== 开始检测 ===")
        _emit(f"Catalog: {catalog_path}")
        if isinstance(folder_filter, list):
            _emit(f"Folders: {', '.join(folder_filter) if folder_filter else '全部'}")
        else:
            _emit(f"Folder: {folder_filter or '全部'}")
        _emit(f"Steps: {steps}")
        _emit("")

        output_dir = os.path.dirname(catalog_path)
        bracket_json = os.path.join(output_dir, "bracket_groups.json")
        panorama_json = os.path.join(output_dir, "panorama_clusters.json")

        # --- HDR (Step 1 + Validate) ---
        if "hdr" in steps:
            _emit("--- HDR: 包围曝光检测 ---")
            _emit("[1/4] Loading photos from catalog...")
            photos = _load_photos_for_folders(catalog_path, folder_filter)
            _emit(f"  Found {len(photos)} non-JPG photos")

            _emit("[2/4] Extracting EXIF...")
            for i, photo in enumerate(photos):
                if (i + 1) % 10 == 0:
                    _emit(f"  EXIF: {i + 1}/{len(photos)}")
                photo["exif"] = detect_hdr.extract_exif(photo["file_path"])
                if photo["exif"] is None:
                    photo["exif"] = detect_hdr._try_rawpy_exif(photo["file_path"])

            valid = [p for p in photos if p["exif"] is not None]
            _emit(f"  EXIF extracted: {len(valid)} valid / {len(photos)} total")

            groups, raw_orphans = detect_hdr.detect_groups(valid)
            _emit(f"  Detected {len(groups)} bracket group(s), {len(raw_orphans)} single(s)")

            orphans = detect_hdr.refine_orphans(groups, raw_orphans)
            _emit(f"  Orphans after time filter: {len(orphans)}")

            detect_hdr.save_group_data(groups, orphans, bracket_json)
            _emit(f"  JSON saved to: {bracket_json}")
            _emit("")

            # HDR Validate
            _emit("--- HDR Validate: 质量验证 ---")
            import builtins as _bi
            _orig_print = _bi.print

            def _capture_print(*args, **kwargs):
                msg = " ".join(str(a) for a in args)
                _emit(msg)
                _orig_print(*args, **kwargs)

            _bi.print = _capture_print
            try:
                detect_hdr.step2_validate(bracket_json, catalog_path)
            finally:
                _bi.print = _orig_print
            _emit("")

        # --- Panorama (Step 1 + Validate) ---
        if "pano" in steps:
            _emit("--- Panorama: 全景候选检测 ---")
            _emit("[1/4] Loading non-green photos from catalog...")
            pano_photos = _get_non_green_photos(catalog_path, folder_filter)
            _emit(f"  Found {len(pano_photos)} non-green photos")
            if len(pano_photos) < 2:
                _emit("  Not enough non-green photos for panorama detection")
            else:
                clusters = detect_panorama.cluster_by_exif_time(pano_photos)
                _emit(f"  Detected {len(clusters)} panorama cluster(s)")

                # Save JSON
                data = {
                    "num_clusters": len(clusters),
                    "clusters": [
                        {
                            "cluster_index": i + 1,
                            "num_photos": len(c),
                            "photos": c,
                        }
                        for i, c in enumerate(clusters)
                    ],
                }
                with open(panorama_json, "w") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2,
                              default=lambda o: o.isoformat() if hasattr(o, 'isoformat') else str(o))
                _emit(f"  Cluster data saved to: {panorama_json}")
                _emit("")

                # Panorama Validate
                _emit("--- Panorama Validate: ORB验证 ---")
                import builtins as _bi2
                _orig_print2 = _bi2.print

                def _capture_print2(*args, **kwargs):
                    msg = " ".join(str(a) for a in args)
                    _emit(msg)
                    _orig_print2(*args, **kwargs)

                _bi2.print = _capture_print2
                try:
                    detect_panorama.step2_validate(panorama_json, catalog_path, dry_run=False)
                finally:
                    _bi2.print = _orig_print2
                _emit("")

        # --- HDR-Pano (Step 3) ---
        if "hdr_pano" in steps:
            _emit("--- HDR-Pano: 跨包围组全景检测 ---")
            import builtins as _bi3
            _orig_print3 = _bi3.print

            def _capture_print3(*args, **kwargs):
                msg = " ".join(str(a) for a in args)
                _emit(msg)
                _orig_print3(*args, **kwargs)

            _bi3.print = _capture_print3
            try:
                _run_hdr_pano_step(catalog_path, bracket_json)
            finally:
                _bi3.print = _orig_print3
            _emit("")

        _emit("=== 检测完成 ===")

    except Exception as e:
        _emit(f"ERROR: 检测异常中断 — {e}")
        _emit(traceback.format_exc())


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/config/defaults")
def api_defaults():
    return jsonify(DEFAULT_CONFIG)


@app.route("/api/pick-lrcat", methods=["POST"])
def api_pick_lrcat():
    """Open native macOS file picker filtered to .lrcat files."""
    import subprocess

    script = '''
    set theFile to choose file of type {"lrcat"} with prompt "选择 Lightroom Catalog 文件 (.lrcat)"
    return POSIX path of (theFile as alias)
    '''
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            err = result.stderr.strip()
            # User cancelled
            if "User canceled" in err or err == "":
                return jsonify({"path": None, "cancelled": True})
            return jsonify({"error": err}), 400
        path = result.stdout.strip()
        if path and os.path.exists(path):
            return jsonify({"path": path, "cancelled": False})
        return jsonify({"error": "File not found: " + path}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/catalog/folders", methods=["POST"])
def api_catalog_folders():
    """Return folder tree from a Lightroom catalog."""
    import sqlite3

    data = request.get_json()
    catalog_path = os.path.expanduser(data.get("catalog_path", ""))

    if not catalog_path or not os.path.exists(catalog_path):
        return jsonify({"error": "Catalog not found"}), 400

    try:
        conn = sqlite3.connect(catalog_path)
        conn.row_factory = sqlite3.Row

        # Get all folders with root info
        rows = conn.execute("""
            SELECT fo.pathFromRoot, rf.name AS rootName, rf.absolutePath
            FROM AgLibraryFolder fo
            JOIN AgLibraryRootFolder rf ON fo.rootFolder = rf.id_local
            WHERE fo.pathFromRoot IS NOT NULL AND fo.pathFromRoot != ''
            ORDER BY rf.name, fo.pathFromRoot
        """).fetchall()
        conn.close()

        # Build nested tree grouped by root
        roots = {}
        for row in rows:
            path = row["pathFromRoot"].rstrip("/")
            root_name = row["rootName"] or "Unknown"
            root_path = row["absolutePath"] or ""

            if root_name not in roots:
                roots[root_name] = {
                    "name": root_name,
                    "absolutePath": root_path,
                    "children": {},
                }

            # Split path into segments: "1225/AERIAL/CARD1" → ["1225", "AERIAL", "CARD1"]
            parts = [p for p in path.split("/") if p]
            if not parts:
                continue

            # Insert into tree
            node = roots[root_name]["children"]
            for i, part in enumerate(parts):
                if part not in node:
                    node[part] = {"_children": {}}
                if i == len(parts) - 1:
                    node[part]["_path"] = path
                node = node[part]["_children"]

        # Convert nested dict to list for JSON
        def tree_to_list(children_dict):
            result = []
            for name, info in sorted(children_dict.items()):
                item = {
                    "name": name,
                    "path": info.get("_path", ""),
                    "children": tree_to_list(info.get("_children", {})),
                }
                result.append(item)
            return result

        root_list = []
        for root_name, root_info in sorted(roots.items()):
            root_list.append({
                "name": root_name,
                "absolutePath": root_info["absolutePath"],
                "children": tree_to_list(root_info["children"]),
            })

        return jsonify({"roots": root_list})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/clear-labels", methods=["POST"])
def api_clear_labels():
    """Clear all labels (color, rating, pick) AND unstack photos in selected folders."""
    import sqlite3

    data = request.get_json()
    catalog_path = os.path.expanduser(data.get("catalog_path", ""))
    folder_filter = data.get("folder_filter", "")

    if not catalog_path or not os.path.exists(catalog_path):
        return jsonify({"error": "Catalog not found"}), 400

    if not folder_filter:
        return jsonify({"error": "请先选择至少一个目标文件夹"}), 400

    try:
        conn = sqlite3.connect(catalog_path)
        conn.row_factory = sqlite3.Row

        folder_clause, folder_params = _build_folder_clause(folder_filter)

        # Count photos first
        count_query = f"""
            SELECT COUNT(*) as cnt
            FROM Adobe_images i
            JOIN AgLibraryFile f ON i.rootFile = f.id_local
            JOIN AgLibraryFolder fo ON f.folder = fo.id_local
            JOIN AgLibraryRootFolder rf ON fo.rootFolder = rf.id_local
            WHERE 1=1 {folder_clause}
        """
        row = conn.execute(count_query, folder_params).fetchone()
        photo_count = row["cnt"] if row else 0

        if photo_count == 0:
            conn.close()
            return jsonify({"message": "所选文件夹中没有照片", "count": 0})

        # Get IDs
        id_query = f"""
            SELECT i.id_local
            FROM Adobe_images i
            JOIN AgLibraryFile f ON i.rootFile = f.id_local
            JOIN AgLibraryFolder fo ON f.folder = fo.id_local
            JOIN AgLibraryRootFolder rf ON fo.rootFolder = rf.id_local
            WHERE 1=1 {folder_clause}
        """
        rows = conn.execute(id_query, folder_params).fetchall()
        photo_ids = [r["id_local"] for r in rows]

        placeholders = ",".join("?" * len(photo_ids))

        # Find stack IDs before removing
        stack_ids = conn.execute(
            f"SELECT DISTINCT stack FROM AgLibraryFolderStackImage "
            f"WHERE image IN ({placeholders})",
            photo_ids,
        ).fetchall()

        # Remove from stacks
        conn.execute(
            f"DELETE FROM AgLibraryFolderStackImage "
            f"WHERE image IN ({placeholders})",
            photo_ids,
        )

        # Clear: colorLabels, rating, pick
        conn.execute(
            f"UPDATE Adobe_images SET colorLabels = '', rating = 0, pick = 0 "
            f"WHERE id_local IN ({placeholders})",
            photo_ids,
        )

        # Clean up empty stacks
        empty_deleted = 0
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
                empty_deleted += 1

        conn.commit()
        conn.close()

        folders_str = (
            ", ".join(folder_filter)
            if isinstance(folder_filter, list)
            else folder_filter
        )
        _emit(f"已清除 {photo_count} 张照片的标签 + 堆叠 → {folders_str}")

        return jsonify({
            "message": f"已清除 {photo_count} 张照片的颜色标签、星级、旗标和堆叠",
            "count": photo_count,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/restart-lightroom", methods=["POST"])
def api_restart_lightroom():
    """Quit Lightroom Classic, wait for it to close, then relaunch.

    Returns progress updates via SSE-compatible messages.
    """
    import subprocess

    # Clear detection message buffer so restart SSE doesn't replay detection output
    with _msg_buffer_lock:
        _msg_buffer.clear()

    def _do_restart():
        try:
            _emit("正在关闭 Lightroom Classic...")
            result = subprocess.run(
                ["osascript", "-e",
                 'tell application "Adobe Lightroom Classic" to quit'],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode != 0 and result.stderr.strip():
                _emit(f"  关闭 LR 时出现问题: {result.stderr.strip()}")

            # Wait for LR to fully quit
            import time
            for i in range(15):
                check = subprocess.run(
                    ["osascript", "-e",
                     'application "Adobe Lightroom Classic" is running'],
                    capture_output=True, text=True,
                )
                if check.stdout.strip() == "false":
                    _emit("  Lightroom Classic 已关闭")
                    break
                time.sleep(1)
            else:
                _emit("  等待超时，尝试强制启动...")

            _emit("正在启动 Lightroom Classic...")
            subprocess.run(
                ["open", "-a", "Adobe Lightroom Classic"],
                capture_output=True, text=True, timeout=10,
            )
            _emit("  Lightroom Classic 已重新启动")
            _emit("  （标记颜色需重新进入目录后可见）")
            _emit("LR_RESTART_DONE")
        except Exception as e:
            _emit(f"  重启失败: {e}")

    thread = threading.Thread(target=_do_restart, daemon=True)
    thread.start()
    return jsonify({"status": "restarting"})


@app.route("/api/detect", methods=["POST"])
def api_detect():
    """Start detection in background thread."""
    data = request.get_json()
    config = data.get("config", {})
    steps = data.get("steps", [])

    if not steps:
        return jsonify({"error": "No steps selected"}), 400

    config["steps"] = steps  # inject so run_detection can read them

    thread = threading.Thread(target=run_detection, args=(config,), daemon=True)
    thread.start()
    return jsonify({"status": "started"})


@app.route("/api/stream")
def api_stream():
    """SSE endpoint for progress updates. Replays buffered messages first."""
    q: queue.Queue = queue.Queue(maxsize=100)

    # Replay buffered messages so late-connecting clients see earlier output
    with _msg_buffer_lock:
        buffered = list(_msg_buffer)

    with _sse_lock:
        _sse_queues.append(q)

    def generate():
        try:
            # Send buffered messages first
            for msg in buffered:
                yield msg
            # Then live messages
            while True:
                try:
                    msg = q.get(timeout=30)
                    yield msg
                except queue.Empty:
                    yield f"data: {json.dumps({'msg': ''})}\n\n"
        except GeneratorExit:
            pass
        finally:
            with _sse_lock:
                if q in _sse_queues:
                    _sse_queues.remove(q)

    return Response(generate(), mimetype="text/event-stream")
