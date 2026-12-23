"""Recover pixel geometry for a frozen MapAnything run without using legacy masks."""
import argparse
import base64
import hashlib
import html
import json
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps({"schema_version": "try4.1", **obj}, indent=2, allow_nan=False) + "\n")


def preview(image):
    ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return '<img style="max-width:100%" src="data:image/jpeg;base64,' + base64.b64encode(data).decode() + '">'


def report(out, name, title, content):
    (out / name).write_text(f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px/1.5 system-ui;background:#111820;color:#eaf0f6;margin:auto;max-width:1150px;padding:20px}}
section{{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}}article{{max-width:100%}}
h2{{margin:12px 0 4px}}a{{color:#97dfef}}td,th{{text-align:left;padding:6px 14px;border-bottom:1px solid #425260}}</style>
<h1>{title}</h1>{content}""")


def crop_transform(source, transport, target):
    # WxH throughout. Map pixel centers, including OpenCV's half-pixel shift.
    size = np.array(transport)
    ratio = max(np.array(target) / size) + 1e-8
    resized = np.floor(size * min(1, ratio)).astype(int)
    offset = (resized - target) // 2
    if (offset < 0).any():
        raise ValueError("Unsupported upsampling in historical input")
    scale = resized / source
    m = np.diag([*scale, 1.0])
    m[:2, 2] = (scale - 1) / 2 - offset
    return m, resized, offset


def validity(points, confidence):
    if points.shape != (*confidence.shape, 3):
        raise ValueError("Point/confidence dimensions disagree")
    return np.isfinite(points).all(2) & np.any(points != 0, axis=2) & np.isfinite(confidence)


def edge_support(gray, boundary):
    edges = cv.Canny(gray, 50, 120)
    distance = cv.distanceTransform(255 - edges, cv.DIST_L2, 5)
    return float(np.mean(distance[boundary] <= 2)) if boundary.any() else None


def run(room):
    old, out = room / "output_try3", room / "output_try4"
    manifest = read(old / "frozen_manifest.json")
    align = old / "alignment"
    meta = read(align / "alignment_metadata.json")
    names = [v["filename"] for v in manifest["images"]]
    if not names or names != meta["input_images"] or len(set(names)) != len(names):
        raise ValueError("Input/pose order mismatch")
    for folder in ["valid_depth_masks", "processed"]:
        (out / folder).mkdir(exist_ok=True, parents=True)
    rows, cards = [], []
    archive = old / "try3_alignment_input_compact.zip"
    with zipfile.ZipFile(archive) as bundle:
        for entry in manifest["images"]:
            name = entry["filename"]
            stem = Path(name).stem
            src = room / "input/images" / name
            if sha(src) != entry["working_sha256"]:
                raise ValueError(f"Frozen hash mismatch {name}")
            im = cv.imread(str(src), cv.IMREAD_GRAYSCALE)
            raw = bundle.read("images/" + name)
            small = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_GRAYSCALE)
            similarity = float(np.corrcoef(cv.resize(im, (96,96), interpolation=cv.INTER_AREA).ravel(),
                                           cv.resize(small, (96,96), interpolation=cv.INTER_AREA).ravel())[0,1])
            path = align / (stem + "_alignment.npz")
            with np.load(path) as maps:
                valid = validity(maps["points"], maps["confidence"])
            h, w = valid.shape
            src_size, compact = im.shape[::-1], small.shape[::-1]
            m, size, offset = crop_transform(src_size, compact, (w,h))
            inv = np.linalg.inv(m)
            x, y = offset
            crop = cv.resize(small, tuple(size), interpolation=cv.INTER_AREA)[y:y+h,x:x+w]
            stretch = cv.resize(small, (w,h), interpolation=cv.INTER_AREA)
            edge = cv.morphologyEx(valid.astype("uint8"), cv.MORPH_GRADIENT, np.ones((3,3),np.uint8)) > 0
            before, after = [edge_support(g, edge) for g in (stretch,crop)]
            corners = np.array([[0,0,1],[w-1,h-1,1],[w-1,0,1],[0,h-1,1]]).T
            original = inv @ corners
            error = float(np.abs(m @ original - corners).max())
            inside = (original[:2]>=-0.5).all() and (original[:2].T < np.array(src_size)-0.5).all()
            if not (similarity > .98 and error < 1e-6 and inside and valid.any()):
                raise ValueError(f"Pixel integrity failure {name}")
            if min(np.array([w,h])/size) < .9 and (after is None or before is None or after <= before):
                raise ValueError(f"Large crop unsupported by edges for {name}")
            for sub, img in [("valid_depth_masks",valid.astype("uint8")*255),("processed",crop)]:
                if not cv.imwrite(str(out/sub/(stem+".png")),img):
                    raise IOError(name)
            rows.append(dict(name=name, source_wh=src_size, transport_wh=compact, map_wh=[w,h],
                             source_hash=entry["working_sha256"], transport_hash=hashlib.sha256(raw).hexdigest(),
                             points_hash=sha(path), resized_wh=size.tolist(), crop_xy=offset.tolist(),
                             original_to_map=m.tolist(), map_to_original=inv.tolist(),
                             similarity=similarity, round_trip_px=error, valid=int(valid.sum()),
                             invalid=int(valid.size-valid.sum()), edge_stretch=before, edge_crop=after))
            panel = cv.cvtColor(crop,cv.COLOR_GRAY2BGR)
            panel[edge]=(35,155,255)
            cards.append(f"<article><h2>{html.escape(name)}</h2>{preview(panel)}</article>")
    save(out/"image_transforms.json",dict(method="recovered MapAnything center crop, pixel centers",
         archive_hash=sha(archive), camera_hash=sha(align/"alignment_metadata.json"), images=rows, decision="proceed"))
    report(out,"pixel_review.html","Depth coverage", "Orange marks the boundaries of usable depth on each recovered crop. "
           "Parts of the original photo outside this view have no direct depth.<section>"+''.join(cards)+"</section>")
    print(len(rows), "verified. Valid pixels", sum(r["valid"] for r in rows), "rejected",sum(r["invalid"] for r in rows))
    for r in rows:
        if max(r["crop_xy"])>10:
            print(r["name"],r["crop_xy"],r["edge_stretch"],r["edge_crop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room",type=Path)
    run(parser.parse_args().room)
