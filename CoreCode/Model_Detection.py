# -*- coding: utf-8 -*-
"""
    Usage: edit the [Config] section → python Model _Detection.py
"""

from __future__ import annotations
import csv
import time
from pathlib import Path
import numpy as np
import yaml

# ============================ [Config] ============================
ONNX_MODEL = r"/root/autodl-tmp/ONNX/Base.onnx"
DATA = r"/root/Ultralytics_3163014336/ultralytics/cfg/datasets/Sugarcane.yaml"
SPLIT = "val"
IMGSZ = 640
BATCH = 8            # automatically reduced to 1 for a static onnx batch
CONF = None          
IOU = 0.7            
MAX_DET = 300
DEVICE = "cuda"       # "cpu" or "cuda" (requires onnxruntime-gpu)
PRINT_PER_CLASS = True
SAVE_CSV = True
CSV_PATH = "val_onnx_only.csv"
# ====================================================================
IMG_SUFFIX = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm"}
PAD_VALUE = 114
MAX_NMS = 30000
MAX_WH = 7680


def abs_path(p):
    p = Path(p)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()

# ============================ Dataset ============================
def _labels_of(img_path: str) -> Path:
    p = Path(img_path)
    if "images" in p.parts:
        i = len(p.parts) - 1 - p.parts[::-1].index("images")
        parts = list(p.parts)
        parts[i] = "labels"
        return Path(*parts).with_suffix(".txt")
    return p.parent.parent / "labels" / (p.stem + ".txt")

def collect_images() -> tuple[list[str], dict]:
    yml = abs_path(DATA)
    with open(yml, encoding="utf-8") as f:
        d = yaml.safe_load(f)

    base = Path(d["path"]).expanduser() if d.get("path") else yml.parent
    if not base.is_absolute():
        base = (yml.parent / base).resolve()

    entry = d.get(SPLIT) or d.get("val")
    if entry is None:
        raise KeyError(f"'{SPLIT}' entry not found in data.yaml")
    entries = entry if isinstance(entry, list) else [entry]

    imgs: list[str] = []
    for e in entries:
        p = Path(str(e))
        if not p.is_absolute():
            p = (base / p).resolve()
        if p.is_dir():
            imgs += [str(q) for q in sorted(p.rglob("*")) if q.suffix.lower() in IMG_SUFFIX]
        elif p.suffix == ".txt":
            with open(p, encoding="utf-8") as f:
                imgs += [str((base / ln.strip()).resolve()) for ln in f if ln.strip()]
        else:
            imgs.append(str(p))
    return sorted(set(imgs)), d

def load_targets(lbl: Path, imgsz: int):
    if not lbl.exists() or lbl.stat().st_size == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int32)
    a = np.loadtxt(lbl, ndmin=2, dtype=np.float32)
    if a.size == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int32)
    cls = a[:, 0].astype(np.int32)
    cx, cy, w, h = a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) * imgsz
    return xyxy.astype(np.float32), cls

# ============================ Preprocessing ============================
def letterbox(img: np.ndarray, new_shape: int, scaleup: bool = False):
    from PIL import Image

    h0, w0 = img.shape[:2]
    r = min(new_shape / h0, new_shape / w0)
    if not scaleup:
        r = min(r, 1.0)
    unpad_w, unpad_h = round(w0 * r), round(h0 * r)
    if (w0, h0) != (unpad_w, unpad_h):
        img = np.asarray(Image.fromarray(img).resize((unpad_w, unpad_h), Image.BILINEAR))

    dw, dh = (new_shape - unpad_w) / 2, (new_shape - unpad_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = np.full((new_shape, new_shape, 3), PAD_VALUE, np.uint8)
    canvas[top:top + unpad_h, left:left + unpad_w] = img
    return canvas

def preprocess(raw_rgb: np.ndarray, imgsz: int) -> np.ndarray:
    """RGB → letterbox → CHW → /255 → (1,3,H,W). Consistent with Format: no channel flip."""
    canvas = letterbox(raw_rgb, imgsz)
    x = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
    return x[None]

# ============================ Postprocessing ============================
def xywh2xyxy(x: np.ndarray) -> np.ndarray:
    y = np.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1, yy1 = np.maximum(x1[i], x1[rest]), np.maximum(y1[i], y1[rest])
        xx2, yy2 = np.minimum(x2[i], x2[rest]), np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.clip(areas[i] + areas[rest] - inter, 1e-9, None)
        order = rest[iou <= iou_thr]
    return np.array(keep, np.int64)

def nms_multi_label(out: np.ndarray, conf: float, iou: float, max_det: int, nc_expect: int | None = None):
    p = out[0] if out.ndim == 3 else out
    if p.ndim == 2 and p.shape[1] == 6 and p.shape[0] <= 1000:
        m = p[:, 4] > conf
        pp = p[m][:max_det]
        return pp[:, :4].astype(np.float32), pp[:, 4].astype(np.float32), pp[:, 5].astype(np.int32)

    if p.shape[0] < p.shape[1]:
        p = p.T                                   # → (N, 4+nc)
    boxes_all = p[:, :4].astype(np.float32)
    scores_all = p[:, 4:]
    nc = scores_all.shape[1]
    if nc_expect is not None and nc != nc_expect:
        print(f"[WARNING] output channels {nc} != nc={nc_expect} in data.yaml (seg models carry extra mask coefficients)")

    keep_anchor = scores_all.max(1) > conf        
    boxes_all, scores_all = boxes_all[keep_anchor], scores_all[keep_anchor]
    if len(boxes_all) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)

    # multi_label:
    ai, cj = np.where(scores_all > conf)
    boxes = xywh2xyxy(boxes_all[ai])
    confs = scores_all[ai, cj]
    clss = cj.astype(np.int32)

    if len(boxes) > MAX_NMS:                      
        top = np.argsort(-confs)[:MAX_NMS]
        boxes, confs, clss = boxes[top], confs[top], clss[top]

    off = clss[:, None].astype(np.float32) * MAX_WH
    keep = _nms(boxes + off, confs, iou)[:max_det]
    return boxes[keep], confs[keep], clss[keep]

# ============================ Matching / AP ============================
def iou_gt_pred(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Returns (n_gt, n_pred)."""
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)), np.float32)
    lt = np.maximum(gt[:, None, :2], pred[None, :, :2])
    rb = np.minimum(gt[:, None, 2:], pred[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    ag = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    ap = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    return inter / np.maximum(ag[:, None] + ap[None, :] - inter, 1e-9)

def match_predictions_tp(pred_cls, gt_cls, iou, iouv):
    correct = np.zeros((len(pred_cls), len(iouv)), bool)
    if len(pred_cls) == 0:
        return correct
    m = (gt_cls[:, None] == pred_cls[None, :])
    iou = iou * m
    for i, t in enumerate(iouv):
        matches = np.array(np.nonzero(iou >= t)).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct

def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(fn(np.interp(x, mrec, mpre), x))

def smooth(y: np.ndarray, f: float = 0.05) -> np.ndarray:
    """utils/metrics.py:1128-1133."""
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")

def ap_per_class(tp, conf, pred_cls, target_cls, eps=1e-16):
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]

    x = np.linspace(0, 1, 1000)
    ap = np.zeros((nc, tp.shape[1]))
    p_curve = np.zeros((nc, 1000))
    r_curve = np.zeros((nc, 1000))

    for ci, c in enumerate(unique_classes):
        sel = pred_cls == c
        n_l, n_p = nt[ci], sel.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[sel]).cumsum(0)
        tpc = tp[sel].cumsum(0)
        recall = tpc / (n_l + eps)
        r_curve[ci] = np.interp(-x, -conf[sel], recall[:, 0], left=0)
        precision = tpc / (tpc + fpc)
        p_curve[ci] = np.interp(-x, -conf[sel], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[ci, j] = compute_ap(recall[:, j], precision[:, j])

    f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    bi = smooth(f1_curve.mean(0), 0.1).argmax()
    return p_curve[:, bi], r_curve[:, bi], f1_curve[:, bi], ap, unique_classes.astype(int)

# ============================ Main pipeline ============================
def build_session():
    import onnxruntime as ort
    avail = ort.get_available_providers()
    want = DEVICE.lower() == "cuda"
    if want and "CUDAExecutionProvider" not in avail:
        print(f"[WARNING] no CUDAExecutionProvider (available: {avail}), falling back to CPU")
        want = False
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if want else ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(abs_path(ONNX_MODEL)), providers=providers)
    inp = sess.get_inputs()[0]
    static_b = int(inp.shape[0]) if isinstance(inp.shape[0], int) else None
    bs = 1 if (static_b and static_b > 0) else max(1, BATCH)
    print(f"[Model] input {inp.name} {inp.shape}  output {[(o.name, o.shape) for o in sess.get_outputs()]}")
    print(f"[Model] provider={sess.get_providers()[0]}  batch={bs}")
    return sess, inp.name, bs

def main():
    from PIL import Image
    conf_thr = 0.001 if CONF is None else float(CONF)
    imgs, meta = collect_images()
    names = meta.get("names") or []
    nc_yaml = len(names)
    names_d = {i: str(n) for i, n in enumerate(names)} if isinstance(names, list) else \
        {int(k): str(v) for k, v in dict(names).items()}
    print(f"[Data] {SPLIT}: {len(imgs)} images, nc={nc_yaml}")
    print(f"[Settings] imgsz={IMGSZ} conf={conf_thr} iou={IOU} max_det={MAX_DET} "
          f"multi_label=True  iouv=0.5:0.95")
    sess, inp_name, bs = build_session()
    iouv = np.linspace(0.5, 0.95, 10)
    tp_all, conf_all, pcls_all = [], [], []
    tcls_all = []
    n_inst = 0
    t0 = time.time()
    infer_t = 0.0

    for start in range(0, len(imgs), bs):
        chunk = imgs[start:start + bs]
        xs = [preprocess(np.asarray(Image.open(p).convert("RGB")), IMGSZ) for p in chunk]
        batch = np.ascontiguousarray(np.concatenate(xs, 0)) if len(xs) > 1 else np.ascontiguousarray(xs[0])

        ti = time.time()
        outs = sess.run(None, {inp_name: batch})[0]
        infer_t += time.time() - ti

        for k, img_path in enumerate(chunk):
            pb, pc, pk = nms_multi_label(outs[k], conf_thr, IOU, MAX_DET, nc_yaml)
            gb, gk = load_targets(_labels_of(img_path), IMGSZ)
            n_inst += len(gb)

            iou = iou_gt_pred(gb, pb)
            tp_all.append(match_predictions_tp(pk, gk, iou, iouv))
            conf_all.append(pc)
            pcls_all.append(pk)
            tcls_all.append(gk)

        done = min(start + bs, len(imgs))
        if done % 200 < bs or done == len(imgs):
            print(f"  {done}/{len(imgs)} ...")

    tp = np.concatenate(tp_all, 0) if tp_all else np.zeros((0, 10), bool)
    conf = np.concatenate(conf_all, 0) if conf_all else np.zeros((0,), np.float32)
    pcls = np.concatenate(pcls_all, 0) if pcls_all else np.zeros((0,), np.int32)
    tcls = np.concatenate(tcls_all, 0) if tcls_all else np.zeros((0,), np.int32)

    p, r, f1, ap, ucls = ap_per_class(tp, conf, pcls, tcls)

    mp, mr, mf1 = float(np.mean(p)), float(np.mean(r)), float(np.mean(f1))
    map50 = float(ap[:, 0].mean()) if len(ap) else 0.0
    map75 = float(ap[:, 5].mean()) if len(ap) else 0.0
    map5095 = float(ap.mean()) if len(ap) else 0.0

    wall = time.time() - t0
    print("\n" + "=" * 78)
    print(f"images={len(imgs)}  instances={n_inst}  preds={len(conf)}  "
          f"infer={infer_t:.2f}s ({len(imgs) / max(infer_t, 1e-9):.1f} img/s)  wall={wall:.1f}s")
    print("=" * 78)
    print(f"{'Class':<24}{'P':>9}{'R':>9}{'mAP50':>9}{'mAP75':>9}{'mAP50-95':>10}{'n':>7}")
    print(f"{'all':<24}{mp:>9.5f}{mr:>9.5f}{map50:>9.5f}{map75:>9.5f}{map5095:>10.5f}"
          f"{int(len(tcls)):>7}")

    rows = [["all", f"{mp:.6f}", f"{mr:.6f}", f"{map50:.6f}", f"{map75:.6f}", f"{map5095:.6f}", len(tcls)]]
    if PRINT_PER_CLASS:
        for i, c in enumerate(ucls):
            cnt = int((tcls == c).sum())
            print(f"{names_d.get(int(c), str(c)):<24}{p[i]:>9.5f}{r[i]:>9.5f}{ap[i, 0]:>9.5f}"
                  f"{ap[i, 5]:>9.5f}{ap[i].mean():>10.5f}{cnt:>7}")
            rows.append([names_d.get(int(c), str(c)), f"{p[i]:.6f}", f"{r[i]:.6f}",
                         f"{ap[i, 0]:.6f}", f"{ap[i, 5]:.6f}", f"{ap[i].mean():.6f}", cnt])

    if SAVE_CSV:
        out = abs_path(CSV_PATH)
        with out.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["class", "P", "R", "mAP50", "mAP75", "mAP50-95", "instances"])
            w.writerows(rows)
        print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
