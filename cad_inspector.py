"""
CAD vs Real part inspector
==========================

Problem 1 : For every part listed in the JSON, decide if it is PRESENT or ABSENT in the real image.
Problem 2 : For every present part, check if it is at the CORRECT LOCATION and has the CORRECT SIZE
            compared with the CAD render.

Inputs (all pixel-aligned, same resolution):
    real image  : photo of the physical assembly
    cad image   : render of the CAD model from the same viewpoint
    mask image  : stencil mask rendered from CAD (part id stored in the red channel)
    json        : list of {Name, StencilValue}

Method (classical CV, no training data needed):
    1. Clean the stencil mask -> one binary mask per part (drop anti-aliasing specks).
       Parts with too few visible pixels are reported as NOT VISIBLE (cannot be verified from this view).
    2. Domain-invariant structure maps: CLAHE -> Sobel gradient magnitude -> blur, for both CAD and real.
       (Colours differ between render and photo; edges/shape do not.)
    3. Presence  = combination of
         a) structure score  : masked normalised cross-correlation of CAD vs real edge maps around the part
                               (small search tolerance to absorb CAD/photo misregistration)
         b) sibling score    : parts of the same type (e.g. 5 identical bolts) must look alike in the photo.
                               Rotation-invariant LBP + intensity histogram, compared against siblings.
                               Catches "something is there but it is not this part".
    4. Location / size (Problem 2), per fastener cluster (bolt head + washer ...)
         - Learn the local appearance of the host plate from photo pixels the CAD labels as host;
           pixels that deviate (and are not explained by the host's own CAD edges) are part pixels.
         - Segment the cluster near its CAD footprint; take convex-hull centroid and area.
         - Run the SAME measurement on the CAD render and compare, so method biases cancel out.
         - Remove the global CAD->photo misregistration (median over clusters).
         - Residual shift > LOC_TOL * part diameter  -> MISPLACED
         - Size ratio outside [1/SIZE_TOL, SIZE_TOL] -> WRONG_SIZE
         - A part absent at its CAD spot but found clearly displaced / enlarged nearby (and the CAD
           structure matches at the found pose) is reported MISPLACED / WRONG_SIZE instead of ABSENT.

Usage:
    python cad_inspector.py --real R.png --cad C.png --mask M.bmp --json parts.json --out outputs
"""
import argparse, json, os, re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- parameters
OBJ_LONG_SIDE = 950         # images are rescaled so the CAD object is this long (pixel parameters below refer to it)
MIN_VISIBLE_PX = 350        # at working size; smaller parts are "not visible / not verifiable"
BIG_PART_FRAC = 0.05        # parts covering > 5% of the image are treated as the host structure
STRUCT_TOL_PX = 6           # misregistration tolerance for the presence score
STRUCT_THRESH = 0.65        # structure score below this -> absent
BIG_STRUCT_THRESH = 1.15    # big parts: edge support on CAD outline / support on offset outlines
SIB_RATIO_THRESH = 1.6      # sibling outlier ratio above this -> absent / wrong part
LOC_TOL = 0.35              # allowed residual centre shift as fraction of part diameter
SIZE_TOL = 1.20             # allowed scale factor
MEASURABLE_HOST_FRAC = 0.75  # cluster must be surrounded by host structure to measure location
DEV_THRESH = 3.0            # host-deviation threshold (robust z-score) for part segmentation

COL = {'PRESENT': (60, 200, 60), 'ABSENT': (40, 40, 230), 'MISPLACED': (0, 165, 255),
       'WRONG_SIZE': (230, 60, 200), 'NOT_VISIBLE': (160, 160, 160)}


# ---------------------------------------------------------------- helpers
class InputError(Exception):
    """Problem with the user's input files (reported cleanly, without a traceback)."""


def read_image(path, what, flags=cv2.IMREAD_COLOR):
    if not os.path.isfile(path):
        raise InputError(f'{what} file not found: {path}')
    # np.fromfile + imdecode also works with non-ASCII Windows paths (cv2.imread does not)
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if img is None:
        raise InputError(f'{what} file could not be read as an image: {path}')
    return img


NAME_KEYS = ('name', 'partname', 'part_name', 'part')
VALUE_KEYS = ('stencilvalue', 'stencil', 'pixelvalue', 'pixel_value', 'pixel', 'value', 'id')


def parse_parts_json(path):
    """Returns {stencil_value: part_name}. Accepts the formats seen so far:
         {"Mask.bmp": [{"Name": .., "StencilValue": ..}, ...]}   (provided sample)
         [{"Name": .., "StencilValue": ..}, ...]
         {"part name": pixel_value, ...}  or  {"pixel_value": "part name", ...}"""
    if not os.path.isfile(path):
        raise InputError(f'JSON file not found: {path}')
    try:
        with open(path, encoding='utf-8-sig') as f:
            js = json.load(f)
    except (ValueError, UnicodeDecodeError) as e:
        raise InputError(f'JSON file is not valid JSON: {path} ({e})')

    def from_entries(entries):
        out = {}
        for e in entries:
            if not isinstance(e, dict):
                return None
            low = {str(k).lower(): v for k, v in e.items()}
            n = next((low[k] for k in NAME_KEYS if k in low), None)
            v = next((low[k] for k in VALUE_KEYS if k in low), None)
            if n is None or v is None:
                return None
            v = int(v)
            out[v] = f'{out[v]} / {n}' if v in out else str(n)     # same stencil value -> keep both names
        return out

    parts = None
    if isinstance(js, list):
        parts = from_entries(js)
    elif isinstance(js, dict):
        lists = [v for v in js.values() if isinstance(v, list)]
        if lists:
            parts = {}
            for l in lists:
                p = from_entries(l)
                if p is None:
                    parts = None
                    break
                parts.update(p)
        elif all(isinstance(v, (int, float)) for v in js.values()):
            parts = {int(v): str(k) for k, v in js.items()}
        elif all(str(k).lstrip('-').isdigit() for k in js):
            parts = {int(k): str(v) for k, v in js.items()}
    if not parts:
        raise InputError(f'JSON format not recognised (expected part names with stencil/pixel values): {path}')
    parts.pop(0, None)                                              # 0 = background
    return parts


def pick_mask_channel(mask, values):
    """Stencil ids may be stored in any channel (sample: red). Pick the channel whose
    non-zero pixels best match the stencil values listed in the JSON."""
    if mask.ndim == 2:
        return mask
    best, best_score = mask[..., -1], -1
    vals = np.array(sorted(values))
    for c in range(mask.shape[2]):
        ch = mask[..., c]
        nz = ch[ch > 0]
        score = np.isin(nz, vals).mean() * min(1.0, nz.size / 1000.0) if nz.size else 0
        if score > best_score:
            best, best_score = ch, score
    return best


def load_inputs(real_p, cad_p, mask_p, json_p):
    parts = parse_parts_json(json_p)
    real = read_image(real_p, 'Real image')
    cad = read_image(cad_p, 'CAD image')
    raw = read_image(mask_p, 'Mask', cv2.IMREAD_UNCHANGED)
    if raw.ndim == 3 and raw.shape[2] == 4:
        raw = raw[..., :3]
    if raw.dtype != np.uint8 and raw.max() <= 255:
        raw = raw.astype(np.uint8)
    # the BGR order of OpenCV means the red channel is index 2 (the sample's stencil channel)
    mask = pick_mask_channel(raw, parts.keys())
    H, W = mask.shape[:2]
    for name, img in (('Real image', real), ('CAD image', cad)):
        h, w = img.shape[:2]
        if (h, w) != (H, W):
            if abs(w / h - W / H) > 0.01:
                raise InputError(f'{name} is {w}x{h} but the mask is {W}x{H}: different aspect ratio, '
                                 f'the images must show the same (aligned) view')
            print(f'note: {name} resized from {w}x{h} to mask size {W}x{H}')
    real = cv2.resize(real, (W, H), interpolation=cv2.INTER_AREA) if real.shape[:2] != (H, W) else real
    cad = cv2.resize(cad, (W, H), interpolation=cv2.INTER_AREA) if cad.shape[:2] != (H, W) else cad
    if not np.isin(np.unique(mask), list(parts) + [0]).any() or not np.isin(list(parts), np.unique(mask)).any():
        raise InputError('none of the stencil values in the JSON occur in the mask - wrong mask/JSON pair?')
    return real, cad, mask, parts


def clean_part_mask(mask, v):
    """Binary mask of stencil value v, keeping only significant connected components."""
    pm = (mask == v).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(pm)
    if n <= 1:
        return pm
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(0.2 * big, 30)]
    return np.isin(lab, keep).astype(np.uint8)


def edge_map(img):
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    g = cv2.GaussianBlur(g, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    mag /= (np.percentile(mag, 99) + 1e-6)
    return cv2.GaussianBlur(np.clip(mag, 0, 1), (0, 0), 2)


def lbp_ri(gray):
    """Rotation-invariant uniform LBP (10 bins)."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, np.uint8)
    for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        nb = g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
        code |= ((nb >= c + 3).astype(np.uint8) << k)
    bits = np.unpackbits(code[..., None], axis=-1).sum(-1)
    rot = (code << 1) | (code >> 7)
    trans = np.unpackbits((code ^ rot)[..., None], axis=-1).sum(-1)
    out = np.where(trans <= 2, bits, 9).astype(np.uint8)
    return np.pad(out, 1, constant_values=9)


def part_type(name):
    """'Bolts_M8_3' -> 'Bolts_M8', 'hex nut ..._1.019' -> 'hex nut ..._1'"""
    return re.sub(r'[\d.\-_ ]+$', '', name)


def template_box(pm, pad_frac=0.15, min_pad=4):
    x, y, w, h = cv2.boundingRect(pm)
    pad = max(min_pad, int(pad_frac * max(w, h)))
    H, W = pm.shape
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    wmask = cv2.dilate(pm, np.ones((2 * pad + 1,) * 2, np.uint8))[y0:y1, x0:x1].astype(np.float32)
    return (x0, y0, x1, y1), wmask


def masked_match(search, templ, wmask):
    res = cv2.matchTemplate(search, templ, cv2.TM_CCORR_NORMED, mask=wmask)
    return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------- core
class Inspector:
    def __init__(self, real, cad, mask, parts):
        self.full_shape = real.shape[:2]
        # Normalise the OBJECT size (not the image size): all pixel parameters below are tuned for an
        # object whose CAD silhouette is ~OBJ_LONG_SIDE px long. Works for any photo resolution / framing.
        _, _, bw, bh = cv2.boundingRect((mask > 0).astype(np.uint8))
        s = float(np.clip(OBJ_LONG_SIDE / max(bw, bh, 1), 0.05, 2.0))
        if s > 1.6:
            print(f'warning: low-resolution input (object only {max(bw, bh)} px long) - results are less reliable')
        self.s = s
        it = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
        self.real = cv2.resize(real, None, fx=s, fy=s, interpolation=it)
        self.cad = cv2.resize(cad, None, fx=s, fy=s, interpolation=it)
        self.mask = cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        self.parts = parts
        self.real_full, self.cad_full, self.mask_full = real, cad, mask   # used for precise outline fitting
        self._dt = {}
        self._full_masks = {}
        self.ER, self.EC = edge_map(self.real), edge_map(self.cad)
        self.lbp = lbp_ri(cv2.cvtColor(self.real, cv2.COLOR_BGR2GRAY))
        self.lab = cv2.cvtColor(self.real, cv2.COLOR_BGR2LAB)

    # ---- presence cues
    def structure_score(self, pm, big):
        H, W = pm.shape
        if big:   # host structure: do real edges follow the CAD silhouette outline?
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            outline = cv2.morphologyEx(pm, cv2.MORPH_GRADIENT, k) > 0
            ring_in = cv2.morphologyEx(cv2.erode(pm, np.ones((41, 41), np.uint8)), cv2.MORPH_GRADIENT, k) > 0
            ring_out = cv2.morphologyEx(cv2.dilate(pm, np.ones((41, 41), np.uint8)), cv2.MORPH_GRADIENT, k) > 0
            E = cv2.dilate((self.ER > 0.25).astype(np.uint8), np.ones((2 * STRUCT_TOL_PX + 1,) * 2, np.uint8))
            base = 0.5 * (E[ring_in].mean() + E[ring_out].mean()) + 1e-3
            return float(min(E[outline].mean() / base, 10.0))   # capped: baseline ~0 on flat plates
        (x0, y0, x1, y1), wm = template_box(pm)
        T = self.EC[y0:y1, x0:x1]
        tol = STRUCT_TOL_PX
        sx0, sy0, sx1, sy1 = max(0, x0 - tol), max(0, y0 - tol), min(W, x1 + tol), min(H, y1 + tol)
        return float(masked_match(self.ER[sy0:sy1, sx0:sx1], T, wm).max())

    def structure_at_pose(self, pm, dx, dy, scale):
        """Structure score of the CAD part after moving it by (dx,dy) and scaling by `scale`."""
        H, W = pm.shape
        (x0, y0, x1, y1), wm = template_box(pm)
        T = cv2.resize(self.EC[y0:y1, x0:x1], None, fx=scale, fy=scale)
        Wm = cv2.resize(wm, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        th, tw = T.shape
        cx, cy = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
        tol = STRUCT_TOL_PX + 4
        sx0, sy0 = int(cx - tw / 2 - tol), int(cy - th / 2 - tol)
        sx1, sy1 = sx0 + tw + 2 * tol, sy0 + th + 2 * tol
        if sx0 < 0 or sy0 < 0 or sx1 > W or sy1 > H:
            return 0.0
        return float(masked_match(self.ER[sy0:sy1, sx0:sx1], T, Wm).max())

    def appearance_hist(self, pm):
        e = cv2.erode(pm, np.ones((3, 3), np.uint8)) > 0
        if e.sum() < 20:
            e = pm > 0
        h1 = np.bincount(self.lbp[e], minlength=10) / e.sum()
        h2 = cv2.calcHist([self.lab], [0], e.astype(np.uint8), [16], [0, 256]).ravel()
        return np.r_[h1, h2 / (h2.sum() + 1e-9)]

    # ---- location / size (Problem 2)
    def host_deviation(self, img, small_union, host_ids):
        """Per-pixel deviation from the local appearance of the host structure (plate / box).
        Host appearance is learned from real pixels that the CAD says are host and far from small parts."""
        M = self.mask
        host = np.isin(M, host_ids).astype(np.uint8)
        host &= (cv2.dilate(small_union, np.ones((25, 25), np.uint8)) == 0)
        host = cv2.erode(host, np.ones((9, 9), np.uint8))
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        hm = host.astype(np.float32)
        den = cv2.GaussianBlur(hm, (0, 0), 25) + 1e-4
        local = np.dstack([cv2.GaussianBlur(lab[..., c] * hm, (0, 0), 25) / den for c in range(3)])
        resid = lab - local                                   # removes slow shading of the plate
        sd = np.array([np.median(np.abs(resid[..., c][host > 0])) * 1.48 + 1.0 for c in range(3)])
        dev = np.sqrt(((resid / sd) ** 2).sum(-1) / 3.0)
        # deviations explained by the host's own geometry (rims, plate borders, slots) are not parts
        host_edges = (self.EC > 0.35) & (cv2.dilate(small_union, np.ones((5, 5), np.uint8)) == 0)
        host_edges = cv2.dilate(host_edges.astype(np.uint8), np.ones((2 * STRUCT_TOL_PX + 1,) * 2, np.uint8))
        dev[host_edges > 0] = 0
        return dev

    def measure_cluster(self, cm, others, allowed, dev):
        """Segment the real footprint of a fastener cluster near its CAD footprint `cm`.
        Returns centroid shift and size ratio, both computed on convex hulls (robust to
        washers that partly blend into the plate)."""
        x, y, w, h = cv2.boundingRect(cm)
        diam = max(w, h)
        cad_hull = cv2.convexHull(cv2.findNonZero(cm))
        cad_area = cv2.contourArea(cad_hull)
        Mc = cv2.moments(cad_hull)
        if Mc['m00'] <= 0 or cad_area <= 0:
            return None
        ccx, ccy = Mc['m10'] / Mc['m00'], Mc['m01'] / Mc['m00']
        region = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * diam + 1,) * 2))
        region &= allowed
        region &= (cv2.dilate(others, np.ones((9, 9), np.uint8)) == 0)   # never steal a neighbour
        fg = ((dev > DEV_THRESH) & (region > 0)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k = max(5, int(0.2 * diam)) | 1
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, lab, st, cen = cv2.connectedComponentsWithStats(fg)
        best, bscore = None, 0.0
        for i in range(1, n):
            a = st[i, cv2.CC_STAT_AREA]
            if a < 0.10 * cad_area:
                continue
            dist = np.hypot(cen[i][0] - ccx, cen[i][1] - ccy)
            sc = min(a, 2.0 * cad_area) * np.exp(-dist / diam)
            if sc > bscore:
                best, bscore = i, sc
        if best is None:
            return None
        # merge fragments belonging to the same object (close to the main blob)
        bx, by = cen[best]
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.03 * cad_area
                and np.hypot(cen[i][0] - bx, cen[i][1] - by) < 0.6 * diam]
        pts = cv2.findNonZero(np.isin(lab, keep).astype(np.uint8))
        if pts is None:
            return None
        hull = cv2.convexHull(pts)
        area = cv2.contourArea(hull)
        Mr = cv2.moments(hull)
        if Mr['m00'] <= 0 or area <= 0:
            return None
        rx, ry = Mr['m10'] / Mr['m00'], Mr['m01'] / Mr['m00']
        return {'dx': rx - ccx, 'dy': ry - ccy, 'scale': float(np.sqrt(area / cad_area)),
                'cad_c': (ccx, ccy), 'diam': diam, 'contour': hull}

    # ---- precise outline fitting (full resolution)
    def lab_full(self, which):
        """Full-resolution, lightly smoothed Lab image (for boundary-contrast sampling)."""
        if which not in self._dt:
            img = self.real_full if which == 'real' else self.cad_full
            lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
            self._dt[which] = [np.ascontiguousarray(lab[..., i]) for i in range(3)]
        return self._dt[which]

    def full_part_mask(self, v):
        if v not in self._full_masks:
            self._full_masks[v] = clean_part_mask(self.mask_full, v)
        return self._full_masks[v]

    def fit_outline(self, which, ids, dx0, dy0, s0, search_frac=0.18, scale_range=(0.90, 1.10)):
        """Slide + scale the exact CAD outline of a cluster until it lies on the part's real boundary.
        Criterion: colour contrast between a thin band just inside and just outside the outline,
        averaged around the whole outline with a consistent sign (a washer is lighter/darker than the
        plate all the way round; texture inside the part cancels out). Full resolution; coarse grid,
        then sub-pixel refinement. (dx0, dy0, s0): initial guess in full-res px."""
        cm = np.zeros(self.mask_full.shape, np.uint8)
        for v in ids:
            cm |= self.full_part_mask(v)
        cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        outer = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        Mo = cv2.moments(outer)
        if Mo['m00'] <= 0:
            return None
        c = np.array([Mo['m10'] / Mo['m00'], Mo['m01'] / Mo['m00']], np.float32)
        (_, _), r_enc = cv2.minEnclosingCircle(outer)
        diam = 2.0 * r_enc
        # outward unit normals of the outline (smoothed tangent), sub-sampled every ~3 px
        n_pts = len(outer)
        k = max(2, n_pts // 100)
        tang = np.roll(outer, -k, 0) - np.roll(outer, k, 0)
        nrm = np.stack([tang[:, 1], -tang[:, 0]], 1)
        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6)
        if cv2.pointPolygonTest(outer.reshape(-1, 1, 2), tuple(map(float, outer[0] + 3 * nrm[0])), False) > 0:
            nrm = -nrm                                             # make normals point outwards
        sel = slice(None, None, 3)
        pts, nrm = outer[sel] - c, nrm[sel]
        band = max(3.0, 0.03 * diam)                               # sample this far inside / outside
        L = self.lab_full(which)
        H, W = L[0].shape

        def sample(ch, x, y):
            x0 = np.clip(np.floor(x).astype(np.int32), 0, W - 2); y0 = np.clip(np.floor(y).astype(np.int32), 0, H - 2)
            fx = np.clip(x - x0, 0, 1); fy = np.clip(y - y0, 0, 1)
            return (ch[y0, x0] * (1 - fx) * (1 - fy) + ch[y0, x0 + 1] * fx * (1 - fy) +
                    ch[y0 + 1, x0] * (1 - fx) * fy + ch[y0 + 1, x0 + 1] * fx * fy)

        def cost(dxs, dys, s):
            # dxs, dys: (K,) candidate shifts -> negative consistent inside/outside contrast
            bx = (c[0] + s * pts[:, 0])[None, :] + dxs[:, None]
            by = (c[1] + s * pts[:, 1])[None, :] + dys[:, None]
            tot = 0.0
            for ch in L:
                d = (sample(ch, bx - band * nrm[:, 0], by - band * nrm[:, 1]) -
                     sample(ch, bx + band * nrm[:, 0], by + band * nrm[:, 1]))
                tot = tot + d.mean(1) ** 2                         # consistent sign around the outline
            return -np.sqrt(tot)

        best = (np.inf, dx0, dy0, s0)
        R = max(6.0, search_frac * diam)
        step = max(1.0, R / 20)
        g = np.arange(-R, R + 1e-6, step)
        GX, GY = np.meshgrid(g, g)
        GX, GY = GX.ravel() + dx0, GY.ravel() + dy0
        lo = min(scale_range[0] * s0, 0.95)                        # always allow 'same size as CAD'
        hi = max(scale_range[1] * s0, 1.05)
        for s in np.arange(lo, hi + 1e-6, 0.01):
            cst = cost(GX, GY, s)
            i = int(np.argmin(cst))
            if cst[i] < best[0]:
                best = (float(cst[i]), float(GX[i]), float(GY[i]), float(s))
        for it in range(2):                                        # sub-pixel refinement
            _, bx, by, bs = best
            r = step if it == 0 else 1.0
            g = np.arange(-r, r + 1e-6, r / 6)
            GX, GY = np.meshgrid(g, g)
            GX, GY = GX.ravel() + bx, GY.ravel() + by
            for s in bs * np.arange(0.985, 1.0151, 0.0025):
                cst = cost(GX, GY, s)
                i = int(np.argmin(cst))
                if cst[i] < best[0]:
                    best = (float(cst[i]), float(GX[i]), float(GY[i]), float(s))
        err, dx, dy, s = best
        # fitted contours of every part of the cluster (for drawing)
        fitted = {}
        for v in ids:
            pc, _ = cv2.findContours(self.full_part_mask(v), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            fitted[v] = [(p.reshape(-1, 2).astype(np.float32) - c) * s + c + np.array([dx, dy], np.float32)
                         for p in pc]
        q = (outer - c) * s + c + np.array([dx, dy], np.float32)
        return {'dx': dx, 'dy': dy, 's': s, 'err': err, 'c': c, 'diam': diam, 'outer': q, 'parts': fitted}

    # ---- main
    def run(self):
        M = self.mask
        res = {}
        masks = {}
        for v, name in self.parts.items():
            pm = clean_part_mask(M, v)
            area = int(pm.sum())
            r = {'stencil': v, 'name': name, 'type': part_type(name), 'visible_px': int(area / self.s ** 2)}
            if area < MIN_VISIBLE_PX:
                r['status'] = 'NOT_VISIBLE'
                r['reason'] = 'part is (almost) fully occluded in the CAD view - cannot be verified'
                res[v] = r
                continue
            masks[v] = pm
            r['big'] = bool(area > BIG_PART_FRAC * M.size)
            r['structure'] = round(self.structure_score(pm, r['big']), 3)
            res[v] = r

        # sibling consistency (same part type, comparable visible size)
        hists = {v: self.appearance_hist(masks[v]) for v in masks if not res[v]['big']}
        groups = {}
        for v in hists:
            groups.setdefault(res[v]['type'], []).append(v)
        for t, vs in groups.items():
            if len(vs) < 3:
                continue
            d = {}
            for v in vs:
                a = masks[v].sum()
                sib = [u for u in vs if u != v and 0.4 * a < masks[u].sum() < 2.5 * a]
                if len(sib) >= 2:
                    d[v] = float(np.median([0.5 * np.abs(hists[v] - hists[u]).sum() for u in sib]))
            if len(d) >= 3:
                ref = np.median(list(d.values())) + 1e-6
                for v, dv in d.items():
                    res[v]['sibling_ratio'] = round(dv / ref, 2)

        # presence decision
        for v in masks:
            r = res[v]
            thr = BIG_STRUCT_THRESH if r['big'] else STRUCT_THRESH
            reasons = []
            if r['structure'] < thr:
                reasons.append(f"structure score {r['structure']:.2f} < {thr}")
            if r.get('sibling_ratio', 0) > SIB_RATIO_THRESH:
                reasons.append(f"looks unlike its sibling parts (ratio {r['sibling_ratio']:.2f})")
            r['status'] = 'ABSENT' if reasons else 'PRESENT'
            r['reason'] = '; '.join(reasons) if reasons else 'structure matches CAD'

        # ---- Problem 2: location / size, measured per fastener cluster (bolt + washer ...)
        small = {v: m for v, m in masks.items() if not res[v]['big']}
        host_ids = [v for v in masks if res[v]['big']]
        union = np.zeros_like(M, np.uint8)
        for m in small.values():
            union |= m
        n, lab = cv2.connectedComponents(cv2.dilate(union, np.ones((7, 7), np.uint8)))
        clusters = []
        for i in range(1, n):
            ids = [v for v, m in small.items() if (m & (lab == i)).any()]
            clusters.append((ids, (lab == i).astype(np.uint8) & union))
        dev = self.host_deviation(self.real, union, host_ids) if host_ids else None
        dev_cad = self.host_deviation(self.cad, union, host_ids) if host_ids else None
        allowed = cv2.dilate(np.isin(M, host_ids + list(small)).astype(np.uint8), np.ones((5, 5), np.uint8))
        meas = {}
        for k, (ids, cm) in enumerate(clusters):
            if dev is None:
                break
            others = np.zeros_like(M, np.uint8)
            for j, (_, om) in enumerate(clusters):
                if j != k:
                    others |= om
            x, y, w, h = cv2.boundingRect(cm)
            ring = cv2.dilate(cm, np.ones((max(w, h) // 2 * 2 + 1,) * 2, np.uint8)) & (1 - cm)
            host_frac = float(np.isin(M[ring > 0], host_ids).mean()) if ring.any() else 0.0
            if host_frac < MEASURABLE_HOST_FRAC:
                meas[k] = 'edge'
                continue
            # same measurement on the CAD render = reference; method biases cancel out
            ref = self.measure_cluster(cm, others, allowed, dev_cad)
            if ref is None or not (0.6 <= ref['scale'] <= 1.6) or np.hypot(ref['dx'], ref['dy']) > 0.3 * ref['diam']:
                meas[k] = 'unreliable'
                continue
            m = self.measure_cluster(cm, others, allowed, dev)
            if m:
                m['dx'] -= ref['dx']; m['dy'] -= ref['dy']; m['scale'] /= ref['scale']
                m['cad_c'] = (ref['cad_c'][0] + ref['dx'], ref['cad_c'][1] + ref['dy'])
                m['ids'] = ids
                # precise pose: fit the exact CAD outline (from the mask = true CAD geometry) onto the
                # part's boundary in the photo, starting from the rough segmentation estimate
                fr = self.fit_outline('real', ids, m['dx'] / self.s, m['dy'] / self.s, m['scale'])
                if fr:
                    m['dx'], m['dy'], m['scale'] = fr['dx'] * self.s, fr['dy'] * self.s, fr['s']
                    m['cad_c'] = (fr['c'][0] * self.s, fr['c'][1] * self.s)
                    m['fit'] = fr
                    m['diam_cad_px'] = fr['diam']                      # full-res pixels
                    m['diam_real_px'] = fr['diam'] * fr['s']
            meas[k] = m
        # global CAD->photo misregistration: median over clusters whose parts all look present
        ok = [meas[k] for k, (ids, _) in enumerate(clusters)
              if isinstance(meas.get(k), dict) and all(res[v]['status'] == 'PRESENT' for v in ids)]
        gdx = float(np.median([m['dx'] for m in ok])) if ok else 0.0
        gdy = float(np.median([m['dy'] for m in ok])) if ok else 0.0
        gsc = float(np.median([m['scale'] for m in ok])) if len(ok) >= 3 else 1.0
        self.global_offset = (gdx / self.s, gdy / self.s, gsc)
        self.found = {}
        self.part_fit = {}
        for k, (ids, cm) in enumerate(clusters):
            m = meas.get(k)
            for v in ids:
                r = res[v]
                r['cluster'] = [int(u) for u in ids]
                if isinstance(m, dict) and 'fit' in m:
                    r['diameter_cad_px'] = round(m['diam_cad_px'] * gsc, 1)   # expected size in this photo
                    r['diameter_found_px'] = round(m['diam_real_px'], 1)
                if m == 'edge':
                    r['location_check'] = 'not verifiable: part lies on the silhouette edge in this view'
                    continue
                if m == 'unreliable':
                    r['location_check'] = 'not verifiable: part cannot be segmented reliably even in the CAD render'
                    continue
                if m is None:
                    if r['status'] == 'PRESENT':
                        r['location_check'] = 'not measurable'
                    continue
                rdx, rdy = m['dx'] - gdx, m['dy'] - gdy
                shift = float(np.hypot(rdx, rdy))
                rel = m['scale'] / gsc
                r['shift_px'] = [round(rdx / self.s, 1), round(rdy / self.s, 1)]
                r['shift_rel'] = round(shift / m['diam'], 3)
                r['scale'] = round(rel, 3)
                moved = shift > LOC_TOL * m['diam']
                far = shift > 0.5 * m['diam']
                resized = not (1 / SIZE_TOL <= rel <= SIZE_TOL)
                if not (moved or resized):
                    if r['status'] == 'PRESENT' and 'fit' in m:
                        self.part_fit[v] = m['fit']
                    continue
                if r['status'] == 'ABSENT':
                    # Something is there, but not at the CAD pose. Accept it as this part only if it is
                    # clearly displaced or clearly larger (a remnant / hole / paint blob looks smaller),
                    # AND the CAD structure matches at the measured pose.
                    if not ((far and 0.7 <= rel <= 1.45) or rel > SIZE_TOL):
                        continue          # a moved part keeps its own size; a much smaller blob is not it
                    s_pose = self.structure_at_pose(masks[v], (m['dx'] + gdx), (m['dy'] + gdy), m['scale'])
                    r['structure_at_found_pose'] = round(s_pose, 3)
                    if s_pose < STRUCT_THRESH:
                        continue
                issues = []
                if moved:
                    issues.append(f"centre offset ({rdx / self.s:+.0f},{rdy / self.s:+.0f}) px "
                                  f"= {100 * shift / m['diam']:.0f}% of part size")
                if resized:
                    if 'diameter_found_px' in r:
                        issues.append(f"size x{rel:.2f} of CAD (dia {r['diameter_found_px']:.0f} px, "
                                      f"CAD {r['diameter_cad_px']:.0f} px)")
                    else:
                        issues.append(f"size x{rel:.2f} of CAD")
                r['status'] = 'MISPLACED' if (far or (moved and not resized)) else 'WRONG_SIZE'
                r['reason'] = '; '.join(issues)
                self.found[k] = m
                if 'fit' in m:
                    self.part_fit[v] = m['fit']
        self.masks = masks
        self.results = res
        return res


# ---------------------------------------------------------------- visualisation
def short(name, n=22):
    """Shorten in the middle so the distinguishing end (e.g. '..BRep_1.021') stays visible."""
    if len(name) <= n:
        return name
    tail = (n - 2) // 2
    return name[:n - 2 - tail] + '..' + name[-tail:]


def _poly(img, pts_full, s, col, th, closed=True, halo=True):
    """Draw a full-resolution contour on the working-scale image with sub-pixel precision."""
    p = np.round(pts_full * s * 16).astype(np.int32).reshape(-1, 1, 2)
    if halo:
        cv2.polylines(img, [p], closed, (255, 255, 255), th + 3, cv2.LINE_AA, shift=4)
    cv2.polylines(img, [p], closed, col, th, cv2.LINE_AA, shift=4)


def _dashed(img, pts, col, th=1, dash=6):
    p = pts.reshape(-1, 2)
    for i in range(0, len(p) - 1, 2 * dash):
        seg = p[i:i + dash + 1].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [seg], False, col, th, cv2.LINE_AA)


def draw_report(ins, title=''):
    res = ins.results
    s = ins.s
    fits = getattr(ins, 'part_fit', {})
    R = ins.real.copy()
    C = ins.cad.copy()
    # CAD view: CAD footprints coloured by status
    ov = C.copy()
    for v, pm in ins.masks.items():
        if not res[v].get('big'):
            ov[pm > 0] = COL[res[v]['status']]
    cv2.addWeighted(ov, 0.45, C, 0.55, 0, C)
    for v, pm in ins.masks.items():
        cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(C, cnts, -1, COL[res[v]['status']], 2 if not res[v].get('big') else 1, cv2.LINE_AA)
    # real view: measured parts are drawn with the CAD outline FITTED onto the photo (exact boundary);
    # unmeasured parts with their CAD footprint
    ov = R.copy()
    for v, pm in ins.masks.items():
        r = res[v]
        if r.get('big'):
            continue
        col = COL[r['status']]
        if v in fits and r['status'] == 'PRESENT':
            cv2.fillPoly(ov, [np.round(fits[v]['outer'] * s).astype(np.int32)], col)
        else:
            ov[pm > 0] = col          # absent: where it should be; misplaced/resized: expected (CAD) place
    cv2.addWeighted(ov, 0.40, R, 0.60, 0, R)
    drawn = set()
    for v, pm in ins.masks.items():
        r = res[v]
        col = COL[r['status']]
        if r.get('big'):
            cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(R, cnts, -1, col, 1, cv2.LINE_AA)
        elif v in fits and r['status'] == 'PRESENT':
            # outer boundary of the fitted assembly (bolt-head rotation is arbitrary, so the inner
            # hexagon of the CAD is not drawn on the photo)
            if id(fits[v]) not in drawn:
                _poly(R, fits[v]['outer'], s, col, 2, halo=False)
                drawn.add(id(fits[v]))
        else:
            cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if r['status'] in ('MISPLACED', 'WRONG_SIZE'):
                for cn in cnts:
                    _dashed(R, cn, (255, 255, 255), 2)          # expected (CAD) position, dashed
            else:
                cv2.drawContours(R, cnts, -1, col, 2, cv2.LINE_AA)
    # misplaced / resized: exact fitted outline where the part really is + arrow + dimensions
    for k, m in getattr(ins, 'found', {}).items():
        st = next(res[v]['status'] for v in m['ids'] if res[v]['status'] in ('MISPLACED', 'WRONG_SIZE'))
        col = COL[st]
        if 'fit' in m:
            fr = m['fit']
            _poly(R, fr['outer'], s, col, 3)
            c_cad = fr['c'] * s
            c_found = (fr['c'] + np.array([fr['dx'], fr['dy']])) * s
            dia_f, dia_c = m['diam_real_px'], m['diam_cad_px']
            if np.hypot(*(c_found - c_cad)) > 4:
                cv2.arrowedLine(R, tuple(np.round(c_cad).astype(int)), tuple(np.round(c_found).astype(int)),
                                (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.2)
            v0 = m['ids'][0]
            r0 = res[v0]
            lines = [st.replace('_', ' ')]
            if st == 'MISPLACED':
                lines.append(f"offset {r0['shift_px'][0]:+.0f},{r0['shift_px'][1]:+.0f} px")
            lines.append(f"dia {r0.get('diameter_found_px', dia_f):.0f} px (CAD {r0.get('diameter_cad_px', dia_c):.0f})")
            tx = int(c_found[0] + 0.55 * dia_f * s)
            ty = int(c_found[1] - 0.3 * dia_f * s)
            for i, t in enumerate(lines):
                p = (tx, ty + 20 * i)
                cv2.putText(R, t, p, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(R, t, p, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.drawContours(R, [m['contour']], -1, (255, 255, 255), 6)
            cv2.drawContours(R, [m['contour']], -1, col, 3)
    # numeric labels
    order = sorted([v for v in ins.masks if not res[v].get('big')])
    for v in order:
        x, y, w, h = cv2.boundingRect(ins.masks[v])
        for img in (R, C):
            p = (x + w + 3, y + 12)
            cv2.putText(img, str(v), p, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, str(v), p, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # crop both views to the object region for readability
    allm = np.zeros_like(ins.mask, np.uint8)
    for pm in ins.masks.values():
        allm |= pm
    x, y, w, h = cv2.boundingRect(allm)
    m = int(0.08 * max(w, h))
    H, W = allm.shape
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    R, C = R[y0:y1, x0:x1], C[y0:y1, x0:x1]
    th = 900
    f = th / R.shape[0]
    R = cv2.resize(R, None, fx=f, fy=f)
    C = cv2.resize(C, None, fx=f, fy=f)
    C = _header(C, 'CAD render', 'what the part layout should be')
    R = _header(R, 'Real image', 'what the camera actually sees')
    P = draw_panel(ins, title, allm, th)
    ph = P.shape[0]
    if ph > th:   # pad the image views so all columns have the same height
        pad = lambda im: np.vstack([im, np.full((ph - th, im.shape[1], 3), 255, np.uint8)])
        C, R = pad(C), pad(R)
    return np.hstack([C, np.full((ph, 6, 3), 255, np.uint8), R, P])


# ---------------------------------------------------------------- report side panel
_FONT_FILES = {False: ['segoeui.ttf', 'arial.ttf', 'DejaVuSans.ttf', 'Helvetica.ttc'],
               True: ['segoeuib.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf', 'Helvetica.ttc']}
_font_cache = {}


def _font(size, bold=False):
    key = (size, bold)
    if key not in _font_cache:
        f = None
        for name in _FONT_FILES[bold]:
            for d in ('', 'C:/Windows/Fonts/', '/usr/share/fonts/truetype/dejavu/', '/System/Library/Fonts/'):
                try:
                    f = ImageFont.truetype(d + name, size)
                    break
                except OSError:
                    continue
            if f:
                break
        _font_cache[key] = f or ImageFont.load_default(size=size)
    return _font_cache[key]


def _rgb(bgr):
    return tuple(int(c) for c in bgr[::-1])


def _tint(bgr, a):
    """Status colour mixed with white (a = colour share), as RGB."""
    return tuple(int(255 - a * (255 - c)) for c in bgr[::-1])


def _wrap(d, text, font, width):
    words, lines, line = text.split(' '), [], ''
    for w in words:
        t = (line + ' ' + w).strip()
        if d.textlength(t, font=font) <= width or not line:
            line = t
        else:
            lines.append(line); line = w
    if line:
        lines.append(line)
    return lines


def _header(img, title, sub):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, pil.width, 44], fill=(30, 33, 38))
    d.text((14, 8), title, font=_font(22, True), fill=(255, 255, 255))
    d.text((14 + d.textlength(title, font=_font(22, True)) + 12, 14), sub, font=_font(16), fill=(170, 175, 185))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


STATUS_WORD = {'ABSENT': 'MISSING', 'MISPLACED': 'MOVED', 'WRONG_SIZE': 'WRONG SIZE', 'PRESENT': 'OK'}


def _friendly(name):
    n = name.lower()
    if 'washer' in n:
        return 'washer'
    if 'bolt' in n:
        return 'bolt'
    if 'nut' in n:
        return 'hex nut' if 'hex' in n else 'nut'
    return part_type(name).replace('_', ' ').strip() or name


def _where(pm, box):
    """Plain-language position of a part inside the object (top-left, centre, ...)."""
    ys, xs = np.nonzero(pm)
    x, y, w, h = box
    fx, fy = (xs.mean() - x) / max(w, 1), (ys.mean() - y) / max(h, 1)
    col = 'left' if fx < 1 / 3 else 'right' if fx > 2 / 3 else ''
    row = 'top' if fy < 1 / 3 else 'bottom' if fy > 2 / 3 else ''
    return (f'{row}-{col}' if row and col else row or col or 'centre')


def _direction(dx, dy):
    tot = np.hypot(dx, dy)
    parts = []
    if abs(dx) >= 0.15 * tot:
        parts.append(f"{abs(dx):.0f} px {'right' if dx > 0 else 'left'}")
    if abs(dy) >= 0.15 * tot:
        parts.append(f"{abs(dy):.0f} px {'down' if dy > 0 else 'up'}")
    return ' and '.join(parts)


def draw_panel(ins, title, allm, min_h, pw=760):
    res = ins.results
    small = np.zeros_like(allm)          # positions are described relative to the spread of the small parts
    for v, pm in ins.masks.items():
        if not res[v].get('big'):
            small |= pm
    box = cv2.boundingRect(small if small.any() else allm)
    vis = [r for r in res.values() if r['status'] != 'NOT_VISIBLE']
    nv = sorted([r for r in res.values() if r['status'] == 'NOT_VISIBLE'], key=lambda r: r['stencil'])
    ok = sorted([r for r in vis if r['status'] == 'PRESENT'], key=lambda r: r['stencil'])
    bad = [r for r in vis if r['status'] != 'PRESENT']
    cnt = {k: sum(1 for r in vis if r['status'] == k) for k in ('ABSENT', 'MISPLACED', 'WRONG_SIZE')}
    # one card per problem: parts of the same assembly with the same verdict are reported together
    groups = {}
    for r in sorted(bad, key=lambda r: r['stencil']):
        ids = tuple(v for v in r.get('cluster', [r['stencil']]) if res[v]['status'] == r['status'])
        groups.setdefault((r['status'], ids), []).append(r)

    pil = Image.new('RGB', (pw, 4000), (250, 250, 252))
    d = ImageDraw.Draw(pil)
    X, Wd = 24, pw - 48
    y = 18
    d.text((X, y), 'INSPECTION REPORT', font=_font(14, True), fill=(120, 125, 135))
    d.text((X + 150, y), title, font=_font(14), fill=(120, 125, 135))
    y += 30

    # 1. verdict banner
    n_prob = len(groups)
    if n_prob:
        bc, head = COL['ABSENT'], f"FAIL  -  {n_prob} problem{'s' if n_prob > 1 else ''} found"
    else:
        bc, head = COL['PRESENT'], 'PASS  -  all visible parts correct'
    d.rounded_rectangle([X, y, X + Wd, y + 92], 12, fill=_rgb(bc))
    d.text((X + 20, y + 12), head, font=_font(30, True), fill=(255, 255, 255))
    bits = [f'{len(ok)} of {len(vis)} visible parts OK']
    bits += [f"{n} part{'s' if n > 1 else ''} {STATUS_WORD[k].lower()}" for k, n in cnt.items() if n]
    d.text((X + 20, y + 56), '   |   '.join(bits), font=_font(18), fill=(255, 255, 255))
    y += 112

    # 2. problem cards
    if groups:
        d.text((X, y), 'WHAT IS WRONG', font=_font(15, True), fill=(60, 64, 72))
        y += 26
        for (st, ids), rows in groups.items():
            col = COL[st]
            union = np.zeros_like(allm)
            for v in ids:
                union |= ins.masks[v]
            what = ' + '.join(dict.fromkeys(_friendly(res[v]['name']) for v in ids))
            where = _where(union, box)
            r0 = res[ids[0]]
            lines = []
            if st == 'ABSENT':
                lines.append('Not found at the place the CAD shows it.')
                lines.append('Red area on both images = where it should be.')
            elif st == 'MISPLACED':
                dx, dy = r0['shift_px']
                lines.append(f'Found {_direction(dx, dy)} from its CAD position.')
                lines.append(f"Shift = {100 * r0['shift_rel']:.0f}% of the part's size (allowed: {100 * LOC_TOL:.0f}%).")
                lines.append('Image: dashed white = expected place, solid orange = actual place.')
            else:
                rel = r0['scale']
                word = 'larger' if rel > 1 else 'smaller'
                if 'diameter_found_px' in r0:
                    lines.append(f"Diameter {r0['diameter_found_px']:.0f} px, CAD expects {r0['diameter_cad_px']:.0f} px.")
                lines.append(f'{rel:.2f} x the CAD size: {abs(rel - 1) * 100:.0f}% {word} '
                             f'(allowed: +/-{(SIZE_TOL - 1) * 100:.0f}%).')
                lines.append('Image: dashed white = expected size, solid purple = actual size.')
            names = 'Parts:  ' + '   '.join(f"#{v} {short(res[v]['name'], 26)}" for v in ids)
            body = [ln for t in lines for ln in _wrap(d, t, _font(17), Wd - 40)]
            name_l = _wrap(d, names, _font(14), Wd - 40)
            hgt = 74 + 24 * len(body) + 19 * len(name_l)
            d.rounded_rectangle([X, y, X + Wd, y + hgt], 10, fill=_tint(col, 0.13))
            d.rounded_rectangle([X, y, X + 9, y + hgt], 4, fill=_rgb(col))
            tag = STATUS_WORD[st]
            tw = d.textlength(tag, font=_font(15, True))
            d.rounded_rectangle([X + 24, y + 14, X + 24 + tw + 18, y + 40], 6, fill=_rgb(col))
            d.text((X + 33, y + 17), tag, font=_font(15, True), fill=(255, 255, 255))
            d.text((X + 24 + tw + 32, y + 12), f'{what.capitalize()}  -  {where}', font=_font(21, True),
                   fill=(25, 28, 34))
            yy = y + 52
            for ln in body:
                d.text((X + 24, yy), ln, font=_font(17), fill=(45, 48, 55)); yy += 24
            yy += 4
            for ln in name_l:
                d.text((X + 24, yy), ln, font=_font(14), fill=(110, 115, 125)); yy += 19
            y += hgt + 12
        y += 6

    # 3. how to read the images
    d.text((X, y), 'HOW TO READ THE IMAGES', font=_font(15, True), fill=(60, 64, 72))
    y += 28
    keys = [('fill', COL['PRESENT'], 'Green = part is there and correct'),
            ('fill', COL['ABSENT'], 'Red = part missing (shaded where it should be)'),
            ('dash', None, 'Dashed white = where the CAD expects the part'),
            ('line', COL['MISPLACED'], 'Orange outline + arrow = part found moved'),
            ('line', COL['WRONG_SIZE'], 'Purple outline = part found at wrong size'),
            ('fill', COL['NOT_VISIBLE'], 'Grey = hidden in this view, not checked')]
    seen = {r['status'] for r in res.values()}
    need = [True, 'ABSENT' in seen, bool(seen & {'MISPLACED', 'WRONG_SIZE'}), 'MISPLACED' in seen,
            'WRONG_SIZE' in seen, 'NOT_VISIBLE' in seen]
    for (kind, c, txt), show in zip(keys, need):
        if not show:
            continue
        if kind == 'fill':
            d.rounded_rectangle([X, y + 1, X + 34, y + 21], 4, fill=_tint(c, 0.45), outline=_rgb(c), width=3)
        elif kind == 'line':
            d.rounded_rectangle([X, y + 1, X + 34, y + 21], 4, fill=(60, 64, 72))
            d.ellipse([X + 7, y + 3, X + 27, y + 19], outline=_rgb(c), width=3)
        else:
            d.rounded_rectangle([X, y + 1, X + 34, y + 21], 4, fill=(60, 64, 72))
            for a in range(0, 360, 40):
                d.arc([X + 7, y + 3, X + 27, y + 19], a, a + 22, fill=(255, 255, 255), width=2)
        d.text((X + 46, y), txt, font=_font(17), fill=(45, 48, 55))
        y += 28
    d.text((X, y + 2), 'Numbers on the images = part number in the lists here.', font=_font(15),
           fill=(110, 115, 125))
    y += 38

    # 4. correct parts, two columns
    d.text((X, y), f'CORRECT PARTS ({len(ok)})', font=_font(15, True), fill=(60, 64, 72))
    y += 26
    half = (len(ok) + 1) // 2
    for i, r in enumerate(ok):
        cx, cy = X + (i // half) * (Wd // 2), y + (i % half) * 24
        d.ellipse([cx, cy + 5, cx + 12, cy + 17], fill=_rgb(COL['PRESENT']))
        d.text((cx + 20, cy), f"#{r['stencil']}", font=_font(16, True), fill=(45, 48, 55))
        d.text((cx + 56, cy), short(r['name'], 28), font=_font(16), fill=(45, 48, 55))
    y += 24 * half + 18

    # 5. not checkable
    if nv:
        d.text((X, y), f'NOT CHECKABLE ({len(nv)})', font=_font(15, True), fill=(120, 125, 135))
        y += 24
        expl = 'Listed in the JSON but hidden behind other parts in this camera view, so they cannot be verified:'
        for ln in _wrap(d, expl, _font(15), Wd):
            d.text((X, y), ln, font=_font(15), fill=(120, 125, 135)); y += 20
        txt = ',  '.join(f"#{r['stencil']} {short(r['name'], 22)}" for r in nv)
        for ln in _wrap(d, txt, _font(14), Wd):
            d.text((X, y), ln, font=_font(14), fill=(150, 155, 165)); y += 19
    ph = max(min_h, y + 20)
    return cv2.cvtColor(np.array(pil.crop((0, 0, pw, ph))), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- CLI
def inspect(real_p, cad_p, mask_p, json_p, out_dir, name=None, verbose=True):
    """Run the full inspection and write <name>_report.png / .json. Returns {stencil: result}."""
    real, cad, mask, parts = load_inputs(real_p, cad_p, mask_p, json_p)
    ins = Inspector(real, cad, mask, parts)
    res = ins.run()
    name = name or os.path.splitext(os.path.basename(real_p))[0]
    os.makedirs(out_dir, exist_ok=True)
    img = draw_report(ins, title=name)
    ok, buf = cv2.imencode('.png', img)
    if not ok:
        raise RuntimeError('could not encode the report image')
    buf.tofile(os.path.join(out_dir, f'{name}_report.png'))
    gdx, gdy, gsc = ins.global_offset
    with open(os.path.join(out_dir, f'{name}_report.json'), 'w', encoding='utf-8') as f:
        json.dump({'image': os.path.basename(real_p), 'global_offset_px': [round(gdx, 1), round(gdy, 1)], 'global_scale': gsc,
                   'parts': sorted(res.values(), key=lambda r: r['stencil'])}, f, indent=2)
    if verbose:
        print_summary(name, res, ins.global_offset)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--real', required=True, help='photo of the physical part')
    ap.add_argument('--cad', required=True, help='CAD render from the same viewpoint')
    ap.add_argument('--mask', required=True, help='stencil mask rendered from the CAD')
    ap.add_argument('--json', required=True, help='part names <-> stencil/pixel values')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--name', default=None, help='name for output files')
    a = ap.parse_args()
    try:
        inspect(a.real, a.cad, a.mask, a.json, a.out, a.name)
    except InputError as e:
        raise SystemExit(f'error: {e}')


def print_summary(name, res, global_offset):
    gdx, gdy, gsc = global_offset
    print(f'\n=== {name}   (global CAD->photo offset {gdx:+.0f},{gdy:+.0f} px, scale {gsc:.2f})')
    for r in sorted(res.values(), key=lambda r: r['stencil']):
        extra = ''
        if 'structure' in r:
            extra = f"struct={r['structure']:.2f}"
            if 'sibling_ratio' in r: extra += f" sib={r['sibling_ratio']:.2f}"
            if 'shift_rel' in r: extra += f" shift={r['shift_rel']:.2f} scale={r['scale']:.2f}"
        if r['status'] != 'NOT_VISIBLE':
            print(f"  {r['stencil']:>2}  {short(r['name'], 30):30s} {r['status']:11s} {extra}")
    nv = [r['name'] for r in res.values() if r['status'] == 'NOT_VISIBLE']
    print(f'  not visible in CAD view ({len(nv)}): ' + ', '.join(nv))


if __name__ == '__main__':
    main()
