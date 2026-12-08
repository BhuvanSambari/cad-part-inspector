"""
Builds synthetic test images for Problem 2 from the complete real photo:
  synth_shifted.png : top-left bolt + washer moved (wrong location)
  synth_scaled.png  : centre bolt + washer enlarged (wrong dimension)
  synth_missing.png : bottom-right bolt + washer removed
The original spot is inpainted, the part is pasted back with a feathered edge.
"""
import argparse, os
import cv2
import numpy as np


def cluster_mask(mask, ids, grow=18):
    m = np.zeros(mask.shape, np.uint8)
    for v in ids:                       # keep only the main component(s) of each part (drop stencil specks)
        pm = (mask == v).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(pm)
        big = st[1:, cv2.CC_STAT_AREA].max()
        m |= np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.2 * big]).astype(np.uint8)
    return cv2.dilate(m, np.ones((2 * grow + 1,) * 2, np.uint8))


def remove(img, m):
    x, y, w, h = cv2.boundingRect(m)
    p = 60
    x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(img.shape[1], x + w + p), min(img.shape[0], y + h + p)
    out = img.copy()
    out[y0:y1, x0:x1] = cv2.inpaint(img[y0:y1, x0:x1], m[y0:y1, x0:x1] * 255, 12, cv2.INPAINT_TELEA)
    return out


def paste(dst, src, m, dx=0, dy=0, scale=1.0):
    x, y, w, h = cv2.boundingRect(m)
    patch = src[y:y + h, x:x + w]
    pm = m[y:y + h, x:x + w].astype(np.float32)
    if scale != 1.0:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        pm = cv2.resize(pm, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(cv2.erode(pm, np.ones((9, 9), np.uint8)), (0, 0), 4)[..., None]
    ph, pw = patch.shape[:2]
    cx, cy = x + w / 2 + dx, y + h / 2 + dy
    X0, Y0 = int(cx - pw / 2), int(cy - ph / 2)
    roi = dst[Y0:Y0 + ph, X0:X0 + pw].astype(np.float32)
    dst[Y0:Y0 + ph, X0:X0 + pw] = (alpha * patch + (1 - alpha) * roi).astype(np.uint8)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real', required=True)
    ap.add_argument('--mask', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    real = cv2.imread(a.real, cv2.IMREAD_COLOR)
    mask = cv2.imread(a.mask, cv2.IMREAD_COLOR)[..., 2]
    os.makedirs(a.out, exist_ok=True)

    centre = cluster_mask(mask, [23, 9])      # centre bolt head + its washer
    bright = cluster_mask(mask, [22, 8])      # bottom-right bolt head + washer

    tleft = cluster_mask(mask, [25, 7])       # top-left bolt head + washer
    img = remove(real, tleft)
    img = paste(img, real, tleft, dx=220, dy=140)
    cv2.imwrite(os.path.join(a.out, 'synth_shifted.png'), img)

    img = remove(real, centre)
    img = paste(img, real, centre, scale=1.4)
    cv2.imwrite(os.path.join(a.out, 'synth_scaled.png'), img)

    img = remove(real, bright)
    cv2.imwrite(os.path.join(a.out, 'synth_missing.png'), img)
    print('synthetic test images written to', a.out)


if __name__ == '__main__':
    main()
