"""Bước 12: khung ghép của bạn (8.webp) -> từng mảnh = 1 homography tới khung mở rộng (SIFT + RANSAC lần lượt); ô của 7.png -> khung mở rộng.
Ra: out/composite_map.json, out/composite_check.png"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import cv2, json, numpy as np
from gridcells import extract_cells
D = r'C:\Users\Admin\AppData\Local\Temp\claude\24c0c953a799a558\3406746a-f1de-4002-ad6b-e7ef802bea59\images'
comp = cv2.imread(D + r'\8.webp'); grid = cv2.imread(D + r'\7.png', cv2.IMREAD_UNCHANGED); exp = cv2.imread('out/expanded_clean.png'); print('ghép', comp.shape, 'mở rộng', exp.shape)
s = cv2.SIFT_create(12000); kc, dc = s.detectAndCompute(cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY), None); ke, de = s.detectAndCompute(cv2.cvtColor(exp, cv2.COLOR_BGR2GRAY), None)
mm = [x for x, y in cv2.BFMatcher().knnMatch(dc, de, k=2) if x.distance < .8 * y.distance]
pc = np.float32([kc[x.queryIdx].pt for x in mm]); pe = np.float32([ke[x.trainIdx].pt for x in mm]); print('khớp', len(mm))
rem = np.ones(len(mm), bool); Hs, P, lab = [], [], []
while rem.sum() >= 12 and len(Hs) < 16:                      # mỗi vòng bóc 1 mảnh (nhóm điểm cùng 1 phép biến đổi)
    H, inl = cv2.findHomography(pc[rem], pe[rem], cv2.RANSAC, 3.0)
    if H is None or inl.sum() < 12: break
    idx = np.nonzero(rem)[0][inl.ravel() > 0]; Hs.append(H); P.append(pc[idx]); lab += [len(Hs) - 1] * len(idx); rem[idx] = False
P = np.vstack(P); lab = np.array(lab); print('số mảnh', len(Hs), 'điểm mỗi mảnh', np.bincount(lab).tolist())
def piece_of(pts):                                            # mảnh gần nhất theo điểm khớp
    d = np.linalg.norm(P[None] - np.float32(pts)[:, None], axis=2); return lab[d.argmin(1)]
cells = extract_cells(grid); out = []
for c in cells:
    p = np.float32(c['poly']); k = int(piece_of(p.mean(0, keepdims=True))[0])
    out.append(dict(band=c['band'], row=c['row'], col=c['col'], piece=k, poly=cv2.perspectiveTransform(p.reshape(1, -1, 2), Hs[k])[0].tolist(), poly_comp=p.tolist()))
# bản đồ nhãn mảnh trên khung ghép (1/4 độ phân giải) để dựng lại khung ghép từ ảnh bất kỳ
h, w = comp.shape[:2]; gy, gx = np.mgrid[0:h:4, 0:w:4]; lm = piece_of(np.c_[gx.ravel(), gy.ravel()]).reshape(gy.shape)
json.dump(dict(H=[H.tolist() for H in Hs], label=lm.tolist(), comp_size=[w, h], cells=out), open('out/composite_map.json', 'w'))
# kiểm tra: dựng lại khung ghép từ khung mở rộng, so với 8.webp; vẽ ô lên khung mở rộng
lmu = cv2.resize(lm.astype(np.uint8), (lm.shape[1] * 4, lm.shape[0] * 4), interpolation=cv2.INTER_NEAREST)[:h, :w]; rec = np.zeros_like(comp)
for k, H in enumerate(Hs): rec[lmu == k] = cv2.warpPerspective(exp, H, (w, h), flags=cv2.WARP_INVERSE_MAP)[lmu == k]
valid = comp.max(2) > 10; print(f'sai khác dựng lại vs 8.webp: {np.abs(rec.astype(int) - comp.astype(int))[valid].mean():.1f}/255')
v = exp.copy()
for c in out: cv2.polylines(v, [np.int32(c['poly'])], True, (0, 255, 255), 1)
cv2.imwrite('out/composite_check.png', np.hstack([cv2.resize(rec, (exp.shape[1] * h // exp.shape[0] if False else w, h)), comp])); cv2.imwrite('out/composite_cells_on_expanded.png', v); print('ô', len(out))
