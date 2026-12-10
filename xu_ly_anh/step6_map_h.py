"""Bước 6: bố cục 1 trong khung bạn đã chỉnh phối cảnh (H từ bước 5) -> ảnh nền, vạch ô, lưới 0/1/2. Ra: out/l1h_*.png, out/l1h_map.json"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import cv2, json, collections, numpy as np
CELL = 8; H = np.load('out/H_l1.npy'); W, Ht = 426, 451
d = json.load(open('train/_annotations.coco.json')); by = collections.defaultdict(list)
for a in d['annotations']: by[a['image_id']].append(a)
fn = {im['id']: im['file_name'] for im in d['images']}
sig = lambda A: frozenset((int(a['bbox'][0] + a['bbox'][2] / 2) // 20, int(a['bbox'][1] + a['bbox'][3] / 2) // 20) for a in A)
rid = max(by, key=lambda i: len(by[i])); ref = sig(by[rid])
slots = []
for a in by[rid]:
    x, y, w, h = a['bbox']; p = cv2.perspectiveTransform(np.float32([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]), H)[0]
    x0, y0 = p.min(0); x1, y1 = p.max(0)
    if x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= Ht: slots.append([x0, y0, x1, y1])   # chỉ giữ ô nằm trọn trong khung
S = np.array(slots); cy = (S[:, 1] + S[:, 3]) / 2; ordr = np.argsort(cy); rows, cur = [], [ordr[0]]
for i in ordr[1:]:
    if cy[i] - cy[cur[-1]] > 25: rows.append(cur); cur = []
    cur.append(i)
rows.append(cur)
out = []
for r, idx in enumerate(rows):
    for k, i in enumerate(sorted(idx, key=lambda i: S[i, 0])): out.append(dict(id=f'R{r}-{k}', row=r, box=[round(float(v), 1) for v in S[i]]))
print(f'ô trong khung: {len(out)}/100, {len(rows)} hàng:', [len(r) for r in rows])
fr = [cv2.warpPerspective(cv2.imread(f"train/{fn[i]}"), H, (W, Ht)) for i in list(by)[::50] if len(sig(by[i]) & ref) / len(sig(by[i]) | ref) > .5][:40]
bg = np.median(fr, 0).astype(np.uint8)
gh, gw = Ht // CELL + 1, W // CELL + 1; g = np.zeros((gh, gw), np.uint8)
hsv = cv2.cvtColor(cv2.resize(bg, (gw, gh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
g[(hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 50)] = 1
for s in out:
    x0, y0, x1, y1 = s['box']; g[int(y0 // CELL):int(y1 // CELL) + 1, int(x0 // CELL):int(x1 // CELL) + 1] = 2
n, lab = cv2.connectedComponents((g == 0).astype(np.uint8), connectivity=4); big = np.argmax(np.bincount(lab[lab > 0]))
near = cv2.dilate((lab == big).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
print('ô đỗ chạm đường chính:', sum(bool(near[int(s['box'][1] // CELL):int(s['box'][3] // CELL) + 1, int(s['box'][0] // CELL):int(s['box'][2] // CELL) + 1].any()) for s in out), '/', len(out))
ov = bg.copy()
for s in out:
    x0, y0, x1, y1 = map(int, s['box']); cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 255, 255), 1)
vis = np.zeros((gh, gw, 3), np.uint8); vis[g == 0] = (200, 200, 200); vis[g == 1] = (0, 120, 0); vis[g == 2] = (0, 0, 255)
cv2.imwrite('out/l1h_aligned.png', bg); cv2.imwrite('out/l1h_lines.png', ov); cv2.imwrite('out/l1h_grid.png', cv2.resize(vis, (gw * CELL, gh * CELL), interpolation=cv2.INTER_NEAREST))
json.dump(dict(homography=H.tolist(), size=[W, Ht], cell=CELL, grid=g.tolist(), slots=out), open('out/l1h_map.json', 'w'))
