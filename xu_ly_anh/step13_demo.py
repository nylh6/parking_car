"""Bước 13 (demo): ảnh gốc 640x640 -> khung mở rộng (H2) -> ô của lưới mới (7.png) so màu với nền đất -> tô lên khung ghép của bạn (8.webp). Ra: out/demo2.png
Dùng: python step13_demo.py [ảnh1 ...]"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import cv2, json, collections, numpy as np
T1, T2 = 26, .55
H2 = np.load('out/H2_expanded.npy'); H0 = np.load('out/H_l1.npy'); cm = json.load(open('out/composite_map.json')); Hc = np.float64(cm['H'][0]); cw, ch = cm['comp_size']
cells = cm['cells']; EW, EH = 833, 825
pe = [np.float32(c['poly']) for c in cells]; pcomp = [np.int32(c['poly_comp']) for c in cells]
m = json.load(open('out/l1h_map.json')); g = np.array(m['grid']); C = m['cell']
lane = cv2.resize((g == 0).astype(np.uint8), (g.shape[1] * C, g.shape[0] * C), interpolation=cv2.INTER_NEAREST)[:451, :W if (W := 426) else 0]; lane[:136] = 0
lane = cv2.warpPerspective(np.ascontiguousarray(lane), H2 @ np.linalg.inv(H0), (EW, EH), flags=cv2.INTER_NEAREST).astype(bool)      # lối đi trong khung mở rộng
valid = cv2.warpPerspective(np.ones((640, 640), np.uint8), H2, (EW, EH)) > 0
masks = []
for p in pe:                                                    # 70% giữa ô, chỉ phần có ảnh thật
    k = np.zeros((EH, EW), np.uint8); cv2.fillPoly(k, [(p.mean(0) + (p - p.mean(0)) * .7).astype(np.int32)], 1); masks.append((k > 0))
def classify(img640):
    e = cv2.warpPerspective(img640, H2, (EW, EH)); lab = cv2.cvtColor(e, cv2.COLOR_BGR2LAB).astype(np.float32)
    far = np.linalg.norm(lab - np.median(lab[lane & valid], 0), axis=2) > T1
    return e, [None if (k & valid).sum() < .5 * k.sum() or not k.any() else bool(far[k & valid].mean() > T2) for k in masks]    # None = ô ngoài ảnh
def draw(e, res):
    comp = cv2.warpPerspective(e, Hc, (cw, ch), flags=cv2.WARP_INVERSE_MAP); o = comp.copy()
    for p, r in zip(pcomp, res):
        if r is not None: cv2.fillPoly(o, [p], (0, 0, 255) if r else (0, 200, 0))
    o = cv2.addWeighted(comp, .6, o, .4, 0)
    for p, r in zip(pcomp, res): cv2.polylines(o, [p], True, (0, 255, 255) if r is not None else (120, 120, 120), 1)
    cv2.putText(o, f'co xe {sum(r is True for r in res)}/{sum(r is not None for r in res)} o', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2); return o
if __name__ == '__main__':
    D = r'C:\Users\Admin\AppData\Local\Temp\claude\24c0c953a799a558\3406746a-f1de-4002-ad6b-e7ef802bea59\images'
    ins = sys.argv[1:] or [D + r'\2.jpg']
    d0 = json.load(open('train/_annotations.coco.json')); by0 = collections.defaultdict(list)
    for a in d0['annotations']: by0[a['image_id']].append(a)
    sig = lambda A: frozenset((int(a['bbox'][0] + a['bbox'][2] / 2) // 20, int(a['bbox'][1] + a['bbox'][3] / 2) // 20) for a in A); rs = sig(by0[max(by0, key=lambda i: len(by0[i]))])
    dt = json.load(open('test/_annotations.coco.json')); byt = collections.defaultdict(list)
    for a in dt['annotations']: byt[a['image_id']].append(a)
    ok = n = 0; shown = []
    for im in dt['images'][::8]:
        A = byt[im['id']]
        if not A or len(sig(A) & rs) / len(sig(A) | rs) < .5: continue
        e, res = classify(cv2.imread(f"test/{im['file_name']}"))
        if len(shown) < 2: shown.append(draw(e, res))
        for a in A:
            x, y, bw, bh = a['bbox']; c = cv2.perspectiveTransform(np.float32([[[x + bw / 2, y + bh / 2]]]), H2)[0, 0]
            for p, r in zip(pe, res):
                if r is not None and cv2.pointPolygonTest(p, tuple(map(float, c)), False) >= 0: ok += r == (a['category_id'] == 2); n += 1; break
    print(f'độ chính xác với nhãn PKLot (ô chứa tâm nhãn, test): {ok/n:.4f} trên {n} ô')
    panels = [draw(*classify(cv2.imread(p))) for p in ins] + shown
    cv2.imwrite('out/demo2.png', cv2.resize(np.hstack(panels), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)); print('đã lưu out/demo2.png')
