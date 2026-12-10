"""Tách ô từ ảnh lưới kẻ tay (PNG nền trong suốt): đường dọc/ngang -> ô theo từng dải."""
import cv2, numpy as np

def extract_cells(g6):
    Hh_, Ww_ = g6.shape[:2]
    ink = (g6[..., 3] > 128).astype(np.uint8)      # nền trong suốt: nét kẻ = alpha
    def lines(mask, minlen):                                       # giữ nét dài theo 1 hướng; mỗi thành phần liên thông = 1 đường kẻ
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            if max(st[i, 2], st[i, 3]) < minlen: continue
            ys, xs = np.nonzero(lab == i); vx, vy, x0, y0 = cv2.fitLine(np.c_[xs, ys].astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
            out.append(dict(l=(np.array([x0, y0]), np.array([vx, vy])), y0=ys.min(), y1=ys.max(), x0=xs.min(), x1=xs.max()))
        return out
    hm = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 25), np.uint8))                    # nét ngang
    vm = cv2.morphologyEx(ink & ~cv2.dilate(hm, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))   # nét còn lại = dọc, nối chỗ bị đường ngang cắt
    hs = lines(hm, 250); vs = lines(vm, 40); print('đường ngang', len(hs), 'dọc', len(vs))
    yat = lambda l, x: l[0][1] + (x - l[0][0]) * l[1][1] / l[1][0]      # y của đường ngang tại x
    xat = lambda l, y: l[0][0] + (y - l[0][1]) * l[1][0] / l[1][1]      # x của đường dọc tại y
    cxm = Ww_ / 2
    vs.sort(key=lambda v: (v['y0'] + v['y1']) / 2); groups, cur = [], [vs[0]]                      # dải = nhóm đường dọc cùng khoảng y
    for v in vs[1:]:
        if (v['y0'] + v['y1']) / 2 - (cur[-1]['y0'] + cur[-1]['y1']) / 2 > 40: groups.append(cur); cur = []
        cur.append(v)
    groups.append(cur); bands = []
    for g_ in groups:
        lo, hi = min(v['y0'] for v in g_), max(v['y1'] for v in g_)
        hb = [h for h in hs if lo - 15 <= (h['y0'] + h['y1']) / 2 <= hi + 15]
        bands.append((hb, g_, hi)); print('dải: y', lo, hi, '| ngang', len(hb), '| dọc', len(g_))
    bottom = (np.array([0., Hh_ - 1.]), np.array([1., 0.]))             # dải cuối chỉ có 1 đường ngang: kéo xuống đáy ảnh
    def inter(a, b):
        t = np.linalg.solve(np.array([a[1], -b[1]]).T, b[0] - a[0]); return a[0] + t[0] * a[1]
    cells = []
    for k, (hb, gv, hi) in enumerate(bands):
        ym = np.mean([(h['y0'] + h['y1']) / 2 for h in hb]); vl = []                                                                                   # gộp đường dọc bị đứt thành nhiều mảnh: cách nhau < 10px = cùng 1 đường
        for v in sorted(gv, key=lambda v: xat(v['l'], ym)):
            if vl and xat(v['l'], ym) - xat(vl[-1]['l'], ym) < 10:
                if v['y1'] - v['y0'] > vl[-1]['y1'] - vl[-1]['y0']: vl[-1] = v
            else: vl.append(v)
        vd, vl = vl, [v['l'] for v in vl]
        for c in range(len(vl) - 1):
            xc = (xat(vl[c], ym) + xat(vl[c + 1], ym)) / 2
            lo_c, hi_c = min(vd[c]['y0'], vd[c + 1]['y0']), max(vd[c]['y1'], vd[c + 1]['y1'])                  # khoảng dọc của chính cột này
            cand = sorted((h['l'] for h in hb if h['x0'] - 12 <= xc <= h['x1'] + 12 and lo_c - 12 <= yat(h['l'], xc) <= hi_c + 12), key=lambda l: yat(l, xc))   # đường ngang phủ cột này
            if len(cand) == 1: cand.append((np.array([0., float(hi)]), np.array([1., 0.])))                      # dải cuối: kéo xuống đáy
            for r in range(len(cand) - 1):
                cells.append(dict(band=k, row=r, col=c, poly=[inter(cand[r], vl[c]), inter(cand[r], vl[c + 1]), inter(cand[r + 1], vl[c + 1]), inter(cand[r + 1], vl[c])]))
        print(f'dải {k}: {len(hb)} đường ngang, {len(vl)-1} cột')
    return cells
