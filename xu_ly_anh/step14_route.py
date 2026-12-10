"""Bước 14: mạng lối đi theo bản vẽ 9.png (cổng, hướng đi) + Dijkstra từ cổng tới ô TRỐNG gần nhất theo quãng đường đi.
9.png là sơ đồ riêng (lưới bị nén so với 7.png) nên dựng theo CẤU TRÚC: 4 lối ngang nằm ở khe giữa các dải (2 chiều), đường phải và đường trái đi lên,
đường dưới đi sang trái, cổng ở góc dưới phải. Ô nối vào lối nó hướng ra: hàng r của dải b -> lối b+r.
shortcut: lối ngang 2 chiều và vị trí lối = giữa khe, chưa đo thực tế. Dùng: python step14_route.py [ảnh1 ...]   Ra: out/route.png, out/route_net.png"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import cv2, json, heapq, collections, numpy as np
from step13_demo import classify, draw, cells, pcomp
PL, PT, PR, PB = 60, 40, 60, 80                                              # đệm quanh khung ghép để chứa đường hai bên và cổng
P = [np.float32(c['poly_comp']) for c in cells]; tops, bots = collections.defaultdict(dict), collections.defaultdict(dict)
for c, p in zip(cells, P):                                                   # mép trên (hàng 0) và mép dưới (hàng cuối) của từng cột trong dải
    k = (c['band'], c['col'])
    if c['row'] == 0: tops[c['band']][c['col']] = (p[0] + p[1]) / 2
    bots[c['band']][c['col']] = max(bots[c['band']].get(c['col'], (p[2] + p[3]) / 2), (p[2] + p[3]) / 2, key=lambda q: q[1])
def curve(d):
    a = np.array(sorted(d.values(), key=lambda q: q[0])); return lambda x: float(np.interp(x, a[:, 0], a[:, 1]))
yt = {b: curve(tops[b]) for b in tops}; yb = {b: curve(bots[b]) for b in bots}; NB = len(yt)
ly = lambda i, x: yt[0](x) - 28 if i == 0 else (yb[i - 1](x) + yt[i](x)) / 2         # lối i: trên dải 0 / khe giữa dải i-1 và i
yd = lambda x: yb[NB - 1](x) + 28                                              # đường dưới: dưới dải cuối
xs = np.concatenate([p[:, 0] for p in P]); XL, XR = xs.min() - 30, xs.max() + 30
pos, adj = {'G': np.array([XR, yd(XR)]), 'BL': np.array([XL, yd(XL)])}, collections.defaultdict(list)
def edge(a, b, both=False):
    w = float(np.linalg.norm(pos[a] - pos[b])); adj[a].append((b, w)); both and adj[b].append((a, w))
for i in range(NB): pos[('Lf', i)] = np.array([XL, ly(i, XL)]); pos[('R', i)] = np.array([XR, ly(i, XR)])
lane_nodes = [[(XL, ('Lf', i)), (XR, ('R', i))] for i in range(NB)]
for k, (c, p) in enumerate(zip(cells, P)):
    i = min(c['band'] + c['row'], NB - 1); mid = (p[0] + p[1]) / 2 if c['row'] == 0 else (p[2] + p[3]) / 2    # cạnh quay ra lối
    x = float(np.clip(mid[0], XL, XR)); pos[('A', k)] = np.array([x, ly(i, x)]); lane_nodes[i].append((x, ('A', k)))
    pos[('S', k)] = p.mean(0); edge(('A', k), ('S', k))                         # lối -> ô (một chiều: chỉ đi vào ô)
for i in range(NB):
    ch = [n for _, n in sorted(lane_nodes[i], key=lambda t: t[0])]
    for a, b in zip(ch, ch[1:]): edge(a, b, both=True)                          # lối ngang 2 chiều
up = lambda s: [('R' if s == 'R' else 'Lf', i) for i in range(NB - 1, -1, -1)]
edge('G', 'BL')                                                                 # đường dưới: cổng -> trái
for a, b in zip(['G'] + up('R'), up('R')): edge(a, b)                           # đường phải: đi lên
for a, b in zip(['BL'] + up('L'), up('L')): edge(a, b)                          # đường trái: đi lên
def route(free):                                                                 # free: chỉ số ô trống -> (ô, quãng đường, đường đi)
    dist, prev, q, cnt = {'G': 0.}, {}, [(0., 0, 'G')], 0
    while q:
        d, _, u = heapq.heappop(q)
        if d > dist.get(u, 1e18): continue
        for v, w in adj[u]:
            if d + w < dist.get(v, 1e18): dist[v] = d + w; prev[v] = u; cnt += 1; heapq.heappush(q, (d + w, cnt, v))
    best = min((k for k in free if ('S', k) in dist), key=lambda k: dist[('S', k)], default=None)
    if best is None: return None
    path, u = [], ('S', best)
    while u != 'G': path.append(pos[u]); u = prev[u]
    return best, dist[('S', best)], np.vstack([pos['G']] + path[::-1])
off = np.array([PL, PT]); pad = lambda im: cv2.copyMakeBorder(im, PT, PB, PL, PR, cv2.BORDER_CONSTANT, value=(255, 255, 255)); P2 = lambda a: (np.asarray(a) + off).astype(np.int32)
def show(frame_img):
    e, res = classify(frame_img); o = pad(draw(e, res)); r = route({k for k, v in enumerate(res) if v is False})
    for a, bs in adj.items():                                                    # mạng lối đi (mờ)
        for b, _ in bs:
            if a[0] != 'A' and b[0] != 'S': cv2.line(o, tuple(P2(pos[a])), tuple(P2(pos[b])), (200, 150, 0), 1)
    if r:
        k, d, p = r; cv2.polylines(o, [P2(p)], False, (255, 120, 0), 3); cv2.polylines(o, [P2(pcomp[k])], True, (255, 255, 0), 3)
        c = cells[k]; cv2.putText(o, f"cho gan nhat: dai{c['band']}-hang{c['row']}-cot{c['col']} ({d:.0f}px)", (6, 40), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
    cv2.circle(o, tuple(P2(pos['G'])), 9, (255, 0, 255), -1); return o, r
if __name__ == '__main__':
    D = r'C:\Users\Admin\AppData\Local\Temp\claude\24c0c953a799a558\3406746a-f1de-4002-ad6b-e7ef802bea59\images'
    net = pad(cv2.imread(D + r'\8.webp'))                                        # kiểm tra mạng: mũi tên = hướng đi 1 chiều
    for a, bs in adj.items():
        for b, _ in bs:
            if b[0] == 'S': continue
            one = a not in [x for x, _ in adj[b]]; f = cv2.arrowedLine if one else cv2.line
            f(net, tuple(P2(pos[a])), tuple(P2(pos[b])), (255, 120, 0) if one else (0, 200, 255), 2) if not one else cv2.arrowedLine(net, tuple(P2(pos[a])), tuple(P2(pos[b])), (255, 0, 255), 2, tipLength=.03)
    cv2.circle(net, tuple(P2(pos['G'])), 9, (0, 0, 255), -1); cv2.imwrite('out/route_net.png', net)
    d0 = json.load(open('train/_annotations.coco.json')); by0 = collections.defaultdict(list)
    for a in d0['annotations']: by0[a['image_id']].append(a)
    sig = lambda A: frozenset((int(a['bbox'][0] + a['bbox'][2] / 2) // 20, int(a['bbox'][1] + a['bbox'][3] / 2) // 20) for a in A); rs = sig(by0[max(by0, key=lambda i: len(by0[i]))])
    dt = json.load(open('test/_annotations.coco.json')); byt = collections.defaultdict(list)
    for a in dt['annotations']: byt[a['image_id']].append(a)
    ins = sys.argv[1:] or [D + r'\2.jpg']; ps = []
    for im in dt['images'][::8]:
        if len(ps) >= 2 or not byt[im['id']] or len(sig(byt[im['id']]) & rs) / len(sig(byt[im['id']]) | rs) < .5: continue
        ps.append(f"test/{im['file_name']}")
    out = []
    for p in ins + ps:
        o, r = show(cv2.imread(p)); out.append(o); print(p[-30:], '->', None if r is None else (cells[r[0]]['band'], cells[r[0]]['row'], cells[r[0]]['col'], round(r[1])))
    cv2.imwrite('out/route.png', cv2.resize(np.hstack(out), None, fx=.55, fy=.55, interpolation=cv2.INTER_AREA))
