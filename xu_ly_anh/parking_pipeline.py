"""Xử lý ảnh bãi đỗ (bố cục 1): ảnh gốc 640x640 -> ảnh đã căn -> trạng thái từng ô -> mạng lối đi (2 chiều). KHÔNG tìm đường.
Dùng:   python parking_pipeline.py anh.jpg [thu_muc_ra]        (mặc định out/result)
Ra:     aligned.png  ảnh đã chỉnh phối cảnh + khung ghép (sạch), có đệm để chứa đường hai bên và cổng
        overlay.png  như trên, tô ô đỏ = có xe / xanh = trống / không tô = ngoài ảnh, kèm lối đi và cổng
        result.json  slots (id, đa giác, tâm, trạng thái, nút gắn lối), nodes (toạ độ), edges (a, b, w, kind, oneway), gate
Toạ độ trong JSON cùng hệ với aligned.png / overlay.png.
Dùng như thư viện:  from parking_pipeline import process;  result, aligned, overlay = process(cv2.imread(path))
Cần các file trong out/: H_l1.npy, H2_expanded.npy, composite_map.json, l1h_map.json (do các bước trước tạo).
shortcut: trạng thái ô = so màu với nền đất (~92% trên nhãn PKLot), chỉ đúng cho bố cục 1; lối ngang đặt giữa khe các dải, chưa đo thực tế."""
import sys, os, json, collections
import cv2, numpy as np
from step13_demo import classify, draw, cells, Hc, cw, ch
from step14_route import adj, pos, pad, P2, PL, PT, PR, PB, P, NB

TWO_WAY = True        # True: mọi lối đi 2 chiều (theo yêu cầu). False: giữ hướng bạn vẽ (đường phải/trái đi lên, đường dưới sang trái)
STATE = {True: 'occupied', False: 'empty', None: 'unknown'}
name = lambda n: n if isinstance(n, str) else ''.join(map(str, n))        # ('A', 12) -> 'A12'
ROAD = lambda n: isinstance(n, str) or n[0] in ('R', 'Lf')


def edges():
    out, seen = [], set()
    for a, bs in list(adj.items()):
        for b, w in bs:
            back = a in [x for x, _ in adj.get(b, [])]
            if back or TWO_WAY:
                key = frozenset((name(a), name(b)))
                if key in seen: continue
                seen.add(key)
            kind = 'access' if 'S' in (a[0], b[0]) else ('road' if ROAD(a) and ROAD(b) else 'lane')
            out.append(dict(a=name(a), b=name(b), w=round(w, 1), kind=kind, oneway=not (back or TWO_WAY)))
    return out


def process(img):
    e, res = classify(img)
    aligned = pad(cv2.warpPerspective(e, Hc, (cw, ch), flags=cv2.WARP_INVERSE_MAP))
    overlay = pad(draw(e, res))
    E = edges()
    for d in E:                                                           # lối đi lên overlay (vàng = 2 chiều)
        if d['kind'] != 'access':
            cv2.line(overlay, tuple(P2(pos_of(d['a']))), tuple(P2(pos_of(d['b']))), (0, 220, 255) if not d['oneway'] else (255, 0, 255), 2)
    cv2.circle(overlay, tuple(P2(pos['G'])), 9, (255, 0, 255), -1)
    slots = []
    for k, (c, r) in enumerate(zip(cells, res)):
        att = ('A', k)
        slots.append(dict(id=f"b{c['band']}r{c['row']}c{c['col']}", band=c['band'], row=c['row'], col=c['col'], state=STATE[r],
                          poly=(P[k] + [PL, PT]).round(1).tolist(), center=(P[k].mean(0) + [PL, PT]).round(1).tolist(), attach=name(att)))
    nodes = {name(n): (p + [PL, PT]).round(1).tolist() for n, p in pos.items()}
    return dict(frame_size=[aligned.shape[1], aligned.shape[0]], pad=[PL, PT, PR, PB], two_way=TWO_WAY, gate='G', slots=slots, nodes=nodes, edges=E), aligned, overlay


def pos_of(n):
    return pos[n] if n in pos else pos[next(k for k in pos if name(k) == n)]


# ---- Ma trận cho thuật toán tìm đường: mỗi phần tử = 1 ô vuông CELL x CELL px của aligned.png (hàng = y/CELL, cột = x/CELL) ----
CELL = 8
LEGEND = {0: 'chặn (không đi được)', 1: 'lối đi', 2: 'ô đỗ TRỐNG (đích)', 3: 'ô đỗ có xe', 4: 'ô ngoài ảnh (không rõ)'}
VAL = {'empty': 2, 'occupied': 3, 'unknown': 4}


def base_matrix(result):
    """Lối đi + đường nối vào ô (cố định cho mọi ảnh). Lối dày 2 ô; mọi cạnh coi là đi được 2 chiều (ma trận không lưu hướng)."""
    W, H = result['frame_size']; M = np.zeros((H // CELL + 1, W // CELL + 1), np.uint8); pt = lambda xy: tuple(int(round(v / CELL)) for v in xy)
    for d in result['edges']: cv2.line(M, pt(result['nodes'][d['a']]), pt(result['nodes'][d['b']]), 1, 2)
    return M


def to_matrix(result, base=None):
    """Ma trận int8 (H/CELL, W/CELL) theo LEGEND. Ô đỗ vẽ sau cùng nên đè lên lối đi."""
    M = (base_matrix(result) if base is None else base).copy()
    for s in result['slots']: cv2.fillPoly(M, [np.round(np.array(s['poly']) / CELL).astype(np.int32)], VAL[s['state']])
    return M.astype(np.int8)


def gate_cell(result):
    x, y = result['nodes']['G']; return [int(round(y / CELL)), int(round(x / CELL))]       # [hàng, cột] điểm xuất phát


# ---- Ma trận THEO KHUNG BẠN VẼ: 1 ô lưới = 1 ô đỗ; hàng/cột theo đúng dải, hàng, cột của lưới; lối ngang và 2 đường dọc là ô giá trị 1 ----
def grid_matrix(result):
    """Trả về (M, slot_cells, gate). Hàng: lối 0, các hàng ô của dải 0, lối 1, ... , lối cuối. Cột 0 và cột cuối = đường trái/phải.
    Dải lệch nhau bao nhiêu cột thì giữ nguyên độ lệch đó (đo theo vị trí tâm ô). Ô lưới không có ô đỗ = 0 (chặn)."""
    S = result['slots']; nb = 1 + max(s['band'] for s in S)
    nrows = [1 + max(s['row'] for s in S if s['band'] == b) for b in range(nb)]; ncols = [1 + max(s['col'] for s in S if s['band'] == b) for b in range(nb)]
    cx = lambda s: s['center'][0]; xs = collections.defaultdict(list)
    for s in S: xs[(s['band'], s['row'])].append((s['col'], cx(s)))
    pitch = float(np.median([np.median(np.diff([x for _, x in sorted(v)])) for v in xs.values()])); x0 = min(cx(s) for s in S)
    off = [round((min(cx(s) for s in S if s['band'] == b) - x0) / pitch) for b in range(nb)]
    row_of, r = {}, 1
    for b in range(nb):
        for k in range(nrows[b]): row_of[(b, k)] = r; r += 1
        r += 1                                                                    # lối dưới dải b
    C = max(off[b] + ncols[b] for b in range(nb)); M = np.zeros((r, C + 2), np.int8)
    M[:, 0] = M[:, -1] = 1
    for lane in [0] + [row_of[(b, nrows[b] - 1)] + 1 for b in range(nb)]: M[lane, :] = 1
    cells = {}
    for s in S: rr, cc = row_of[(s['band'], s['row'])], 1 + off[s['band']] + s['col']; M[rr, cc] = VAL[s['state']]; cells[s['id']] = [rr, cc]
    return M, cells, [r - 1, C + 1]                                              # cổng: góc dưới phải (chỗ lối dưới gặp đường phải)


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    img = cv2.imread(sys.argv[1]); assert img is not None, f'không đọc được ảnh {sys.argv[1]}'
    assert img.shape[:2] == (640, 640), f'ảnh phải 640x640 (PKLot), nhận {img.shape[:2]}'
    o = sys.argv[2] if len(sys.argv) > 2 else 'out/result'; os.makedirs(o, exist_ok=True)
    result, aligned, overlay = process(img)
    cv2.imwrite(f'{o}/aligned.png', aligned); cv2.imwrite(f'{o}/overlay.png', overlay)
    json.dump(result, open(f'{o}/result.json', 'w', encoding='utf-8'), ensure_ascii=False)
    M = to_matrix(result); np.save(f'{o}/matrix.npy', M); np.savetxt(f'{o}/matrix.csv', M, fmt='%d', delimiter=',')
    json.dump(dict(cell=CELL, legend=LEGEND, gate_cell=gate_cell(result), shape=list(M.shape), slots=[dict(id=s['id'], state=s['state'], cell=[int(round(s['center'][1] / CELL)), int(round(s['center'][0] / CELL))]) for s in result['slots']]), open(f'{o}/matrix_info.json', 'w', encoding='utf-8'), ensure_ascii=False)
    G, gcells, ggate = grid_matrix(result); np.savetxt(f'{o}/grid.csv', G, fmt='%d', delimiter=',')
    json.dump(dict(legend=LEGEND, gate_cell=ggate, shape=list(G.shape), slots=[dict(id=k, state=next(x['state'] for x in result['slots'] if x['id'] == k), cell=v) for k, v in gcells.items()]), open(f'{o}/grid_info.json', 'w', encoding='utf-8'), ensure_ascii=False)
    assert all(any(0 <= r + dr < G.shape[0] and 0 <= c + dc < G.shape[1] and G[r + dr, c + dc] == 1 for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))) for r, c in gcells.values()), 'có ô đỗ không kề lối đi'
    # tự kiểm: từ cổng đi qua ô lối đi (4 hướng) chạm được mọi ô đỗ không bị chặn
    lane = M == 1; _, lab = cv2.connectedComponents(lane.astype(np.uint8), connectivity=4); gl = lab[tuple(gate_cell(result))]
    near = cv2.dilate((lab == gl).astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
    miss = [s['id'] for s in result['slots'] if not (near & (M == VAL[s['state']]) & (cv2.fillPoly(np.zeros(M.shape, np.uint8), [np.round(np.array(s['poly']) / CELL).astype(np.int32)], 1) > 0)).any()]
    print('ô đỗ KHÔNG chạm được lối đi từ cổng trong ma trận:', len(miss), miss[:5])
    n = {s: sum(x['state'] == s for x in result['slots']) for s in ('occupied', 'empty', 'unknown')}
    assert sum(n.values()) == len(result['slots']) and {d['a'] for d in result['edges']} | {d['b'] for d in result['edges']} <= set(result['nodes'])
    print(f"đã lưu {o}/aligned.png, overlay.png, result.json | ô: {len(result['slots'])} {n} | nút: {len(result['nodes'])} cạnh: {len(result['edges'])}")
