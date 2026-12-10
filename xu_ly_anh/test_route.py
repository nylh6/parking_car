"""Kiểm tra nhanh mạng lối đi: mọi ô tới được từ cổng; đường 1 chiều không đi ngược; ô trống duy nhất thì chọn đúng ô đó."""
import numpy as np
from step14_route import route, adj, cells, pos
r = route(set(range(len(cells)))); assert r is not None
assert all(route({k}) is not None for k in range(len(cells))), 'có ô không tới được từ cổng'
for a, b in [('G', 'BL'), ('G', ('R', 3)), ('BL', ('Lf', 3)), (('R', 3), ('R', 2)), (('Lf', 3), ('Lf', 2))]:
    assert b in [x for x, _ in adj[a]] and a not in [x for x, _ in adj[b]], f'{a}->{b} phải một chiều'
k = 7; assert route({k})[0] == k
print('OK: tất cả', len(cells), 'ô tới được từ cổng; các đường một chiều đúng hướng')
