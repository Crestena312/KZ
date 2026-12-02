import numpy as np
from main import geometry, voss_contour, sedt, hough_lines, largest_component

m = np.zeros((12, 15), bool)
m[3:8, 4:11] = True
stats, _ = geometry(m)
assert stats['area_px'] == 35
assert stats['centroid_xy'] == [7., 5.]
assert len(voss_contour(m)) == 24
rng = np.random.default_rng(42)
for _ in range(30):
    m = rng.random((9, 11)) > .5
    _, actual = sedt(m)
    p = np.pad(m, 1)
    background = np.column_stack(np.nonzero(~p))
    expected = np.zeros(m.shape)
    for y, x in np.ndindex(m.shape):
        expected[y, x] = np.min(np.sum((background-[y+1, x+1])**2, axis=1))
    assert np.array_equal(actual, expected)
    region, _ = largest_component(m)
    contour = voss_contour(region)
    assert np.allclose(np.linalg.norm(np.roll(contour, -1, axis=0)-contour, axis=1), 1)
for shape in (np.ones((1, 1), bool), np.ones((1, 8), bool), np.ones((8, 1), bool), np.ones((8, 9), bool)):
    assert len(voss_contour(shape)) == 2*sum(shape.shape)
e = np.zeros((50, 70), bool)
e[20, 5:65] = True
_, lines = hough_lines(e, 50, 1)
r, t, votes = lines[0]
assert r == 20 and np.isclose(t, np.pi/2) and votes == 60
print('PASS: area, centroid, perimeter, thin/border shapes, randomized SEDT, Hough peak')
