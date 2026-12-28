import warnings, numpy as np, scipy
from scipy.spatial import distance as D
print("scipy", scipy.__version__)
u = np.array([1 + 2j, 3 - 1j, -2 + 0.5j]); v = np.array([0.5 - 1j, 2 + 2j, 1 + 0j]); w = np.array([1.0, 2.0, 0.5])
for name in ["minkowski", "euclidean", "sqeuclidean", "correlation", "cosine", "cityblock", "chebyshev", "braycurtis", "canberra"]:
    f = getattr(D, name)
    for args in [{}, {"w": w}]:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            try:
                r = f(u, v, **args)
                print(f"{name:12s} w={'y' if args else 'n'}: {np.asarray(r).dtype} {r!r} warns={[str(x.category.__name__) for x in ws]}")
            except Exception as e:
                print(f"{name:12s} w={'y' if args else 'n'}: {type(e).__name__}: {e}")
# float32 + float64 weights
u32 = np.array([1, 2, 3], np.float32); v32 = np.array([2, 0, 1], np.float32)
for name in ["cityblock", "braycurtis", "canberra", "minkowski", "chebyshev"]:
    f = getattr(D, name)
    print(f"{name:12s} f32: {np.asarray(f(u32, v32)).dtype} with w f64: {np.asarray(f(u32, v32, w=w)).dtype} w f32: {np.asarray(f(u32, v32, w=w.astype(np.float32))).dtype}")
