import itertools, warnings, traceback
import numpy as np, pandas as pd, xarray as xr
warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
print(xr.__version__)
issues = []
def report(tag, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape or not np.allclose(a, b, equal_nan=True, rtol=1e-7, atol=1e-9):
        issues.append(tag); print("MISMATCH", tag); print("  a", np.round(a.ravel()[:12], 4)); print("  b", np.round(b.ravel()[:12], 4))
data = rng.normal(size=11); data[[2, 3, 7]] = np.nan
da = xr.DataArray(data, dims="t")
backends = {"numpy": dict(use_bottleneck=False, use_numbagg=False), "bn": dict(use_bottleneck=True, use_numbagg=False), "nb": dict(use_bottleneck=False, use_numbagg=True)}
for w, center, mp, func in itertools.product([1, 2, 3, 4], [False, True], [None, 1, 2], ["sum", "mean", "std", "var", "min", "max", "count", "median", "argmin", "argmax", "prod"]):
    if mp is not None and mp > w: continue
    res = {}
    for name, opts in backends.items():
        for chunk in [False, True]:
            try:
                with xr.set_options(**opts):
                    x = da.chunk(3) if chunk else da
                    r = getattr(x.rolling(t=w, center=center, min_periods=mp), func)()
                    res[(name, chunk)] = np.asarray(r.compute())
            except Exception as e:
                res[(name, chunk)] = repr(e)[:80]
    ref = res[("numpy", False)]
    for k, v in res.items():
        if isinstance(v, str) or isinstance(ref, str):
            if isinstance(v, str) != isinstance(ref, str): issues.append(("err", w, center, mp, func, k)); print("ERRDIFF", w, center, mp, func, k, v if isinstance(v, str) else ref)
            continue
        report((w, center, mp, func, k), v, ref)
    if func in ("sum", "mean", "std", "var", "min", "max", "count", "median") and not isinstance(ref, str):
        p = getattr(pd.Series(data).rolling(w, center=center, min_periods=mp), func)()
        report(("pandas", w, center, mp, func), ref, p.values)
# weighted vs numpy
w = xr.DataArray(rng.uniform(0, 2, 11), dims="t")
for f in ["sum", "mean", "var", "std"]:
    try: print("weighted", f, float(getattr(da.weighted(w), f)()))
    except Exception: traceback.print_exc()
print("TOTAL", len(issues))
