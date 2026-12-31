import warnings, traceback, itertools
import numpy as np, pandas as pd, xarray as xr
warnings.simplefilter("ignore")
rng = np.random.default_rng(1)
def chk(tag, a, b, tol=1e-7):
    try:
        a = np.asarray(a, float); b = np.asarray(b, float)
        ok = a.shape == b.shape and np.allclose(a, b, equal_nan=True, rtol=tol, atol=1e-9)
    except Exception as e:
        ok = False; a = b = repr(e)
    if not ok: print("MISMATCH", tag, "\n  xr", np.round(a, 5) if not isinstance(a, str) else a, "\n  ref", np.round(b, 5) if not isinstance(b, str) else b)
def run(tag, f):
    try: f()
    except Exception as e: print("ERROR", tag, repr(e)[:200])
t = pd.date_range("2000-01-01", periods=40, freq="6h")
v = rng.normal(size=40); v[[3, 4, 17]] = np.nan
da = xr.DataArray(v, dims="time", coords={"time": t}); s = pd.Series(v, index=t)
for func in ["mean", "sum", "min", "max", "median", "std", "var", "count", "first", "last", "prod"]:
    for freq in ["1D", "2D", "12h", "W"]:
        def f(func=func, freq=freq):
            x = getattr(da.resample(time=freq), func)()
            y = getattr(s.resample(freq), func)()
            if func in ("std", "var"): x = getattr(da.resample(time=freq), func)(ddof=1)
            chk(("resample", func, freq), x.values, y.values)
        run(("resample", func, freq), f)
    for chunk in [False, True]:
        def g(func=func, chunk=chunk):
            x = da.chunk(7) if chunk else da
            if func in ("first", "last"): return
            r = getattr(x.coarsen(time=4, boundary="trim"), func)()
            ref = getattr(pd.Series(v[:40]).groupby(np.arange(40) // 4), func)() if func not in ("std","var") else getattr(pd.Series(v).groupby(np.arange(40)//4), func)(ddof=0)
            chk(("coarsen", func, chunk), r.values, ref.values)
        run(("coarsen", func, chunk), g)
# groupby quantile vs pandas
lab = xr.DataArray(rng.integers(0, 4, 40), dims="time")
da2 = da.assign_coords(lab=lab)
for q in [0.1, 0.5, 0.9]:
    run(("gbq", q), lambda q=q: chk(("groupby-quantile", q), da2.groupby("lab").quantile(q).values, s.groupby(lab.values).quantile(q).values))
for func in ["cumsum", "cumprod"]:
    run(("gbcum", func), lambda func=func: chk(("groupby-cum", func), getattr(da2.groupby("lab"), func)().values, getattr(s.groupby(lab.values), func)(skipna=True).values))
# interp vs scipy / numpy
x = np.linspace(0, 10, 11); y = x**2
a = xr.DataArray(y, dims="x", coords={"x": x})
new = np.array([-1, 0.5, 3.3, 9.9, 10, 11])
run("interp-lin", lambda: chk("interp linear", a.interp(x=new).values, np.where((new>=0)&(new<=10), np.interp(new, x, y), np.nan)))
run("interp-desc", lambda: chk("interp descending coord", a.isel(x=slice(None,None,-1)).interp(x=new).values, np.where((new>=0)&(new<=10), np.interp(new, x, y), np.nan)))
run("interpna", lambda: chk("interpolate_na", xr.DataArray([1, np.nan, np.nan, 4.0], dims="x", coords={"x":[0,1,3,4]}).interpolate_na("x").values, [1, 2, 3, 4]))
run("interpna-desc", lambda: chk("interpolate_na descending", xr.DataArray([4, np.nan, np.nan, 1.0], dims="x", coords={"x":[4,3,1,0]}).interpolate_na("x").values, [4, 3, 2, 1]))
run("ffill-limit", lambda: chk("ffill limit", xr.DataArray([1, np.nan, np.nan, np.nan, 5.0], dims="x").ffill("x", limit=2).values, pd.Series([1, np.nan, np.nan, np.nan, 5.0]).ffill(limit=2).values))
run("bfill-limit-dask", lambda: chk("bfill limit dask", xr.DataArray([1, np.nan, np.nan, np.nan, 5.0], dims="x").chunk(2).bfill("x", limit=2).values, pd.Series([1, np.nan, np.nan, np.nan, 5.0]).bfill(limit=2).values))
run("ffill-limit-dask", lambda: chk("ffill limit dask", xr.DataArray([1, np.nan, np.nan, np.nan, 5.0, np.nan, np.nan], dims="x").chunk(2).ffill("x", limit=2).values, pd.Series([1, np.nan, np.nan, np.nan, 5.0, np.nan, np.nan]).ffill(limit=2).values))
# diff / differentiate / integrate
run("diff", lambda: chk("diff n=2", a.diff("x", n=2).values, np.diff(y, n=2)))
xn = np.array([0, 1, 3, 6.0]); yn = xn**3
b = xr.DataArray(yn, dims="x", coords={"x": xn})
run("integ", lambda: chk("integrate", b.integrate("x"), np.trapezoid(yn, xn)))
run("cumint", lambda: chk("cumulative_integrate", b.cumulative_integrate("x").values, __import__("scipy.integrate", fromlist=["x"]).cumulative_trapezoid(yn, xn, initial=0)))
run("diffr", lambda: chk("differentiate", b.differentiate("x").values, np.gradient(yn, xn, edge_order=1)))
run("diffr2", lambda: chk("differentiate edge2", b.differentiate("x", edge_order=2).values, np.gradient(yn, xn, edge_order=2)))
# polyfit
run("polyfit", lambda: chk("polyfit", a.polyfit("x", 2).polyfit_coefficients.values, np.polyfit(x, y, 2)))
xd = np.array([0, 1, 2, 3, 4.0]); yd = np.array([1, np.nan, 5, 7, 9.0])
run("polyfit-nan", lambda: chk("polyfit nan skipna", xr.DataArray(yd, dims="x", coords={"x": xd}).polyfit("x", 1, skipna=True).polyfit_coefficients.values, np.polyfit(xd[~np.isnan(yd)], yd[~np.isnan(yd)], 1)))
run("polyfit-w", lambda: chk("polyfit weights", a.polyfit("x", 1, w=np.arange(1, 12.)).polyfit_coefficients.values, np.polyfit(x, y, 1, w=np.arange(1, 12.))))
# idxmin with nan / all-nan
run("idxmax", lambda: chk("idxmax", da.idxmax().values.astype("int64"), np.int64(s.idxmax().value)))
# quantile methods vs numpy
for m in ["linear", "lower", "higher", "nearest", "midpoint", "hazen", "weibull", "median_unbiased"]:
    run(("q", m), lambda m=m: chk(("quantile", m), da.quantile([0.1, 0.5, 0.95], method=m).values, np.nanquantile(v, [0.1, 0.5, 0.95], method=m)))
# weighted quantile vs uniform weights
for m in ["linear", "hazen", "weibull", "median_unbiased", "interpolated_inverted_cdf", "inverted_cdf"]:
    run(("wq", m), lambda m=m: chk(("weighted quantile uniform", m), da.weighted(xr.ones_like(da)).quantile([0.1, 0.5, 0.95], method=m).values, np.nanquantile(v, [0.1, 0.5, 0.95], method=m)))
print("DONE")
