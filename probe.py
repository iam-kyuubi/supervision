"""Round 4: pyarrow numeric/aggregate/list kernels and polars strings vs Python."""
import math, random, re, statistics, warnings
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP, ROUND_HALF_DOWN, ROUND_FLOOR, ROUND_CEILING, ROUND_DOWN, ROUND_UP, localcontext
from collections import defaultdict, Counter
import numpy as np, pyarrow as pa, pyarrow.compute as pc
warnings.simplefilter("ignore")
R = random.Random(4)
hits = defaultdict(list)
def report(area, msg):
    if len(hits[area]) < 5: hits[area].append(msg)

MODES = {"half_to_even": ROUND_HALF_EVEN, "half_up": None, "half_down": None, "half_towards_zero": ROUND_HALF_DOWN,
         "half_towards_infinity": ROUND_HALF_UP, "down": ROUND_FLOOR, "up": ROUND_CEILING, "towards_zero": ROUND_DOWN, "towards_infinity": ROUND_UP}
def dround(d, nd, mode):
    q = Decimal(1).scaleb(-nd)
    if mode == "half_up":   # towards +inf on ties
        r = d.quantize(q, rounding=ROUND_HALF_UP if d >= 0 else ROUND_HALF_DOWN)
    elif mode == "half_down":
        r = d.quantize(q, rounding=ROUND_HALF_DOWN if d >= 0 else ROUND_HALF_UP)
    else:
        r = d.quantize(q, rounding=MODES[mode])
    return r

# ---- round on decimal128 (exact) ----
for _ in range(4000):
    scale = R.randint(0, 6); prec = R.randint(scale + 1, 20)
    v = Decimal(R.randint(-10 ** (prec - 1), 10 ** (prec - 1))).scaleb(-scale)
    nd = R.randint(-3, scale + 1); mode = R.choice(list(MODES))
    arr = pa.array([v], pa.decimal128(prec, scale))
    try:
        g = pc.round(arr, ndigits=nd, round_mode=mode).to_pylist()[0]
    except Exception as e:
        if "overflow" not in str(e).lower() and "precision" not in str(e).lower():
            report("pc.round(decimal).raised", f"{v} ({prec},{scale}) nd={nd} {mode}: {e}"[:250])
        continue
    with localcontext() as ctx:
        ctx.prec = 60
        e = dround(v, nd, mode)
    if g is None or Decimal(g) != e:
        report("pc.round(decimal)", f"{v} ({prec},{scale}) nd={nd} {mode} got {g} exp {e}")

# ---- round on float64 vs exact decimal of the float ----
for _ in range(6000):
    k = R.randint(-6, 6)
    v = R.choice([R.randint(-99999, 99999) / 10 ** R.randint(0, 4) + R.choice([0, 0.5, 0.05, 0.005]), R.uniform(-1e6, 1e6), (R.randint(-200, 200) + 0.5)])
    nd = R.randint(-3, 4); mode = R.choice(list(MODES))
    g = pc.round(pa.array([v]), ndigits=nd, round_mode=mode).to_pylist()[0]
    e = float(dround(Decimal(v), nd, mode)) if nd >= 0 else float(dround(Decimal(v), nd, mode))
    if not math.isclose(g, e, rel_tol=1e-12, abs_tol=1e-9):
        report("pc.round(float64)", f"{v!r} nd={nd} {mode} got {g!r} exp {e!r}")
    m = R.choice([0.5, 0.25, 2, 5, 10, 0.1, 3])
    try:
        g = pc.round_to_multiple(pa.array([v]), multiple=m, round_mode=mode).to_pylist()[0]
        ed = Decimal(v) / Decimal(m)
        e = float(dround(ed, 0, mode) * Decimal(m))
        if not math.isclose(g, e, rel_tol=1e-9, abs_tol=1e-9):
            report("pc.round_to_multiple(float64)", f"{v!r} m={m} {mode} got {g!r} exp {e!r}")
    except Exception as ex:
        report("pc.round_to_multiple.raised", str(ex)[:200])

# ---- integer arithmetic: checked vs unchecked, div/mod semantics ----
for t, lo, hi in [(pa.int8(), -128, 127), (pa.int16(), -2**15, 2**15 - 1), (pa.int32(), -2**31, 2**31 - 1), (pa.int64(), -2**63, 2**63 - 1), (pa.uint8(), 0, 255), (pa.uint32(), 0, 2**32 - 1)]:
    for _ in range(1500):
        a = R.choice([R.randint(lo, hi), lo, hi, 0, 1, -1 if lo < 0 else 1, R.randint(-5, 5) if lo < 0 else R.randint(0, 5)])
        b = R.choice([R.randint(lo, hi), lo, hi, 1, -1 if lo < 0 else 2, R.randint(-5, 5) if lo < 0 else R.randint(0, 5)])
        A = pa.array([a], t); B = pa.array([b], t)
        for name, f in [("add_checked", lambda: a + b), ("subtract_checked", lambda: a - b), ("multiply_checked", lambda: a * b),
                        ("divide_checked", lambda: None if b == 0 else int(a / b) if abs(a) < 2**52 else (abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1))]:
            try:
                g = getattr(pc, name)(A, B).to_pylist()[0]
                e = f()
                if e is None: report(f"pc.{name}.nozerror", f"{t} {a} {b} got {g}"); continue
                if not (lo <= e <= hi): report(f"pc.{name}.no_overflow_error", f"{t} {a},{b} got {g} exact {e}"); continue
                if g != e: report(f"pc.{name}", f"{t} {a},{b} got {g} exp {e}")
            except pa.ArrowInvalid as ex:
                e = f()
                if e is not None and lo <= e <= hi:
                    report(f"pc.{name}.spurious_error", f"{t} {a},{b} exact {e}: {ex}"[:200])
            except Exception as ex:
                report(f"pc.{name}.raised", f"{t} {a},{b} {type(ex).__name__} {ex}"[:200])
        for name, f in [("power_checked", lambda: a ** b if b >= 0 else None), ("negate_checked", lambda: -a), ("abs_checked", lambda: abs(a))]:
            try:
                args = (A, B) if name == "power_checked" else (A,)
                if name == "power_checked" and (abs(a) > 50 or b > 70): continue
                g = getattr(pc, name)(*args).to_pylist()[0]
                e = f()
                if e is None: continue
                if not (lo <= e <= hi): report(f"pc.{name}.no_overflow_error", f"{t} {a},{b} got {g} exact {e}"); continue
                if g != e: report(f"pc.{name}", f"{t} {a},{b} got {g} exp {e}")
            except pa.ArrowInvalid as ex:
                e = f()
                if e is not None and lo <= e <= hi: report(f"pc.{name}.spurious_error", f"{t} {a},{b} exact {e}: {ex}"[:200])
            except Exception as ex:
                report(f"pc.{name}.raised", f"{t} {a},{b} {ex}"[:200])

# ---- decimal arithmetic vs Python Decimal ----
for _ in range(4000):
    s1, s2 = R.randint(0, 5), R.randint(0, 5)
    p1, p2 = R.randint(s1 + 1, 18), R.randint(s2 + 1, 18)
    x = Decimal(R.randint(-10 ** (p1 - 1), 10 ** (p1 - 1))).scaleb(-s1)
    y = Decimal(R.randint(-10 ** (p2 - 1), 10 ** (p2 - 1))).scaleb(-s2)
    X = pa.array([x], pa.decimal128(p1, s1)); Y = pa.array([y], pa.decimal128(p2, s2))
    for name, f in [("add", x + y), ("subtract", x - y), ("multiply", x * y)]:
        try:
            g = getattr(pc, name)(X, Y).to_pylist()[0]
            if Decimal(g) != f: report(f"pc.{name}(decimal)", f"{x}({p1},{s1}) {y}({p2},{s2}) got {g} exp {f}")
        except Exception as ex:
            report(f"pc.{name}(decimal).raised", f"{x} {y} {ex}"[:200])
    if y != 0:
        try:
            g = pc.divide(X, Y)
            res = Decimal(g.to_pylist()[0]); sc = g.type.scale
            with localcontext() as ctx:
                ctx.prec = 80
                exact = x / y
            if abs(res - exact) > Decimal(1).scaleb(-sc):
                report("pc.divide(decimal)", f"{x}({p1},{s1}) / {y}({p2},{s2}) got {res} type {g.type} exact {exact:.12}")
        except Exception as ex:
            if "overflow" not in str(ex).lower(): report("pc.divide(decimal).raised", f"{x} {y} {ex}"[:200])
    for name, f in [("less", x < y), ("equal", x == y), ("greater_equal", x >= y)]:
        g = getattr(pc, name)(X, Y).to_pylist()[0]
        if g != f: report(f"pc.{name}(decimal)", f"{x}({p1},{s1}) {y}({p2},{s2}) got {g}")
    try:
        g = pc.cast(X, pa.float64()).to_pylist()[0]
        if g != float(x): report("pc.cast(decimal->float64)", f"{x}({p1},{s1}) got {g!r} exp {float(x)!r}")
    except Exception as ex:
        report("pc.cast(decimal->float64).raised", str(ex)[:200])
    try:
        ns = R.randint(0, 6); npr = R.randint(max(ns + 1, 1), 22)
        g = pc.cast(X, pa.decimal128(npr, ns), safe=True).to_pylist()[0]
        if Decimal(g) != x: report("pc.cast(decimal rescale)", f"{x}({p1},{s1})->({npr},{ns}) got {g}")
    except pa.ArrowInvalid:
        q = x.quantize(Decimal(1).scaleb(-ns)) if True else None
        if q == x and len(q.as_tuple().digits) <= npr and abs(q.as_tuple().exponent) <= ns:
            report("pc.cast(decimal rescale).spurious_error", f"{x}({p1},{s1})->({npr},{ns})")
    except Exception as ex:
        report("pc.cast(decimal rescale).raised", str(ex)[:200])

# ---- aggregations vs statistics/numpy ----
for _ in range(1500):
    n = R.randint(1, 30)
    data = [R.choice([R.randint(-20, 20), R.uniform(-100, 100), None, float("nan") if R.random() < 0.05 else 1.5]) for _ in range(n)]
    data = [float(v) if v is not None else None for v in data]
    arr = pa.array(data, pa.float64())
    clean = [v for v in data if v is not None]
    nonan = [v for v in clean if not math.isnan(v)]
    if not clean: continue
    q = R.choice([0, 0.1, 0.25, 0.5, 0.9, 1])
    for interp in ["linear", "lower", "higher", "nearest", "midpoint"]:
        try:
            g = pc.quantile(arr, q=q, interpolation=interp).to_pylist()
            if any(math.isnan(v) for v in clean):
                continue
            e = float(np.quantile(np.array(clean), q, method=interp))
            if not g or not math.isclose(g[0], e, rel_tol=1e-12, abs_tol=1e-12):
                report(f"pc.quantile({interp})", f"{clean} q={q} got {g} exp {e}")
        except Exception as ex:
            report("pc.quantile.raised", str(ex)[:200])
    if len(nonan) == len(clean) and len(clean) >= 2:
        for ddof in [0, 1]:
            g = pc.variance(arr, ddof=ddof).as_py(); e = statistics.pvariance(clean) if ddof == 0 else statistics.variance(clean)
            if not math.isclose(g, e, rel_tol=1e-9, abs_tol=1e-9): report(f"pc.variance(ddof={ddof})", f"{clean} got {g} exp {e}")
        g = pc.skew(arr).as_py() if hasattr(pc, "skew") else None
        if g is not None:
            m = statistics.fmean(clean); m2 = sum((v - m) ** 2 for v in clean) / len(clean); m3 = sum((v - m) ** 3 for v in clean) / len(clean)
            e = m3 / m2 ** 1.5 if m2 > 0 else float("nan")
            if not (math.isnan(e) and (g is None or math.isnan(g))) and not math.isclose(g, e, rel_tol=1e-7, abs_tol=1e-9):
                report("pc.skew", f"{clean} got {g} exp {e}")
    if len(nonan) == len(clean):
        k = R.randint(1, 3)
        g = pc.mode(arr, n=k).to_pylist()
        cnt = Counter(clean); exp = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        if [(d["mode"], d["count"]) for d in g] != exp: report("pc.mode", f"{clean} n={k} got {g} exp {exp}")
        g = pc.min_max(arr).as_py(); e = {"min": min(clean), "max": max(clean)}
        if g != e: report("pc.min_max", f"{clean} got {g}")
        g = pc.sum(arr).as_py(); e = math.fsum(clean)
        if not math.isclose(g, e, rel_tol=1e-12, abs_tol=1e-9): report("pc.sum", f"{clean} got {g} exp {e}")
        g = pc.product(arr).as_py(); e = math.prod(clean)
        if not math.isclose(g, e, rel_tol=1e-9, abs_tol=1e-9): report("pc.product", f"{clean} got {g} exp {e}")
        g = pc.index(arr, clean[0]).as_py()
        if g != data.index(clean[0]): report("pc.index", f"{data} value {clean[0]} got {g}")
    g = pc.count_distinct(arr, mode="only_valid").as_py()
    e = len(set(v for v in clean if not math.isnan(v))) + (1 if any(math.isnan(v) for v in clean) else 0)
    if g != e: report("pc.count_distinct", f"{data} got {g} exp {e}")
    for name, f in [("cumulative_sum", lambda xs: list(np.cumsum(xs))), ("cumulative_max", lambda xs: list(np.maximum.accumulate(xs))), ("cumulative_min", lambda xs: list(np.minimum.accumulate(xs))), ("cumulative_prod", lambda xs: list(np.cumprod(xs)))]:
        if len(nonan) != len(data): continue
        g = getattr(pc, name)(arr).to_pylist(); e = [float(v) for v in f(np.array(data))]
        if not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) for a, b in zip(g, e)): report(f"pc.{name}", f"{data} got {g} exp {e}")
    if len(nonan) == len(data) and data:
        g = pc.cumulative_mean(arr).to_pylist() if hasattr(pc, "cumulative_mean") else None
        if g is not None:
            e = [statistics.fmean(data[:i + 1]) for i in range(len(data))]
            if not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) for a, b in zip(g, e)): report("pc.cumulative_mean", f"{data} got {g}")
    # rank
    if len(nonan) == len(data) and data:
        for tie in ["min", "max", "first", "dense"]:
            g = pc.rank(arr, tiebreaker=tie).to_pylist()
            srt = sorted(set(data))
            if tie == "dense": e = [srt.index(v) + 1 for v in data]
            elif tie == "min": e = [sum(1 for w in data if w < v) + 1 for v in data]
            elif tie == "max": e = [sum(1 for w in data if w <= v) for v in data]
            else:
                order = sorted(range(len(data)), key=lambda i: (data[i], i)); e = [0] * len(data)
                for r_, i in enumerate(order): e[i] = r_ + 1
            if g != e: report(f"pc.rank({tie})", f"{data} got {g} exp {e}")

# ---- list kernels ----
for _ in range(2500):
    lists = [None if R.random() < 0.1 else [R.choice([None, R.randint(-3, 3)]) for _ in range(R.randint(0, 6))] for _ in range(4)]
    arr = pa.array(lists, pa.list_(pa.int64()))
    a = R.randint(0, 6); b = R.choice([None, R.randint(0, 7)]); st = R.randint(1, 3)
    try:
        g = pc.list_slice(arr, a, b, st).to_pylist()
        e = [None if l is None else l[a:b:st] for l in lists]
        if g != e: report("pc.list_slice", f"{lists} [{a}:{b}:{st}] got {g} exp {e}")
    except Exception as ex:
        report("pc.list_slice.raised", f"[{a}:{b}:{st}] {ex}"[:200])
    try:
        g = pc.list_slice(arr, a, b, st, return_fixed_size_list=True).to_pylist() if b is not None and b >= a else None
        if g is not None:
            e = [None if l is None else (l + [None] * max(0, b - len(l)))[a:b:st] for l in lists]
            if g != e: report("pc.list_slice(fixed)", f"{lists} [{a}:{b}:{st}] got {g} exp {e}")
    except Exception as ex:
        report("pc.list_slice(fixed).raised", f"[{a}:{b}:{st}] {ex}"[:200])
    idx = R.randint(0, 4)
    try:
        g = pc.list_element(arr, idx).to_pylist()
        e = [None if l is None else (l[idx] if idx < len(l) else "ERR") for l in lists]
        if "ERR" not in e and g != e: report("pc.list_element", f"{lists} {idx} got {g}")
    except pa.ArrowInvalid:
        if all(l is None or idx < len(l) for l in lists): report("pc.list_element.spurious", f"{lists} {idx}")
    g = pc.list_value_length(arr).to_pylist(); e = [None if l is None else len(l) for l in lists]
    if g != e: report("pc.list_value_length", f"{lists} got {g}")
    g = pc.list_flatten(arr).to_pylist(); e = [v for l in lists if l for v in l]
    if g != e: report("pc.list_flatten", f"{lists} got {g}")
    g = pc.list_parent_indices(arr).to_pylist(); e = [i for i, l in enumerate(lists) if l for _ in l]
    if g != e: report("pc.list_parent_indices", f"{lists} got {g}")
    vals = [R.choice([None, R.randint(-3, 3)]) for _ in range(6)]
    va = pa.array(vals, pa.int64()); vs = pa.array([R.choice([None, R.randint(-3, 3)]) for _ in range(3)], pa.int64())
    for skip in [False, True]:
        g = pc.is_in(va, value_set=vs, skip_nulls=skip).to_pylist()
        sset = vs.to_pylist()
        e = [(v in sset) if v is not None else ((None in sset) and not skip) for v in vals]
        if g != e: report(f"pc.is_in(skip={skip})", f"{vals} in {sset} got {g} exp {e}")
        g = pc.index_in(va, value_set=vs, skip_nulls=skip).to_pylist()
        e = [(sset.index(v) if v in sset and (v is not None or not skip) else None) for v in vals]
        if g != e: report(f"pc.index_in(skip={skip})", f"{vals} in {sset} got {g} exp {e}")

# ---- polars strings vs python ----
try:
    import polars as pl
    ALPH = ["a", "b", "B", " ", "é", "日", "🙂", "Σ", "-", "ab", "x", "\u0301"]
    for _ in range(600):
        strs = ["".join(R.choice(ALPH) for _ in range(R.randint(0, 6))) for _ in range(5)]
        s = pl.Series(strs)
        a = R.randint(-6, 6); L = R.choice([None, R.randint(0, 5)])
        pat = R.choice(["a", "é", "🙂", " ", "ab", "Σ", ""])
        rp = R.choice(["a*", "é|b", r"\s+", "x?", ".", r"\w+", "^", "$", ""])
        n = R.choice([1, 2, 3])
        def py_slice(x):
            if a >= 0: st = min(a, len(x))
            else: st = max(len(x) + a, 0)
            return x[st:] if L is None else x[st:st + L]
        checks = [
            ("slice", lambda: s.str.slice(a, L).to_list(), py_slice),
            ("len_chars", lambda: s.str.len_chars().to_list(), len),
            ("count_matches_literal", lambda: s.str.count_matches(pat, literal=True).to_list(), lambda x: x.count(pat)),
            ("count_matches_regex", lambda: s.str.count_matches(rp).to_list(), lambda x: len(re.findall(rp, x))),
            ("find_literal", lambda: s.str.find(pat, literal=True).to_list(), lambda x: (x.find(pat) if x.find(pat) >= 0 else None)),
            ("replace_all_regex", lambda: s.str.replace_all(rp, "@").to_list(), lambda x: re.sub(rp, "@", x)),
            ("replace_n_regex", lambda: s.str.replace(rp, "@", n=n).to_list(), lambda x: re.sub(rp, "@", x, count=n)),
            ("replace_all_literal", lambda: s.str.replace_all(pat, "@", literal=True).to_list(), lambda x: x.replace(pat, "@")),
            ("replace_n_literal", lambda: s.str.replace(pat, "@", literal=True, n=n).to_list(), lambda x: x.replace(pat, "@", n)),
            ("split", lambda: s.str.split(pat).to_list() if pat else None, lambda x: x.split(pat)),
            ("splitn", lambda: [list(d.values()) for d in s.str.splitn(pat, n + 1).to_list()] if pat else None, lambda x: (x.split(pat, n) + [None] * (n + 1))[: n + 1]),
            ("starts_with", lambda: s.str.starts_with(pat).to_list(), lambda x: x.startswith(pat)),
            ("strip_chars", lambda: s.str.strip_chars(pat or None).to_list(), lambda x: x.strip(pat) if pat else x.strip()),
            ("pad_start", lambda: s.str.pad_start(5, "*").to_list(), lambda x: x.rjust(5, "*")),
            ("zfill", lambda: s.str.zfill(4).to_list(), None),
            ("reverse", lambda: s.str.reverse().to_list(), None),
            ("head", lambda: s.str.head(a).to_list(), lambda x: x[:a]),
            ("tail", lambda: s.str.tail(a).to_list(), lambda x: x[-a:] if a > 0 else (x[len(x):] if a == 0 else x[-a:])),
            ("extract_all", lambda: s.str.extract_all(rp).to_list(), lambda x: re.findall(rp, x)),
            ("to_titlecase", lambda: s.str.to_titlecase().to_list(), None),
        ]
        for name, gf, ef in checks:
            if ef is None: continue
            try:
                got = gf()
            except Exception as ex:
                report(f"pl.str.{name}.raised", f"{type(ex).__name__}: {str(ex)[:120]} pat={pat!r} rp={rp!r} a={a} L={L}"); continue
            if got is None: continue
            for x, g in zip(strs, got):
                try: e = ef(x)
                except Exception: continue
                if g != e:
                    report(f"pl.str.{name}", f"{x!r} pat={pat!r} rp={rp!r} a={a} L={L} n={n} got {g!r} exp {e!r}"); break
    print("polars", pl.__version__)
except ImportError as ex:
    print("no polars", ex)

print("pyarrow", pa.__version__, "numpy", np.__version__)
for area, msgs in sorted(hits.items()):
    print(f"### {area}")
    for m in msgs: print("   ", m[:400])
print("DONE", len(hits), "areas")
