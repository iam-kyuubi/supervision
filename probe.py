"""Differential probe: numpy/pandas vs exact pure-Python references."""
import itertools, math, random, sys, traceback, warnings
from collections import defaultdict
from fractions import Fraction
import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
R = random.Random(0)
hits = defaultdict(list)

def report(area, msg):
    if len(hits[area]) < 6:
        hits[area].append(msg)

# ---------- numpy integer arithmetic (exact, modulo wraparound) ----------
INTS = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
def wrap(v, dt):
    info = np.iinfo(dt); m = 1 << info.bits
    v %= m
    return v - m if (info.min < 0 and v > info.max) else v

def rint(dt):
    info = np.iinfo(dt)
    choices = [info.min, info.max, 0, 1, -1 if info.min < 0 else 2, info.min + 1, info.max - 1]
    return R.choice(choices) if R.random() < 0.3 else R.randint(int(info.min), int(info.max))

for dt in INTS:
    for _ in range(4000):
        a, b = rint(dt), rint(dt)
        A, B = np.array([a], dt), np.array([b], dt)
        def chk(name, got, exp):
            if int(got) != exp:
                report(f"np.{name}", f"{dt.__name__} {a} {b}: got {int(got)} exp {exp}")
        chk("add", (A + B)[0], wrap(a + b, dt))
        chk("multiply", (A * B)[0], wrap(a * b, dt))
        if b != 0 and not (np.iinfo(dt).min < 0 and a == np.iinfo(dt).min and b == -1):
            chk("floor_divide", (A // B)[0], wrap(a // b, dt))
            chk("remainder", (A % B)[0], wrap(a % b, dt))
            q, r = np.divmod(A, B)
            chk("divmod.q", q[0], wrap(a // b, dt)); chk("divmod.r", r[0], wrap(a % b, dt))
            chk("fmod", np.fmod(A, B)[0], wrap(int(math.fmod(a, b)) if abs(a) < 2**52 else a - b * int(Fraction(a, b)), dt))
        chk("gcd", np.gcd(A, B)[0], wrap(math.gcd(a, b), dt))
        if a and b:
            chk("lcm", np.lcm(A, B)[0], wrap(abs(a * b) // math.gcd(a, b), dt))
        chk("bitwise_xor", (A ^ B)[0], wrap(a ^ b, dt))
        chk("abs", np.abs(A)[0], wrap(abs(a), dt))
        sh = R.randint(0, np.iinfo(dt).bits - 1)
        chk("left_shift", (A << dt(sh))[0], wrap(a << sh, dt))
        chk("right_shift", (A >> dt(sh))[0], wrap(a >> sh, dt))
        e = R.randint(0, 5)
        chk("power", (A ** dt(e))[0], wrap(a ** e, dt))
    # reductions must be exact for the accumulator dtype
    xs = [rint(dt) for _ in range(50)]
    s = np.array(xs, dt)
    acc = np.int64 if np.iinfo(dt).min < 0 else np.uint64
    if int(s.sum()) != wrap(sum(xs), acc):
        report("np.sum", f"{dt.__name__} got {int(s.sum())} exp {wrap(sum(xs), acc)}")
    if int(np.cumsum(s)[-1]) != wrap(sum(xs), acc):
        report("np.cumsum", f"{dt.__name__}")
    if int(s.max()) != max(xs) or int(s.min()) != min(xs) or int(np.ptp(s)) != wrap(max(xs) - min(xs), dt):
        report("np.max/min/ptp", f"{dt.__name__} ptp={int(np.ptp(s))} exp {wrap(max(xs)-min(xs), dt)}")

# mixed-kind comparisons must be exact (NEP 50 / integer vs float)
for _ in range(20000):
    dt1, dt2 = R.choice(INTS), R.choice(INTS)
    a, b = rint(dt1), rint(dt2)
    A, B = np.array([a], dt1), np.array([b], dt2)
    for op, f in [("<", lambda x, y: x < y), ("==", lambda x, y: x == y), (">=", lambda x, y: x >= y)]:
        if bool(f(A, B)[0]) != f(a, b):
            report("np.compare-int-int", f"{dt1.__name__}({a}) {op} {dt2.__name__}({b})")
    fl = float(R.choice([a, a + 0.5, a - 0.5, float(b)]))
    for op, f in [("<", lambda x, y: x < y), ("==", lambda x, y: x == y)]:
        if bool(f(A, np.array([fl]))[0]) != f(Fraction(a), Fraction(fl)):
            report("np.compare-int-float", f"{dt1.__name__}({a}) {op} float({fl!r})")
    if bool(np.isin(A, np.array([fl]))[0]) != (Fraction(a) == Fraction(fl)):
        report("np.isin-int-float", f"{dt1.__name__}({a}) in [{fl!r}]")
    if bool(np.isin(A, B)[0]) != (a == b):
        report("np.isin-int-int", f"{dt1.__name__}({a}) in {dt2.__name__}({b})")

# ---------- numpy misc exact references ----------
for _ in range(3000):
    n = R.randint(1, 30)
    xs = [R.choice([R.randint(-5, 5), R.random() * 10 - 5]) for _ in range(n)]
    a = np.array(xs, float)
    # median / percentile linear (method 7) against exact
    srt = sorted(Fraction(x) for x in xs)
    for q in [0, 13, 25, 50, 77, 100]:
        h = (n - 1) * Fraction(q, 100); lo = math.floor(h); hi = min(lo + 1, n - 1)
        exp = srt[lo] + (h - lo) * (srt[hi] - srt[lo])
        got = np.percentile(a, q)
        if abs(Fraction(float(got)) - exp) > Fraction(1, 10**9) * (1 + abs(exp)):
            report("np.percentile", f"{xs} q={q} got {got} exp {float(exp)}")
    # unique counts
    u, c = np.unique(a, return_counts=True)
    ref = sorted(set(xs))
    if list(u) != ref or list(c) != [xs.count(v) for v in ref]:
        report("np.unique", f"{xs}")
    # histogram counts with explicit edges
    edges = sorted(set(R.sample([-5, -2.5, -1, 0, 0.5, 1, 3, 5], 4)))
    h, _ = np.histogram(a, bins=edges)
    exp = [sum(1 for x in xs if (edges[i] <= x < edges[i + 1]) or (i == len(edges) - 2 and x == edges[-1])) for i in range(len(edges) - 1)]
    if list(h) != exp:
        report("np.histogram", f"{xs} edges={edges} got {list(h)} exp {exp}")
    # searchsorted
    v = R.choice(xs + [0.0, 1.0])
    sa = np.sort(a)
    import bisect
    if np.searchsorted(sa, v, "left") != bisect.bisect_left(sorted(xs), v) or np.searchsorted(sa, v, "right") != bisect.bisect_right(sorted(xs), v):
        report("np.searchsorted", f"{xs} {v}")
    # interp exact
    xp = sorted(set(round(x, 3) for x in xs))
    if len(xp) >= 2:
        fp = [R.randint(-9, 9) for _ in xp]
        x = R.uniform(xp[0] - 1, xp[-1] + 1)
        if x <= xp[0]: exp = fp[0]
        elif x >= xp[-1]: exp = fp[-1]
        else:
            i = bisect.bisect_right(xp, x) - 1
            exp = fp[i] + (x - xp[i]) * (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i])
        if not math.isclose(np.interp(x, xp, fp), exp, rel_tol=1e-9, abs_tol=1e-9):
            report("np.interp", f"x={x} xp={xp} fp={fp} got {np.interp(x, xp, fp)} exp {exp}")

# datetime64 against python datetime
import datetime as _dt
for _ in range(5000):
    d = _dt.date(1, 1, 1) + _dt.timedelta(days=R.randint(0, 3652058))
    k = R.randint(-100000, 100000)
    nd = np.datetime64(d, "D") + np.timedelta64(k, "D")
    try:
        ed = d + _dt.timedelta(days=k)
        if nd.astype(object) != ed:
            report("np.datetime64+days", f"{d} {k}")
    except OverflowError:
        pass
    m = np.datetime64(d, "M")
    if m.astype(object) != d.replace(day=1):
        report("np.datetime64[M]", f"{d}")
    wd = (np.datetime64(d, "D").astype("int64") - 4) % 7
    if wd != d.weekday():
        report("np.weekday", f"{d}")
    s = str(np.datetime64(d, "D"))
    if s != d.isoformat():
        report("np.datetime64.str", f"{d} {s}")

# ---------- pandas groupby / rolling / rank vs pure python ----------
def gen_vals(n, kind):
    out = []
    for _ in range(n):
        if R.random() < 0.2: out.append(None)
        elif kind == "int": out.append(R.randint(-20, 20))
        elif kind == "bool": out.append(R.random() < 0.5)
        else: out.append(R.choice([R.randint(-5, 5) / 4, R.random() * 10]))
    return out

def pyagg(name, vals):
    v = [x for x in vals if x is not None]
    if name == "count": return len(v)
    if name == "size": return len(vals)
    if name == "nunique": return len(set(v))
    if not v: return None
    if name == "sum": return sum(Fraction(x) for x in v)
    if name == "min": return min(v)
    if name == "max": return max(v)
    if name == "mean": return sum(Fraction(x) for x in v) / len(v)
    if name == "first": return v[0]
    if name == "last": return v[-1]
    if name == "median":
        s = sorted(Fraction(x) for x in v); n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    if name in ("var", "std"):
        if len(v) < 2: return None
        mu = sum(Fraction(x) for x in v) / len(v)
        var = sum((Fraction(x) - mu) ** 2 for x in v) / (len(v) - 1)
        return var if name == "var" else math.sqrt(var)
    if name == "prod":
        p = Fraction(1)
        for x in v: p *= Fraction(x)
        return p

def same(got, exp):
    if exp is None:
        return got is None or got is pd.NA or (isinstance(got, float) and math.isnan(got)) or pd.isna(got)
    if got is None or got is pd.NA or pd.isna(got): 
        return False
    if isinstance(exp, bool) or isinstance(got, (bool, np.bool_)):
        return bool(got) == bool(exp)
    return math.isclose(float(got), float(exp), rel_tol=1e-9, abs_tol=1e-12)

DTYPES = {"int": ["Int64", "float64", "Int8", "UInt16"], "float": ["float64", "Float64", "float32"], "bool": ["boolean"]}
AGGS = ["sum", "min", "max", "mean", "median", "var", "std", "count", "nunique", "first", "last", "prod", "size"]
for trial in range(600):
    kind = R.choice(list(DTYPES))
    dtype = R.choice(DTYPES[kind])
    n = R.randint(1, 25)
    vals = gen_vals(n, kind)
    if dtype == "UInt16": vals = [None if x is None else abs(x) for x in vals]
    if dtype in ("float64", "float32") and kind == "int" and dtype == "float64": pass
    keys = [R.choice(["a", "b", "c", None]) for _ in range(n)]
    try:
        s = pd.Series(vals, dtype=dtype)
    except Exception:
        continue
    df = pd.DataFrame({"k": keys, "v": s})
    for dropna in (True, False):
        g = df.groupby("k", dropna=dropna, sort=True)["v"]
        groups = defaultdict(list)
        for k, x in zip(keys, vals):
            if k is None and dropna: continue
            groups[k].append(x)
        for agg in AGGS:
            if kind == "bool" and agg in ("median", "var", "std", "mean", "prod"): continue
            if dtype == "float32" and agg in ("sum", "mean", "var", "std", "prod", "median"):
                continue
            try:
                res = getattr(g, agg)()
            except Exception as e:
                report(f"pd.groupby.{agg}", f"{dtype} raised {type(e).__name__}: {str(e)[:100]}")
                continue
            for k, xs in groups.items():
                key = k if k is not None else np.nan
                try:
                    got = res.loc[key] if k is not None else res[res.index.isna()].iloc[0]
                except Exception as e:
                    report(f"pd.groupby.{agg}.lookup", f"{dtype} dropna={dropna} key={k!r} missing ({type(e).__name__}) vals={xs}")
                    continue
                exp = pyagg(agg, xs)
                if agg == "sum" and exp is None: exp = 0
                if agg == "prod" and exp is None: exp = 1
                if not same(got, exp):
                    report(f"pd.groupby.{agg}", f"{dtype} dropna={dropna} key={k!r} vals={xs} got {got!r} exp {exp if not isinstance(exp, Fraction) else float(exp)}")
    # rolling
    if kind != "bool" and dtype != "float32":
        w = R.randint(1, 5); mp = R.randint(1, w)
        for agg in ["sum", "mean", "min", "max", "count", "median", "var", "std"]:
            try:
                r = getattr(s.astype("float64").rolling(w, min_periods=mp), agg)()
            except Exception as e:
                report(f"pd.rolling.{agg}", f"raised {e}"); continue
            for i in range(n):
                win = vals[max(0, i - w + 1): i + 1]
                nn = [x for x in win if x is not None]
                if agg == "count":
                    exp = len(nn) if len(nn) >= mp else None
                else:
                    exp = pyagg(agg, win) if len(nn) >= mp else None
                if not same(r.iloc[i], exp):
                    report(f"pd.rolling.{agg}", f"w={w} mp={mp} vals={vals} i={i} got {r.iloc[i]!r} exp {exp if not isinstance(exp, Fraction) else float(exp)}")
    # rank
    if kind != "bool":
        for method in ["average", "min", "max", "first", "dense"]:
            for asc in (True, False):
                r = s.rank(method=method, ascending=asc, na_option="keep")
                v = [x for x in vals if x is not None]
                order = sorted(set(v), reverse=not asc)
                for i, x in enumerate(vals):
                    if x is None:
                        exp = None
                    else:
                        less = sum(1 for y in v if (y < x if asc else y > x)); eq = sum(1 for y in v if y == x)
                        if method == "average": exp = less + (eq + 1) / 2
                        elif method == "min": exp = less + 1
                        elif method == "max": exp = less + eq
                        elif method == "dense": exp = order.index(x) + 1
                        else:
                            prev = sum(1 for y in vals[:i] if y is not None and y == x)
                            exp = less + prev + 1
                    if not same(r.iloc[i], exp):
                        report(f"pd.rank.{method}", f"{dtype} asc={asc} vals={vals} i={i} got {r.iloc[i]!r} exp {exp}")
                        break

print("numpy", np.__version__, "pandas", pd.__version__)
for area, msgs in sorted(hits.items()):
    print(f"### {area} ({len(msgs)}+)")
    for m in msgs:
        print("   ", m[:400])
print("DONE", len(hits), "areas")
