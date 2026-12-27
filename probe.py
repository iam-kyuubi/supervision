"""Round 2: less-tested numpy/pandas areas vs exact pure-Python references."""
import bisect, math, random, warnings, datetime as dt
from collections import defaultdict, Counter
from fractions import Fraction
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from numpy.polynomial import polynomial as P

warnings.simplefilter("ignore")
R = random.Random(1)
hits = defaultdict(list)
def report(area, msg):
    if len(hits[area]) < 5:
        hits[area].append(msg)
def guard(area, f):
    try:
        f()
    except Exception as e:
        report(area + ".raised", f"{type(e).__name__}: {str(e)[:200]}")

def isna(x):
    return x is None or x is pd.NA or x is pd.NaT or (isinstance(x, float) and math.isnan(x))
def close(a, b, tol=1e-9):
    if isna(a) or isna(b):
        return isna(a) and isna(b)
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)

# ---------------- numpy.polynomial exact (integer coefficients) ----------------
def pmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out
def ptrim(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a
for _ in range(3000):
    a = [R.randint(-6, 6) for _ in range(R.randint(1, 6))]
    b = [R.randint(-6, 6) for _ in range(R.randint(1, 6))]
    def t():
        got = [int(round(x)) for x in P.polymul(a, b)]
        if ptrim(got) != ptrim(pmul(a, b)):
            report("np.polynomial.polymul", f"{a} {b} got {got} exp {pmul(a, b)}")
        x = R.randint(-4, 4)
        exp = sum(c * x**i for i, c in enumerate(a))
        if P.polyval(x, a) != exp:
            report("np.polynomial.polyval", f"{a} x={x} got {P.polyval(x, a)} exp {exp}")
        d = [i * c for i, c in enumerate(a)][1:] or [0]
        if ptrim([int(round(v)) for v in P.polyder(a)]) != ptrim(d):
            report("np.polynomial.polyder", f"{a} got {P.polyder(a)} exp {d}")
        k = R.randint(1, 3)
        ig = [Fraction(0)] * k + [Fraction(c) for c in a]
        for _k in range(k):
            pass
        # integrate k times exactly
        cur = [Fraction(c) for c in a]
        for _k in range(k):
            cur = [Fraction(0)] + [c / (i + 1) for i, c in enumerate(cur)]
        got = P.polyint(a, m=k)
        if len(got) != len(cur) or any(not close(g, float(c)) for g, c in zip(got, cur)):
            report("np.polynomial.polyint", f"{a} m={k} got {list(got)} exp {[float(c) for c in cur]}")
        bt = ptrim(b)
        if any(bt) and bt[-1] != 0:
            q, r = P.polydiv(a, b)
            # check a == q*b + r exactly (within float tolerance)
            back = np.polynomial.polynomial.polyadd(P.polymul(q, b), r)
            if any(not close(x, y, 1e-7) for x, y in zip(ptrim(list(back)) + [0] * 8, ptrim(a) + [0] * 8)):
                report("np.polynomial.polydiv", f"{a} / {b} q={list(q)} r={list(r)}")
    guard("np.polynomial", t)

# ---------------- numpy.linalg on small integer matrices (exact via Fraction) ----------------
def fdet(M):
    M = [[Fraction(x) for x in row] for row in M]; n = len(M); d = Fraction(1)
    for i in range(n):
        p = next((r for r in range(i, n) if M[r][i] != 0), None)
        if p is None: return Fraction(0)
        if p != i: M[i], M[p] = M[p], M[i]; d = -d
        d *= M[i][i]
        for r in range(i + 1, n):
            f = M[r][i] / M[i][i]
            M[r] = [a - f * b for a, b in zip(M[r], M[i])]
    return d
for _ in range(3000):
    n = R.randint(1, 5)
    M = [[R.randint(-4, 4) for _ in range(n)] for _ in range(n)]
    def t():
        exp = fdet(M)
        got = np.linalg.det(np.array(M, float))
        if not close(got, float(exp), 1e-7):
            report("np.linalg.det", f"{M} got {got} exp {exp}")
        rk = np.linalg.matrix_rank(np.array(M))
        # exact rank
        A = [[Fraction(x) for x in row] for row in M]; rank = 0; cols = n
        rows = [r[:] for r in A]
        for c in range(cols):
            p = next((r for r in range(rank, n) if rows[r][c] != 0), None)
            if p is None: continue
            rows[rank], rows[p] = rows[p], rows[rank]
            for r in range(n):
                if r != rank and rows[r][c] != 0:
                    f = rows[r][c] / rows[rank][c]
                    rows[r] = [a - f * b for a, b in zip(rows[r], rows[rank])]
            rank += 1
        if rk != rank:
            report("np.linalg.matrix_rank", f"{M} got {rk} exp {rank}")
        e = R.randint(0, 5)
        got = np.linalg.matrix_power(np.array(M, np.int64), e)
        ex = [[int(i == j) for j in range(n)] for i in range(n)]
        for _e in range(e):
            ex = [[sum(ex[i][k] * M[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        if got.tolist() != ex:
            report("np.linalg.matrix_power", f"{M} e={e}")
    guard("np.linalg", t)

# ---------------- numpy.fft vs direct DFT ----------------
for _ in range(400):
    n = R.randint(1, 40)
    x = [complex(R.randint(-5, 5), R.randint(-5, 5)) for _ in range(n)]
    def t():
        got = np.fft.fft(x)
        exp = [sum(x[k] * complex(math.cos(-2 * math.pi * j * k / n), math.sin(-2 * math.pi * j * k / n)) for k in range(n)) for j in range(n)]
        if any(abs(g - e) > 1e-8 * (1 + abs(e)) for g, e in zip(got, exp)):
            report("np.fft.fft", f"n={n}")
        xr = [v.real for v in x]
        rg = np.fft.rfft(xr); ig = np.fft.irfft(rg, n)
        if any(abs(a - b) > 1e-9 for a, b in zip(ig, xr)):
            report("np.fft.irfft", f"n={n} roundtrip")
        m = R.randint(1, 50)
        rp = np.fft.rfft(xr, m)
        xp = (xr + [0.0] * m)[:m]
        ex = [sum(xp[k] * complex(math.cos(-2 * math.pi * j * k / m), math.sin(-2 * math.pi * j * k / m)) for k in range(m)) for j in range(m // 2 + 1)]
        if len(rp) != len(ex) or any(abs(g - e) > 1e-8 * (1 + abs(e)) for g, e in zip(rp, ex)):
            report("np.fft.rfft(n)", f"len={n} n={m}")
        f = np.fft.fftfreq(n, d=0.5)
        exf = [(j if j < (n + 1) // 2 else j - n) / (n * 0.5) for j in range(n)]
        if any(not close(a, b) for a, b in zip(f, exf)):
            report("np.fft.fftfreq", f"n={n}")
    guard("np.fft", t)

# ---------------- pandas cut / qcut ----------------
for _ in range(1500):
    n = R.randint(1, 30)
    xs = [R.choice([R.randint(-10, 10), R.randint(-100, 100) / 8]) for _ in range(n)]
    edges = sorted(set(R.sample(range(-12, 13), R.randint(2, 6))))
    if len(edges) < 2: continue
    for right in (True, False):
        for inc in (False, True):
            def t():
                c = pd.cut(xs, edges, right=right, include_lowest=inc, labels=False)
                for x, got in zip(xs, c):
                    exp = None
                    for i in range(len(edges) - 1):
                        lo, hi = edges[i], edges[i + 1]
                        if right:
                            ok = (lo < x <= hi) or (inc and i == 0 and x == lo)
                        else:
                            ok = (lo <= x < hi) or (inc and i == len(edges) - 2 and x == hi)
                        if ok:
                            exp = i; break
                    if not ((isna(got) and exp is None) or got == exp):
                        report("pd.cut", f"x={x} edges={edges} right={right} include_lowest={inc} got {got} exp {exp}")
            guard("pd.cut", t)

# ---------------- pandas merge_asof ----------------
for _ in range(1500):
    L = sorted(R.randint(0, 30) for _ in range(R.randint(1, 10)))
    Rt = sorted(R.randint(0, 30) for _ in range(R.randint(1, 10)))
    rv = list(range(len(Rt)))
    for direction in ("backward", "forward", "nearest"):
        for allow in (True, False):
            tol = R.choice([None, 2, 5])
            def t():
                m = pd.merge_asof(pd.DataFrame({"t": L}), pd.DataFrame({"t": Rt, "v": rv}), on="t",
                                  direction=direction, allow_exact_matches=allow,
                                  tolerance=tol)
                for lt, got in zip(L, m["v"]):
                    cands = []
                    for i, r in enumerate(Rt):
                        dlt = lt - r
                        if not allow and dlt == 0: continue
                        if direction == "backward" and dlt < 0: continue
                        if direction == "forward" and dlt > 0: continue
                        if tol is not None and abs(dlt) > tol: continue
                        cands.append((abs(dlt), i))
                    if not cands:
                        exp = None
                    elif direction == "backward":
                        exp = max(i for d, i in cands if d == min(c[0] for c in cands))
                    elif direction == "forward":
                        exp = min(i for d, i in cands if d == min(c[0] for c in cands))
                    else:
                        dmin = min(c[0] for c in cands)
                        best = [i for d, i in cands if d == dmin]
                        back = [i for i in best if Rt[i] <= lt]
                        exp = max(back) if back else min(best)
                    if not ((isna(got) and exp is None) or (not isna(got) and exp is not None and Rt[int(got)] == Rt[exp])):
                        report("pd.merge_asof", f"L={L} R={Rt} dir={direction} allow={allow} tol={tol} t={lt} got {got} exp {exp}")
            guard("pd.merge_asof", t)

# ---------------- pandas resample on daily data ----------------
for _ in range(400):
    n = R.randint(1, 60)
    start = dt.date(2024, 1, 1) + dt.timedelta(days=R.randint(0, 400))
    days = sorted(set(start + dt.timedelta(days=R.randint(0, 120)) for _ in range(n)))
    vals = [R.randint(-9, 9) for _ in days]
    s = pd.Series(vals, index=pd.DatetimeIndex(days))
    for rule, keyf in [("W-SUN", lambda d: d + dt.timedelta(days=(6 - d.weekday()) % 7)),
                       ("ME", lambda d: (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)),
                       ("MS", lambda d: d.replace(day=1)),
                       ("QE", lambda d: dt.date(d.year, ((d.month - 1) // 3 + 1) * 3, 1)),
                       ("YS", lambda d: dt.date(d.year, 1, 1))]:
        def t():
            r = s.resample(rule).sum()
            groups = defaultdict(int)
            for d, v in zip(days, vals):
                groups[keyf(d)] += v
            for k, v in groups.items():
                kk = k
                if rule == "QE":
                    kk = (pd.Timestamp(k) + pd.offsets.MonthEnd(0)).date()
                got = r.get(pd.Timestamp(kk))
                if got is None or int(got) != v:
                    report(f"pd.resample.{rule}", f"bucket {kk} got {got} exp {v}")
            if int(r.sum()) != sum(vals):
                report(f"pd.resample.{rule}.total", f"got {r.sum()} exp {sum(vals)}")
        guard(f"pd.resample.{rule}", t)

# ---------------- pandas string methods vs python ----------------
ALPH = ["a", "B", "z", " ", "é", "ß", "İ", "ǅ", "ﬁ", "1", "_", "-", "Σ", "ς", "\t", "x"]
for storage in ("python", "pyarrow"):
    for _ in range(600):
        strs = ["".join(R.choice(ALPH) for _ in range(R.randint(0, 6))) for _ in range(R.randint(1, 8))]
        s = pd.Series(strs, dtype=pd.StringDtype(storage))
        sub = R.choice(["a", "B", " ", "é", "ß", "x", "", "ab"])
        def t():
            checks = {
                "upper": (s.str.upper(), [x.upper() for x in strs]),
                "lower": (s.str.lower(), [x.lower() for x in strs]),
                "casefold": (s.str.casefold(), [x.casefold() for x in strs]),
                "title": (s.str.title(), [x.title() for x in strs]),
                "capitalize": (s.str.capitalize(), [x.capitalize() for x in strs]),
                "swapcase": (s.str.swapcase(), [x.swapcase() for x in strs]),
                "strip": (s.str.strip(), [x.strip() for x in strs]),
                "len": (s.str.len(), [len(x) for x in strs]),
                "count": (s.str.count(sub, flags=0) if sub else s.str.count(""), [x.count(sub) for x in strs]),
                "find": (s.str.find(sub), [x.find(sub) for x in strs]),
                "rfind": (s.str.rfind(sub), [x.rfind(sub) for x in strs]),
                "startswith": (s.str.startswith(sub), [x.startswith(sub) for x in strs]),
                "endswith": (s.str.endswith(sub), [x.endswith(sub) for x in strs]),
                "contains_lit": (s.str.contains(sub, regex=False), [sub in x for x in strs]),
                "isalpha": (s.str.isalpha(), [x.isalpha() for x in strs]),
                "isupper": (s.str.isupper(), [x.isupper() for x in strs]),
                "islower": (s.str.islower(), [x.islower() for x in strs]),
                "istitle": (s.str.istitle(), [x.istitle() for x in strs]),
                "isspace": (s.str.isspace(), [x.isspace() for x in strs]),
                "isalnum": (s.str.isalnum(), [x.isalnum() for x in strs]),
                "isdigit": (s.str.isdigit(), [x.isdigit() for x in strs]),
                "zfill": (s.str.zfill(5), [x.zfill(5) for x in strs]),
                "center": (s.str.center(7, "*"), [x.center(7, "*") for x in strs]),
                "slice": (s.str.slice(1, -1), [x[1:-1] for x in strs]),
                "slice_step": (s.str.slice(None, None, -2), [x[::-2] for x in strs]),
                "replace_lit": (s.str.replace(sub or "q", "@", regex=False), [x.replace(sub or "q", "@") for x in strs]),
                "removeprefix": (s.str.removeprefix(sub), [x.removeprefix(sub) for x in strs]),
                "removesuffix": (s.str.removesuffix(sub), [x.removesuffix(sub) for x in strs]),
                "partition0": (s.str.partition(sub or "q", expand=False), [x.partition(sub or "q") for x in strs]),
                "split_n1": (s.str.split(sub or "q", n=1, regex=False), [x.split(sub or "q", 1) for x in strs]),
                "rsplit_n1": (s.str.rsplit(sub or "q", n=1), [x.rsplit(sub or "q", 1) for x in strs]),
                "get": (s.str.get(-1), [x[-1] if x else None for x in strs]),
                "repeat": (s.str.repeat(2), [x * 2 for x in strs]),
                "match_ci": (s.str.match(R.choice(["b", "z", "é"]), case=False), None),
            }
            for name, (got, exp) in checks.items():
                if exp is None: continue
                for i, (g, e) in enumerate(zip(list(got), exp)):
                    if isinstance(e, (tuple, list)):
                        g2 = tuple(g) if g is not None and not isna(g) else g
                        ok = g2 == tuple(e)
                    elif e is None:
                        ok = isna(g)
                    else:
                        ok = (not isna(g)) and (g == e)
                    if not ok:
                        report(f"pd.str[{storage}].{name}", f"{strs[i]!r} sub={sub!r} got {g!r} exp {e!r}")
                        break
        guard(f"pd.str[{storage}]", t)

# ---------------- pandas timezone conversions vs zoneinfo ----------------
ZONES = ["Europe/London", "America/New_York", "Australia/Lord_Howe", "Asia/Kolkata", "Africa/Cairo", "Pacific/Chatham", "America/Sao_Paulo", "Europe/Dublin"]
for _ in range(4000):
    z = R.choice(ZONES)
    ts = dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=R.randint(0, 40 * 365 * 86400))
    def t():
        got = pd.Timestamp(ts).tz_convert(z)
        exp = ts.astimezone(ZoneInfo(z))
        if got.replace(tzinfo=None).to_pydatetime() != exp.replace(tzinfo=None) or got.utcoffset() != exp.utcoffset():
            report("pd.tz_convert", f"{ts.isoformat()} -> {z}: got {got} exp {exp}")
        loc = exp.replace(tzinfo=None)
        # localize an unambiguous wall time and compare offsets
        cand = [ZoneInfo(z).utcoffset(loc.replace(fold=f)) for f in (0, 1)]
        if cand[0] == cand[1]:
            # also check wall time actually exists
            rt = loc.replace(tzinfo=ZoneInfo(z)).astimezone(dt.timezone.utc).astimezone(ZoneInfo(z)).replace(tzinfo=None)
            if rt == loc:
                g2 = pd.Timestamp(loc).tz_localize(z)
                if g2.utcoffset() != cand[0]:
                    report("pd.tz_localize", f"{loc} {z}: got {g2.utcoffset()} exp {cand[0]}")
        # date_range by day across DST keeps wall time
        dr = pd.date_range(pd.Timestamp(exp.replace(tzinfo=None)).floor("D").tz_localize(z, ambiguous=True, nonexistent="shift_forward"), periods=3, freq="D")
        for a, b in zip(dr[:-1], dr[1:]):
            if (b.tz_localize(None) - a.tz_localize(None)) != pd.Timedelta(days=1) and a.hour == b.hour:
                report("pd.date_range.D", f"{z} {list(dr)}")
    guard("pd.tz", t)

# ---------------- pandas nlargest / duplicated / value_counts / interpolate ----------------
for _ in range(1500):
    vals = [R.choice([None, R.randint(0, 5)]) for _ in range(R.randint(1, 15))]
    s = pd.Series(vals, dtype="Float64" if R.random() < 0.5 else "float64")
    def t():
        k = R.randint(1, 6)
        for keep in ("first", "last", "all"):
            got = s.nlargest(k, keep=keep)
            nn = [(v, i) for i, v in enumerate(vals) if v is not None]
            order = sorted(nn, key=lambda p: (-p[0], p[1] if keep != "last" else -p[1]))
            if keep == "all":
                if len(order) > k:
                    cut = order[k - 1][0]
                    exp_idx = {i for v, i in nn if v >= cut}
                else:
                    exp_idx = {i for v, i in nn}
                if set(got.index) != exp_idx:
                    report("pd.nlargest.all", f"{vals} k={k} got {list(got.index)} exp {sorted(exp_idx)}")
            else:
                exp_idx = [i for v, i in order[:k]]
                if list(got.index) != exp_idx:
                    report(f"pd.nlargest.{keep}", f"{vals} k={k} got {list(got.index)} exp {exp_idx}")
        for keep in ("first", "last", False):
            got = list(s.duplicated(keep=keep))
            cnt = Counter(("NA" if v is None else v) for v in vals)
            seen = set(); exp = []
            seq = list(enumerate(vals)) if keep != "last" else list(reversed(list(enumerate(vals))))
            tmp = {}
            for i, v in seq:
                key = "NA" if v is None else v
                if keep is False:
                    tmp[i] = cnt[key] > 1
                else:
                    tmp[i] = key in seen; seen.add(key)
            exp = [tmp[i] for i in range(len(vals))]
            if got != exp:
                report(f"pd.duplicated.{keep}", f"{vals} got {got} exp {exp}")
        vc = s.value_counts(dropna=False)
        cnt = Counter(("NA" if v is None else float(v)) for v in vals)
        gotd = {("NA" if isna(k) else float(k)): int(v) for k, v in vc.items()}
        if gotd != dict(cnt):
            report("pd.value_counts", f"{vals} got {gotd} exp {dict(cnt)}")
        it = s.astype("float64").interpolate(method="linear", limit_area="inside")
        known = [(i, v) for i, v in enumerate(vals) if v is not None]
        for i, v in enumerate(vals):
            if v is not None:
                exp = v
            else:
                lo = [p for p in known if p[0] < i]; hi = [p for p in known if p[0] > i]
                exp = None if not lo or not hi else lo[-1][1] + (i - lo[-1][0]) * (hi[0][1] - lo[-1][1]) / (hi[0][0] - lo[-1][0])
            if not close(it.iloc[i], exp) if exp is not None else not isna(it.iloc[i]):
                report("pd.interpolate.inside", f"{vals} i={i} got {it.iloc[i]} exp {exp}")
                break
    guard("pd.misc", t)

print("numpy", np.__version__, "pandas", pd.__version__)
for area, msgs in sorted(hits.items()):
    print(f"### {area}")
    for m in msgs:
        print("   ", m[:400])
print("DONE", len(hits), "areas")
