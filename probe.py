"""Round 3: pyarrow.compute string/temporal kernels and pandas-on-arrow vs Python."""
import math, random, re, warnings, datetime as dt
from collections import defaultdict
import pyarrow as pa, pyarrow.compute as pc
import pandas as pd

warnings.simplefilter("ignore")
R = random.Random(3)
hits = defaultdict(list)
def report(area, msg):
    if len(hits[area]) < 5:
        hits[area].append(msg)

ALPH = ["a", "b", "B", " ", "é", "日", "🙂", "Σ", "-", ",", "1", "\u0301", "\t", "ab", "x"]
def rs(lo=0, hi=7):
    return "".join(R.choice(ALPH) for _ in range(R.randint(lo, hi)))

def run(area, got_fn, exp_fn, strs, ctx=""):
    try:
        got = got_fn()
    except Exception as e:
        report(area + ".raised", f"{ctx} {type(e).__name__}: {str(e)[:150]} strs={strs!r}"[:300]); return
    for s, g in zip(strs, got):
        try:
            e = exp_fn(s)
        except Exception:
            continue
        if g != e:
            report(area, f"{s!r} {ctx} got {g!r} exp {e!r}"); break

for _ in range(1200):
    strs = [rs() for _ in range(5)]
    arr = pa.array(strs)
    a = R.randint(-8, 8); b = R.randint(-8, 8); st = R.choice([1, 2, 3, -1, -2])
    run("pc.utf8_slice_codeunits", lambda: pc.utf8_slice_codeunits(arr, a, b, st).to_pylist(), lambda s: s[a:b:st], strs, f"[{a}:{b}:{st}]")
    run("pc.utf8_length", lambda: pc.utf8_length(arr).to_pylist(), len, strs)
    run("pc.utf8_reverse", lambda: pc.utf8_reverse(arr).to_pylist(), lambda s: s[::-1], strs)
    w = R.randint(0, 10)
    run("pc.utf8_center", lambda: pc.utf8_center(arr, w, "*").to_pylist(), lambda s: s.center(w, "*"), strs, f"w={w}")
    run("pc.utf8_lpad", lambda: pc.utf8_lpad(arr, w, "*").to_pylist(), lambda s: s.rjust(w, "*"), strs, f"w={w}")
    run("pc.utf8_rpad", lambda: pc.utf8_rpad(arr, w, "*").to_pylist(), lambda s: s.ljust(w, "*"), strs, f"w={w}")
    run("pc.utf8_zero_fill", lambda: pc.utf8_zero_fill(arr, w).to_pylist() if hasattr(pc, "utf8_zero_fill") else strs, lambda s: s.zfill(w) if hasattr(pc, "utf8_zero_fill") else s, strs, f"w={w}")
    chars = "".join(R.sample(["a", "é", " ", "🙂", "-", "Σ"], R.randint(1, 3)))
    run("pc.utf8_trim", lambda: pc.utf8_trim(arr, chars).to_pylist(), lambda s: s.strip(chars), strs, f"chars={chars!r}")
    run("pc.utf8_ltrim", lambda: pc.utf8_ltrim(arr, chars).to_pylist(), lambda s: s.lstrip(chars), strs, f"chars={chars!r}")
    run("pc.utf8_rtrim", lambda: pc.utf8_rtrim(arr, chars).to_pylist(), lambda s: s.rstrip(chars), strs, f"chars={chars!r}")
    pat = R.choice(["a", "é", "ab", "🙂", " ", "-", "日", "Σ", "aa"])
    mx = R.choice([None, 0, 1, 2])
    run("pc.split_pattern", lambda: pc.split_pattern(arr, pat, max_splits=mx).to_pylist(), lambda s: s.split(pat, -1 if mx is None else mx), strs, f"pat={pat!r} max={mx}")
    run("pc.split_pattern.reverse", lambda: pc.split_pattern(arr, pat, max_splits=mx, reverse=True).to_pylist(), lambda s: s.rsplit(pat, -1 if mx is None else mx), strs, f"pat={pat!r} max={mx}")
    run("pc.replace_substring", lambda: pc.replace_substring(arr, pat, "@", max_replacements=mx).to_pylist(), lambda s: s.replace(pat, "@", -1 if mx is None else mx), strs, f"pat={pat!r} max={mx}")
    rp = R.choice(["a*", "é|b", "\\s+", "(a)(b)?", "x?", "[^a]", ".", "\\w", "^", "$"])
    run("pc.replace_substring_regex", lambda: pc.replace_substring_regex(arr, rp, "@", max_replacements=mx).to_pylist(), lambda s: re.sub(rp, "@", s, count=0 if mx is None else mx) if mx != 0 else s, strs, f"pat={rp!r} max={mx}")
    run("pc.count_substring_regex", lambda: pc.count_substring_regex(arr, rp).to_pylist(), lambda s: len(re.findall(rp, s)), strs, f"pat={rp!r}")
    run("pc.find_substring", lambda: pc.find_substring(arr, pat).to_pylist(), lambda s: s.find(pat), strs, f"pat={pat!r}")
    run("pc.find_substring_regex", lambda: pc.find_substring_regex(arr, rp).to_pylist(), lambda s: (m.start() if (m := re.search(rp, s)) else -1), strs, f"pat={rp!r}")
    run("pc.split_pattern_regex", lambda: pc.split_pattern_regex(arr, R.choice([",", "\\s", "é+", "-|,"]), max_splits=None).to_pylist(), lambda s: None, strs)
    run("pc.utf8_is_alpha", lambda: pc.utf8_is_alpha(arr).to_pylist(), lambda s: s.isalpha(), strs)
    run("pc.utf8_is_space", lambda: pc.utf8_is_space(arr).to_pylist(), lambda s: s.isspace(), strs)
    run("pc.utf8_is_numeric", lambda: pc.utf8_is_numeric(arr).to_pylist(), lambda s: s.isnumeric(), strs)
    run("pc.utf8_is_alnum", lambda: pc.utf8_is_alnum(arr).to_pylist(), lambda s: s.isalnum(), strs)
    run("pc.starts_with", lambda: pc.starts_with(arr, pat).to_pylist(), lambda s: s.startswith(pat), strs, f"pat={pat!r}")
    run("pc.ends_with", lambda: pc.ends_with(arr, pat).to_pylist(), lambda s: s.endswith(pat), strs, f"pat={pat!r}")
    run("pc.match_like", lambda: pc.match_like(arr, "%" + pat + "_").to_pylist(), lambda s: re.fullmatch(".*" + re.escape(pat) + ".", s, re.S) is not None, strs, f"like=%{pat}_")
    k = R.randint(0, 3)
    run("pc.binary_repeat", lambda: pc.binary_repeat(arr, k).to_pylist(), lambda s: s * k, strs, f"k={k}")
    run("pc.utf8_replace_slice", lambda: pc.utf8_replace_slice(arr, a, b, "#").to_pylist(), lambda s: None, strs)
    # extract_regex with named groups
    try:
        got = pc.extract_regex(arr, "(?P<x>[aé]+)(?P<y>b?)").to_pylist()
        for s, g in zip(strs, got):
            m = re.search("(?P<x>[aé]+)(?P<y>b?)", s)
            e = None if not m else {"x": m.group("x"), "y": m.group("y")}
            if g != e:
                report("pc.extract_regex", f"{s!r} got {g} exp {e}"); break
    except Exception as e:
        report("pc.extract_regex.raised", str(e)[:200])

# utf8_replace_slice reference: replace codepoints [start:stop] like pandas.slice_replace
for _ in range(1500):
    s = rs(0, 8); a = R.randint(-9, 9); b = R.randint(-9, 9)
    try:
        g = pc.utf8_replace_slice(pa.array([s]), a, b, "#").to_pylist()[0]
    except Exception as e:
        report("pc.utf8_replace_slice.raised", f"{s!r} {a} {b} {e}"[:200]); continue
    n = len(s)
    A = max(0, a + n) if a < 0 else min(a, n)
    B = max(0, b + n) if b < 0 else min(b, n)
    e = s[:A] + "#" + s[max(A, B):]
    if g != e:
        report("pc.utf8_replace_slice", f"{s!r} [{a}:{b}] got {g!r} exp {e!r}")

# ---------------- temporal kernels vs python datetime ----------------
for _ in range(6000):
    d = dt.datetime(1600, 1, 1) + dt.timedelta(seconds=R.randint(0, 600 * 365 * 86400), microseconds=R.randint(0, 999999))
    arr = pa.array([d], pa.timestamp("us"))
    iso = d.isocalendar()
    exp = {
        "year": d.year, "month": d.month, "day": d.day, "hour": d.hour, "minute": d.minute, "second": d.second,
        "microsecond": d.microsecond, "day_of_week": d.weekday(), "day_of_year": d.timetuple().tm_yday,
        "iso_year": iso[0], "iso_week": iso[1], "quarter": (d.month - 1) // 3 + 1,
        "is_leap_year": (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0,
    }
    for name, e in exp.items():
        try:
            g = getattr(pc, name)(arr).to_pylist()[0]
        except Exception as ex:
            report(f"pc.{name}.raised", f"{d} {ex}"[:200]); continue
        if g != e:
            report(f"pc.{name}", f"{d} got {g} exp {e}")
    try:
        g = pc.week(arr, week_starts_monday=True, count_from_zero=False, first_week_is_fully_in_year=False).to_pylist()[0]
        if g != iso[1]:
            report("pc.week(iso)", f"{d} got {g} exp {iso[1]}")
    except Exception as ex:
        report("pc.week.raised", str(ex)[:200])
    # strftime / strptime round trip
    fmt = R.choice(["%Y-%m-%d %H:%M:%S", "%d/%m/%Y", "%Y%j", "%G-W%V-%u", "%a %b %d %Y"])
    try:
        g = pc.strftime(arr, format=fmt).to_pylist()[0]
        if g != d.strftime(fmt):
            report("pc.strftime", f"{d} fmt={fmt!r} got {g!r} exp {d.strftime(fmt)!r}")
    except Exception as ex:
        report("pc.strftime.raised", f"{fmt} {ex}"[:200])
    unit = R.choice(["day", "hour", "minute", "week", "month", "year"])
    mult = R.choice([1, 2, 3, 7])
    try:
        fl = pc.floor_temporal(arr, multiple=mult, unit=unit).to_pylist()[0]
        ce = pc.ceil_temporal(arr, multiple=mult, unit=unit).to_pylist()[0]
        if not (fl <= d <= ce):
            report("pc.floor/ceil_temporal", f"{d} {mult} {unit} floor={fl} ceil={ce}")
        if unit == "day" and mult == 1 and fl != d.replace(hour=0, minute=0, second=0, microsecond=0):
            report("pc.floor_temporal(day)", f"{d} got {fl}")
        if unit == "month" and mult == 1 and fl != d.replace(day=1, hour=0, minute=0, second=0, microsecond=0):
            report("pc.floor_temporal(month)", f"{d} got {fl}")
        if unit == "year" and mult == 1 and fl != dt.datetime(d.year, 1, 1):
            report("pc.floor_temporal(year)", f"{d} got {fl}")
        if unit == "week" and mult == 1:
            ewk = (d - dt.timedelta(days=d.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
            if fl != ewk:
                report("pc.floor_temporal(week)", f"{d} got {fl} exp {ewk}")
    except Exception as ex:
        report("pc.floor_temporal.raised", f"{unit} {ex}"[:200])
    d2 = d + dt.timedelta(days=R.randint(-800, 800), seconds=R.randint(-90000, 90000))
    a2 = pa.array([d2], pa.timestamp("us"))
    for name, f in [("days_between", lambda: (d2.date() - d.date()).days),
                    ("months_between", lambda: (d2.year - d.year) * 12 + d2.month - d.month),
                    ("years_between", lambda: d2.year - d.year),
                    ("hours_between", lambda: (d2.replace(minute=0, second=0, microsecond=0) - d.replace(minute=0, second=0, microsecond=0)) // dt.timedelta(hours=1)),
                    ("weeks_between", None)]:
        if f is None: continue
        try:
            g = getattr(pc, name)(arr, a2).to_pylist()[0]
            if g != f():
                report(f"pc.{name}", f"{d} -> {d2} got {g} exp {f()}")
        except Exception as ex:
            report(f"pc.{name}.raised", str(ex)[:200])

# ---------------- casts string <-> numbers ----------------
for _ in range(4000):
    v = R.choice([R.randint(-10**18, 10**18), R.randint(-999, 999), R.uniform(-1e6, 1e6), R.choice([0.1, 1e-7, 1e21, 5e-324, 1.7976931348623157e308, -0.0])])
    if isinstance(v, int):
        s = str(v)
        try:
            g = pc.cast(pa.array([s]), pa.int64()).to_pylist()[0]
            if g != v: report("pc.cast(str->int64)", f"{s} got {g}")
        except Exception as ex:
            report("pc.cast(str->int64).raised", f"{s} {ex}"[:200])
        s2 = R.choice([f"+{abs(v)}", f" {v}", f"{v} ", f"0{abs(v)}"])
        try:
            g = pc.cast(pa.array([s2]), pa.int64()).to_pylist()[0]
            try: e = int(s2)
            except ValueError: e = "error"
            if g != e and not (s2.startswith(" ") or s2.endswith(" ")): report("pc.cast(str->int64).lenient", f"{s2!r} got {g} exp {e}")
        except Exception:
            pass
    else:
        s = repr(v)
        try:
            g = pc.cast(pa.array([s]), pa.float64()).to_pylist()[0]
            if g != float(s) or math.copysign(1, g) != math.copysign(1, float(s)):
                report("pc.cast(str->float64)", f"{s} got {g!r}")
        except Exception as ex:
            report("pc.cast(str->float64).raised", f"{s} {ex}"[:200])
        try:
            g = pc.cast(pa.array([v]), pa.string()).to_pylist()[0]
            if float(g) != v:
                report("pc.cast(float64->str).roundtrip", f"{v!r} -> {g!r}")
        except Exception as ex:
            report("pc.cast(float64->str).raised", f"{v} {ex}"[:200])
    dv = R.choice(["1.5", "-0.005", "123456789.123456789", "1e3", "0.1", "-12.3400"])
    for prec, scale in [(10, 2), (20, 9), (38, 4)]:
        try:
            from decimal import Decimal, ROUND_HALF_EVEN
            g = pc.cast(pa.array([dv]), pa.decimal128(prec, scale)).to_pylist()[0]
            e = Decimal(dv).quantize(Decimal(1).scaleb(-scale))
            if g != e: report("pc.cast(str->decimal)", f"{dv} ({prec},{scale}) got {g} exp {e}")
        except Exception as ex:
            if "Rescaling" not in str(ex) and "truncate" not in str(ex).lower() and "precision" not in str(ex).lower():
                report("pc.cast(str->decimal).raised", f"{dv} ({prec},{scale}) {ex}"[:200])

# ---------------- pandas 3 default str dtype (arrow) vs python ----------------
for _ in range(700):
    strs = [rs() for _ in range(5)]
    s = pd.Series(strs)  # default str dtype
    a = R.randint(-6, 6); b = R.randint(-6, 6)
    pat = R.choice(["a", "é", "ab", "🙂", " ", "日", "Σ"])
    rp = R.choice(["a*", "é|b", "\\s+", "x?", ".", "\\w+", "(a)", "(?P<g>é)"])
    checks = [
        ("find(start,end)", lambda: s.str.find(pat, a if a >= 0 else 0, b if b > 0 else None).tolist(), lambda x: x.find(pat, a if a >= 0 else 0, b if b > 0 else None)),
        ("rfind(start,end)", lambda: s.str.rfind(pat, a if a >= 0 else 0, b if b > 0 else None).tolist(), lambda x: x.rfind(pat, a if a >= 0 else 0, b if b > 0 else None)),
        ("slice", lambda: s.str.slice(a, b).tolist(), lambda x: x[a:b]),
        ("slice_replace", lambda: s.str.slice_replace(a, b, "#").tolist(), None),
        ("pad_left", lambda: s.str.pad(6, "left", "*").tolist(), lambda x: x.rjust(6, "*")),
        ("ljust", lambda: s.str.ljust(6, "*").tolist(), lambda x: x.ljust(6, "*")),
        ("replace_regex", lambda: s.str.replace(rp, "@", regex=True).tolist(), lambda x: re.sub(rp, "@", x)),
        ("replace_regex_n1", lambda: s.str.replace(rp, "@", n=1, regex=True).tolist(), lambda x: re.sub(rp, "@", x, count=1)),
        ("findall", lambda: s.str.findall(rp).tolist(), lambda x: re.findall(rp, x)),
        ("split_regex", lambda: s.str.split("é+|-", regex=True).tolist(), lambda x: re.split("é+|-", x)),
        ("contains_regex", lambda: s.str.contains(rp, regex=True).tolist(), lambda x: re.search(rp, x) is not None),
        ("match", lambda: s.str.match(rp).tolist(), lambda x: re.match(rp, x) is not None),
        ("fullmatch", lambda: s.str.fullmatch(rp).tolist(), lambda x: re.fullmatch(rp, x) is not None),
        ("count_regex", lambda: s.str.count(rp).tolist(), lambda x: len(re.findall(rp, x))),
        ("index", lambda: s.str.index(pat).tolist() if all(pat in x for x in strs) else [x.index(pat) for x in strs], lambda x: x.index(pat)),
        ("wrap", lambda: s.str.wrap(3).tolist(), None),
        ("get_dummies", lambda: None, None),
        ("normalize", lambda: s.str.normalize("NFC").tolist(), lambda x: __import__("unicodedata").normalize("NFC", x)),
        ("encode", lambda: s.str.encode("utf-8").tolist(), lambda x: x.encode()),
        ("extract", lambda: s.str.extract("([aé]+)", expand=False).tolist(), lambda x: (m.group(1) if (m := re.search("([aé]+)", x)) else None)),
        ("translate", lambda: s.str.translate(str.maketrans({"é": "e", "🙂": ":)"})).tolist(), lambda x: x.translate(str.maketrans({"é": "e", "🙂": ":)"}))),
        ("join", lambda: s.str.join("|").tolist(), lambda x: "|".join(x)),
        ("cat", lambda: [s.str.cat(sep="/")], None),
    ]
    for name, gf, ef in checks:
        if ef is None: continue
        try:
            got = gf()
        except Exception as e:
            report(f"pd.str.{name}.raised", f"{type(e).__name__}: {str(e)[:150]} strs={strs!r}"[:300]); continue
        for x, g in zip(strs, got):
            try:
                e = ef(x)
            except Exception:
                continue
            if isinstance(g, float) and math.isnan(g): g = None
            if g is pd.NA: g = None
            if g != e:
                report(f"pd.str.{name}", f"{x!r} a={a} b={b} pat={pat!r} rp={rp!r} got {g!r} exp {e!r}"); break
    # slice_replace reference (python semantics of pandas python storage)
    try:
        g = s.str.slice_replace(a, b, "#").tolist()
        py = pd.Series(strs, dtype=pd.StringDtype("python")).str.slice_replace(a, b, "#").tolist()
        if g != py:
            report("pd.str.slice_replace(arrow vs python)", f"{strs} [{a}:{b}] arrow={g} python={py}")
        g = s.str.wrap(3).tolist()
        py = pd.Series(strs, dtype=pd.StringDtype("python")).str.wrap(3).tolist()
        if g != py:
            report("pd.str.wrap(arrow vs python)", f"{strs} arrow={g} python={py}")
        g = s.str.get_dummies("-")
        py = pd.Series(strs, dtype=pd.StringDtype("python")).str.get_dummies("-")
        if list(g.columns) != list(py.columns) or g.values.tolist() != py.values.tolist():
            report("pd.str.get_dummies(arrow vs python)", f"{strs} arrow={list(g.columns)} python={list(py.columns)}")
    except Exception as e:
        report("pd.str.compare.raised", f"{type(e).__name__}: {e}"[:200])

print("pyarrow", pa.__version__, "pandas", pd.__version__)
for area, msgs in sorted(hits.items()):
    print(f"### {area}")
    for m in msgs:
        print("   ", m[:420])
print("DONE", len(hits), "areas")
