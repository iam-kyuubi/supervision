import re, pyarrow as pa, pyarrow.compute as pc, pandas as pd
print("pyarrow", pa.__version__, "pandas", pd.__version__)
def show(label, got, exp):
    print(f"{'OK ' if got == exp else 'BAD'} {label}: arrow={got!r} python={exp!r}")
for s, p in [("ab", "$"), ("-x,,b", "$"), ("", "$"), ("ab", "^"), ("ab", "b*$"), ("ab", "a*")]:
    show(f"count_substring_regex({s!r}, {p!r})", pc.count_substring_regex(pa.array([s]), p).to_pylist()[0], len(re.findall(p, s)))
    show(f"count_substring_regex(binary {s!r}, {p!r})", pc.count_substring_regex(pa.array([s.encode()], pa.binary()), p).to_pylist()[0], len(re.findall(p, s)))
for s, p, m in [("", "a*", 0), ("", "$", 0), ("ab", "x", 0), ("ab", "$", 1), ("ab", "a*", 2), ("ab", "a*", 5), ("1x", "a*", 2), ("ab", "b*", 3), ("aaa", "a", 2)]:
    show(f"replace_substring_regex({s!r}, {p!r}, max={m})", pc.replace_substring_regex(pa.array([s]), p, "@", max_replacements=m).to_pylist()[0], re.sub(p, "@", s, count=m) if m else s)
    show(f"  unlimited ({s!r}, {p!r})", pc.replace_substring_regex(pa.array([s]), p, "@").to_pylist()[0], re.sub(p, "@", s))
print("pandas default str:")
show("replace('$', n=1)", pd.Series(["ab", ""]).str.replace("$", "@", n=1, regex=True).tolist(), [re.sub("$", "@", x, count=1) for x in ["ab", ""]])
show("replace('a*', n=2)", pd.Series(["1x"]).str.replace("a*", "@", n=2, regex=True).tolist(), [re.sub("a*", "@", "1x", count=2)])
show("count('$')", pd.Series(["ab"]).str.count("$").tolist(), [1])
show("python storage count('$')", pd.Series(["ab"], dtype=pd.StringDtype("python")).str.count("$").tolist(), [1])
