import re
import pandas as pd, pyarrow as pa
print("pandas", pd.__version__, "pyarrow", pa.__version__)
data = ["", "a", "Σ", "é", "aé", "日本", "🙂", "abc", None]
for pat in ["", "x*", "a*", "(?:)", "b?", "\\b"]:
    py = pd.Series(data, dtype=pd.StringDtype("python")).str.count(pat).tolist()
    ar = pd.Series(data, dtype=pd.StringDtype("pyarrow")).str.count(pat).tolist()
    ref = [None if s is None else len(re.findall(pat, s)) for s in data]
    print(f"pat={pat!r:8} python={py}\n         pyarrow={ar}\n         re     ={ref}")
# default str dtype in pandas 3 and ArrowDtype
print("default dtype", pd.Series(["Σ"]).dtype, pd.Series(["Σ", "日本"]).str.count("").tolist())
print("ArrowDtype", pd.Series(["Σ", "日本"], dtype=pd.ArrowDtype(pa.string())).str.count("").tolist())
print("findall pyarrow", pd.Series(["Σ"], dtype=pd.StringDtype("pyarrow")).str.findall("").tolist())
import pyarrow.compute as pc
print("pc.count_substring_regex", pc.count_substring_regex(pa.array(["Σ", "日本", "ab"]), "").to_pylist())
print("pc.count_substring", pc.count_substring(pa.array(["Σ", "日本", "ab"]), "").to_pylist())
