"""Round 6: text splitters and tokenizers: invariant checks."""
import random, re, warnings, traceback
from collections import defaultdict
warnings.simplefilter("ignore")
R = random.Random(6)
hits = defaultdict(list)
def report(area, msg):
    if len(hits[area]) < 5: hits[area].append(msg)

WORDS = ["hello", "world", "مرحبا", "بالعالم", "日本語", "🙂", "naïve", "x", "a.b", "Σίσυφος", "e\u0301", "data-science", "123", "the", "AI"]
SEPS = [" ", " ", " ", "\n", "\n\n", ". ", ", ", "\t", "  ", "\r\n"]
def rtext(nw=None):
    nw = nw if nw is not None else R.randint(0, 60)
    out = []
    for _ in range(nw):
        out.append(R.choice(WORDS)); out.append(R.choice(SEPS))
    return "".join(out)

# ---------------- langchain text splitters ----------------
import langchain_text_splitters as lts
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter, MarkdownHeaderTextSplitter
for _ in range(1500):
    text = rtext()
    cs = R.randint(5, 80); co = R.randint(0, cs - 1)
    keep = R.choice([False, True, "start", "end"])
    for cls in [RecursiveCharacterTextSplitter, CharacterTextSplitter]:
        kw = dict(chunk_size=cs, chunk_overlap=co, add_start_index=True, keep_separator=keep, strip_whitespace=R.choice([True, False]))
        if cls is CharacterTextSplitter: kw["separator"] = R.choice(["\n\n", "\n", " "])
        try:
            sp = cls(**kw)
            docs = sp.create_documents([text])
        except Exception as e:
            report(f"lc.{cls.__name__}.raised", f"{kw} {type(e).__name__}: {e} text={text[:80]!r}"[:300]); continue
        name = f"lc.{cls.__name__}"
        for d in docs:
            st = d.metadata.get("start_index")
            if st is None or st < 0 or text[st:st + len(d.page_content)] != d.page_content:
                report(name + ".start_index", f"{kw} chunk={d.page_content[:40]!r} start={st} text={text[:120]!r}"); break
        if cls is RecursiveCharacterTextSplitter:
            for d in docs:
                # every chunk longer than chunk_size must be an unsplittable piece (no space/newline inside)
                if len(d.page_content) > cs and re.search(r"\s", d.page_content.strip()):
                    report(name + ".oversized", f"{kw} len={len(d.page_content)} chunk={d.page_content[:60]!r}"); break
        # content preservation: every non-whitespace word of text appears in order within chunks
        words = text.split(); joined = " ".join(d.page_content for d in docs).split()
        it = iter(joined)
        if not all(any(w == x for x in it) for w in words):
            report(name + ".lost_content", f"{kw} text={text[:120]!r} chunks={[d.page_content for d in docs][:5]}")
        # starts must be non-decreasing
        sts = [d.metadata.get("start_index", -1) for d in docs]
        if sts != sorted(sts):
            report(name + ".start_order", f"{kw} starts={sts}")

# markdown header splitter
for _ in range(400):
    lines = []
    for _ in range(R.randint(1, 12)):
        c = R.random()
        if c < 0.3: lines.append("#" * R.randint(1, 3) + " " + R.choice(WORDS))
        elif c < 0.4: lines.append("```"); lines.append("# not a header " + R.choice(WORDS)); lines.append("```")
        else: lines.append(rtext(R.randint(1, 5)).replace("\n", " "))
    md = "\n".join(lines)
    try:
        sp = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False)
        out = sp.split_text(md)
        for d in out:
            for k, v in d.metadata.items():
                if v.startswith("not a header"): report("lc.MarkdownHeaderTextSplitter.code_fence", f"{md!r} -> {d.metadata}")
        words = [w for w in md.split() if w != "```"]
        got = " ".join(d.page_content for d in out).split()
        it = iter(got)
        if not all(any(w == x for x in it) for w in words):
            report("lc.MarkdownHeaderTextSplitter.lost_content", f"{md!r} -> {[d.page_content for d in out]}")
    except Exception as e:
        report("lc.MarkdownHeaderTextSplitter.raised", f"{e} {md[:80]!r}")

# ---------------- llama_index splitters ----------------
try:
    from llama_index.core.node_parser import SentenceSplitter, TokenTextSplitter
    from llama_index.core import Document
    for _ in range(600):
        text = rtext(R.randint(1, 120))
        if not text.strip(): continue
        cs = R.randint(20, 120); co = R.randint(0, min(cs - 1, 40))
        for cls in [SentenceSplitter, TokenTextSplitter]:
            try:
                sp = cls(chunk_size=cs, chunk_overlap=co)
                nodes = sp.get_nodes_from_documents([Document(text=text)])
            except Exception as e:
                report(f"li.{cls.__name__}.raised", f"cs={cs} co={co} {type(e).__name__}: {e}"[:250]); continue
            for nd in nodes:
                s, e = nd.start_char_idx, nd.end_char_idx
                if s is None or e is None or text[s:e] != nd.text:
                    report(f"li.{cls.__name__}.char_idx", f"cs={cs} co={co} node={nd.text[:40]!r} idx=({s},{e}) slice={text[s:e][:40] if s is not None and e is not None else None!r}"); break
            words = text.split(); got = " ".join(nd.text for nd in nodes).split(); it = iter(got)
            if not all(any(w == x for x in it) for w in words):
                report(f"li.{cls.__name__}.lost_content", f"cs={cs} co={co} text={text[:100]!r}")
except Exception as e:
    report("li.import", traceback.format_exc()[-300:])

# ---------------- transformers tokenizers ----------------
from transformers import AutoTokenizer
TOKS = {}
for name in ["gpt2", "bert-base-multilingual-cased", "FacebookAI/xlm-roberta-base", "google-t5/t5-small", "Qwen/Qwen2.5-0.5B", "aubmindlab/bert-base-arabertv02"]:
    try:
        TOKS[name] = AutoTokenizer.from_pretrained(name)
    except Exception as e:
        report("hf.load", f"{name}: {e}"[:200])
for _ in range(500):
    text = rtext(R.randint(1, 25)).strip()
    if not text: continue
    for name, tok in TOKS.items():
        try:
            enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        except Exception as e:
            report(f"hf.{name}.raised", f"{e} {text[:60]!r}"[:200]); continue
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        prev_end = 0
        for (s, e), i in zip(offs, ids):
            if not (0 <= s <= e <= len(text)) or s < prev_end - 1:
                report(f"hf.{name}.offsets_range", f"{text!r} tok={tok.convert_ids_to_tokens(i)!r} off=({s},{e}) prev_end={prev_end}"); break
            prev_end = max(prev_end, e)
        # all non-space chars covered by some offset
        covered = [False] * len(text)
        for s, e in offs:
            for k in range(s, e): covered[k] = True
        miss = [k for k, ch in enumerate(text) if not ch.isspace() and not covered[k] and ch not in "\u0301"]
        if miss and "bert" not in name:
            report(f"hf.{name}.offsets_uncovered", f"{text!r} uncovered={[text[k] for k in miss][:6]}")
        if name in ("gpt2", "Qwen/Qwen2.5-0.5B"):
            dec = tok.decode(ids, clean_up_tokenization_spaces=False)
            if dec != text: report(f"hf.{name}.roundtrip", f"{text!r} -> {dec!r}")
        # stride / overflow consistency
        ml = R.randint(4, 12); stride = R.randint(0, ml - 2)
        try:
            ov = tok(text, max_length=ml, truncation=True, stride=stride, return_overflowing_tokens=True, add_special_tokens=False)
            windows = ov["input_ids"] if isinstance(ov["input_ids"][0], list) else [ov["input_ids"]]
            flat = list(windows[0])
            for wdw in windows[1:]:
                if stride and wdw[:stride] != flat[-stride:]:
                    report(f"hf.{name}.stride_overlap", f"{text[:60]!r} ml={ml} stride={stride} prev_tail={flat[-stride:]} head={wdw[:stride]}"); break
                flat += wdw[stride:]
            if flat != ids and len(windows) > 1:
                report(f"hf.{name}.stride_cover", f"{text[:60]!r} ml={ml} stride={stride} windows={len(windows)} lens={[len(w) for w in windows]} total={len(ids)}")
        except Exception as e:
            if "stride" not in str(e).lower(): report(f"hf.{name}.stride.raised", f"{e}"[:200])
        # truncation left
        try:
            tl = tok(text, max_length=5, truncation=True, add_special_tokens=False, truncation_side="left") if False else None
            tok.truncation_side = "left"
            tl = tok(text, max_length=5, truncation=True, add_special_tokens=False)["input_ids"]
            tok.truncation_side = "right"
            if tl != ids[-5:]: report(f"hf.{name}.truncation_left", f"{text[:60]!r} got {tl} exp {ids[-5:]}")
        except Exception as e:
            tok.truncation_side = "right"; report(f"hf.{name}.trunc.raised", str(e)[:200])
        # batch vs single, pair offsets
        b = tok([text, text[: len(text) // 2]], add_special_tokens=False)["input_ids"]
        if b[0] != ids: report(f"hf.{name}.batch_vs_single", f"{text[:60]!r}")
        try:
            pe = tok(text, text, return_offsets_mapping=True)
            seq = pe.sequence_ids()
            for (s, e), sid in zip(pe["offset_mapping"], seq):
                if sid is not None and not (0 <= s <= e <= len(text)):
                    report(f"hf.{name}.pair_offsets", f"{text[:60]!r} ({s},{e}) sid={sid}"); break
            # char_to_token / token_to_chars consistency
            enc2 = tok(text, add_special_tokens=False)
            for ti in range(len(enc2["input_ids"])):
                span = enc2.token_to_chars(ti)
                if span is None: continue
                if span.start < span.end:
                    back = enc2.char_to_token(span.start)
                    if back is None or not (enc2.token_to_chars(back).start <= span.start < enc2.token_to_chars(back).end):
                        report(f"hf.{name}.char_to_token", f"{text[:60]!r} token {ti} span=({span.start},{span.end}) back={back}"); break
        except Exception as e:
            report(f"hf.{name}.pair.raised", f"{type(e).__name__}: {e}"[:200])
    # tiktoken roundtrip and transformers word_ids
    try:
        import tiktoken
        encd = tiktoken.get_encoding(R.choice(["cl100k_base", "o200k_base"]))
        if encd.decode(encd.encode(text)) != text: report("tiktoken.roundtrip", repr(text))
    except Exception as e:
        report("tiktoken.raised", str(e)[:200])

import transformers, langchain_text_splitters, tokenizers
try:
    import llama_index.core as lic; liv = lic.__version__
except Exception: liv = "?"
print("transformers", transformers.__version__, "tokenizers", tokenizers.__version__, "lts", getattr(lts, "__version__", "?"), "llama_index", liv)
for area, msgs in sorted(hits.items()):
    print(f"### {area}")
    for m in msgs: print("   ", m[:450])
print("DONE", len(hits), "areas")
