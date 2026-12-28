"""Round 5: scikit-learn metrics and torch.nn.functional vs float64 references."""
import math, random, warnings, itertools
from collections import defaultdict
import numpy as np
warnings.simplefilter("ignore")
R = random.Random(5)
hits = defaultdict(list)
def report(area, msg):
    if len(hits[area]) < 5: hits[area].append(msg)
def close(a, b, tol=1e-9):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape: return False
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all(both_nan | np.isclose(a, b, rtol=tol, atol=tol)))

import sklearn
from sklearn import metrics as M

def auc_ref(y, s, w=None):
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    pos = [(s[i], w[i]) for i in range(len(y)) if y[i] == 1]; neg = [(s[i], w[i]) for i in range(len(y)) if y[i] == 0]
    num = sum(wp * wn * (1.0 if sp > sn else 0.5 if sp == sn else 0.0) for sp, wp in pos for sn, wn in neg)
    return num / (sum(w_ for _, w_ in pos) * sum(w_ for _, w_ in neg))

def ap_ref(y, s, w=None):
    # sklearn definition: sum over thresholds (R_n - R_{n-1}) P_n, thresholds = distinct scores descending
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    tot = sum(w[i] for i in range(len(y)) if y[i] == 1); ap = 0.0; prev_r = 0.0
    for t in sorted(set(s), reverse=True):
        sel = [i for i in range(len(y)) if s[i] >= t]
        tp = sum(w[i] for i in sel if y[i] == 1); fp = sum(w[i] for i in sel if y[i] == 0)
        p = tp / (tp + fp) if tp + fp else 1.0; r = tp / tot
        ap += (r - prev_r) * p; prev_r = r
    return ap

for _ in range(1500):
    n = R.randint(2, 25)
    y = [R.randint(0, 1) for _ in range(n)]
    if len(set(y)) < 2: continue
    s = [R.choice([R.randint(0, 4) / 4, R.random()]) for _ in range(n)]
    w = [R.choice([1, 2, 0.5, 3]) for _ in range(n)] if R.random() < 0.5 else None
    try:
        g = M.roc_auc_score(y, s, sample_weight=w); e = auc_ref(y, s, w)
        if not close(g, e): report("roc_auc_score", f"y={y} s={s} w={w} got {g} exp {e}")
    except Exception as ex: report("roc_auc_score.raised", str(ex)[:200])
    try:
        g = M.average_precision_score(y, s, sample_weight=w); e = ap_ref(y, s, w)
        if not close(g, e): report("average_precision_score", f"y={y} s={s} w={w} got {g} exp {e}")
    except Exception as ex: report("average_precision_score.raised", str(ex)[:200])
    mfpr = R.choice([0.3, 0.5, 0.8])
    try:
        g = M.roc_auc_score(y, s, max_fpr=mfpr)
        if not (0 <= g <= 1): report("roc_auc_score(max_fpr)", f"y={y} s={s} {mfpr} got {g}")
    except Exception as ex: report("roc_auc_score(max_fpr).raised", str(ex)[:200])
    p = np.clip(np.array(s, float), 1e-15, 1 - 1e-15)
    try:
        g = M.log_loss(y, s, sample_weight=w)
        ww = np.ones(n) if w is None else np.array(w, float)
        e = -np.sum(ww * (np.array(y) * np.log(p) + (1 - np.array(y)) * np.log(1 - p))) / ww.sum()
        if not close(g, e, 1e-7): report("log_loss", f"y={y} s={s} w={w} got {g} exp {e}")
    except Exception as ex: report("log_loss.raised", str(ex)[:200])
    try:
        g = M.brier_score_loss(y, s, sample_weight=w)
        ww = np.ones(n) if w is None else np.array(w, float)
        e = np.sum(ww * (np.array(s) - np.array(y)) ** 2) / ww.sum()
        if not close(g, e): report("brier_score_loss", f"got {g} exp {e}")
    except Exception as ex: report("brier_score_loss.raised", str(ex)[:200])

# multiclass classification metrics
def prf_ref(yt, yp, labels, avg, beta=1.0, w=None, zd=0.0):
    w = np.ones(len(yt)) if w is None else np.asarray(w, float)
    tp = {l: sum(w[i] for i in range(len(yt)) if yt[i] == l and yp[i] == l) for l in labels}
    fp = {l: sum(w[i] for i in range(len(yt)) if yt[i] != l and yp[i] == l) for l in labels}
    fn = {l: sum(w[i] for i in range(len(yt)) if yt[i] == l and yp[i] != l) for l in labels}
    sup = {l: tp[l] + fn[l] for l in labels}
    def f(tp_, fp_, fn_):
        P = tp_ / (tp_ + fp_) if tp_ + fp_ else zd
        Rr = tp_ / (tp_ + fn_) if tp_ + fn_ else zd
        b2 = beta ** 2
        if tp_ + fp_ == 0 or tp_ + fn_ == 0:
            # sklearn: F is zero_division only if both P and R are ill-defined... approximate: use formula on tp
            den = (1 + b2) * tp_ + b2 * fn_ + fp_
            F = (1 + b2) * tp_ / den if den else zd
        else:
            den = b2 * P + Rr
            F = (1 + b2) * P * Rr / den if den else 0.0
        return P, Rr, F
    if avg == "micro":
        return f(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    per = [f(tp[l], fp[l], fn[l]) for l in labels]
    if avg == "macro": return tuple(np.mean([x[k] for x in per]) for k in range(3))
    if avg == "weighted":
        S = sum(sup.values())
        if S == 0: return (zd, zd, zd)
        return tuple(sum(per[i][k] * sup[l] for i, l in enumerate(labels)) / S for k in range(3))

for _ in range(1500):
    k = R.randint(2, 4); n = R.randint(1, 20)
    yt = [R.randrange(k) for _ in range(n)]; yp = [R.randrange(k) for _ in range(n)]
    w = [R.choice([1, 2, 0.5]) for _ in range(n)] if R.random() < 0.4 else None
    labels = sorted(set(yt) | set(yp))
    for avg in ["micro", "macro", "weighted"]:
        beta = R.choice([1.0, 0.5, 2.0])
        try:
            P, Rr, F, _ = M.precision_recall_fscore_support(yt, yp, average=avg, beta=beta, sample_weight=w, zero_division=0.0)
            e = prf_ref(yt, yp, labels, avg, beta, w, 0.0)
            if not close([P, Rr, F], list(e)): report(f"prfs({avg})", f"yt={yt} yp={yp} w={w} beta={beta} got {(P, Rr, F)} exp {e}")
        except Exception as ex: report(f"prfs({avg}).raised", str(ex)[:200])
    ww = np.ones(n) if w is None else np.array(w, float)
    try:
        g = M.balanced_accuracy_score(yt, yp, sample_weight=w)
        rec = [sum(ww[i] for i in range(n) if yt[i] == l and yp[i] == l) / sum(ww[i] for i in range(n) if yt[i] == l) for l in sorted(set(yt))]
        if not close(g, np.mean(rec)): report("balanced_accuracy_score", f"yt={yt} yp={yp} w={w} got {g} exp {np.mean(rec)}")
    except Exception as ex: report("balanced_accuracy.raised", str(ex)[:200])
    try:
        g = M.matthews_corrcoef(yt, yp, sample_weight=w)
        C = np.zeros((k, k))
        for i in range(n): C[yt[i], yp[i]] += ww[i]
        t = C.sum(1); pp = C.sum(0); c = np.trace(C); s_ = C.sum()
        den = math.sqrt((s_ ** 2 - pp @ pp) * (s_ ** 2 - t @ t))
        e = (c * s_ - t @ pp) / den if den else 0.0
        if not close(g, e): report("matthews_corrcoef", f"yt={yt} yp={yp} w={w} got {g} exp {e}")
    except Exception as ex: report("matthews.raised", str(ex)[:200])
    for wt in [None, "linear", "quadratic"]:
        try:
            g = M.cohen_kappa_score(yt, yp, weights=wt, sample_weight=w)
            C = np.zeros((k, k))
            for i in range(n): C[yt[i], yp[i]] += ww[i]
            L = sorted(set(yt) | set(yp)); C = C[np.ix_(L, L)]; m = len(L)
            E = np.outer(C.sum(1), C.sum(0)) / C.sum()
            if wt is None: Wm = 1 - np.eye(m)
            else:
                d = np.abs(np.subtract.outer(np.arange(m), np.arange(m))); Wm = d if wt == "linear" else d ** 2
            den = (Wm * E).sum()
            e = 1 - (Wm * C).sum() / den if den else float("nan")
            if not close(g, e): report(f"cohen_kappa({wt})", f"yt={yt} yp={yp} w={w} got {g} exp {e}")
        except Exception as ex: report(f"cohen_kappa({wt}).raised", str(ex)[:200])
    try:
        g = M.jaccard_score(yt, yp, average="macro", zero_division=0.0)
        js = []
        for l in labels:
            inter = sum(1 for i in range(n) if yt[i] == l and yp[i] == l); uni = sum(1 for i in range(n) if yt[i] == l or yp[i] == l)
            js.append(inter / uni if uni else 0.0)
        if not close(g, np.mean(js)): report("jaccard_score(macro)", f"yt={yt} yp={yp} got {g} exp {np.mean(js)}")
    except Exception as ex: report("jaccard.raised", str(ex)[:200])

# top_k, ndcg, regression metrics
for _ in range(1200):
    n = R.randint(2, 12); k = R.randint(3, 5)
    yt = [R.randrange(k) for _ in range(n)]
    if len(set(yt)) < 2: continue
    sc = np.array([[R.choice([R.random(), R.randint(0, 2) / 2]) for _ in range(k)] for _ in range(n)])
    kk = R.randint(1, k - 1)
    try:
        g = M.top_k_accuracy_score(yt, sc, k=kk, labels=list(range(k)))
        # sklearn counts a hit if true label is in argsort top-k (stable ties by index?) — check with strict rank: count of scores strictly greater < kk
        lo = np.mean([np.sum(sc[i] > sc[i, yt[i]]) < kk for i in range(n)])
        hi_ = np.mean([np.sum(sc[i] >= sc[i, yt[i]]) <= kk for i in range(n)])
        if not (hi_ - 1e-12 <= g <= lo + 1e-12): report("top_k_accuracy_score", f"yt={yt} sc={sc.tolist()} k={kk} got {g} bounds [{hi_},{lo}]")
    except Exception as ex: report("top_k.raised", str(ex)[:200])
    rel = np.array([[R.randint(0, 3) for _ in range(k)] for _ in range(2)]); scr = np.array([[R.choice([R.random(), R.randint(0, 2)]) for _ in range(k)] for _ in range(2)])
    kcut = R.choice([None, 1, 2, 3])
    try:
        g = M.ndcg_score(rel, scr, k=kcut)
        vals = []
        for r_, s_ in zip(rel, scr):
            # tie-averaged DCG (sklearn ignore_ties=False)
            disc = 1 / np.log2(np.arange(len(r_)) + 2)
            if kcut is not None: disc[kcut:] = 0
            order = sorted(set(s_), reverse=True); pos = 0; dcg = 0.0
            for t in order:
                grp = np.where(s_ == t)[0]; dcg += r_[grp].mean() * disc[pos:pos + len(grp)].sum(); pos += len(grp)
            ideal = np.sort(r_)[::-1]; idcg = (ideal * disc).sum()
            vals.append(dcg / idcg if idcg else 0.0)
        if not close(g, np.mean(vals)): report("ndcg_score", f"rel={rel.tolist()} s={scr.tolist()} k={kcut} got {g} exp {np.mean(vals)}")
    except Exception as ex: report("ndcg.raised", str(ex)[:200])
    a = np.array([R.choice([R.uniform(-5, 5), 0.0, 1.0]) for _ in range(n)]); b = np.array([R.uniform(-5, 5) for _ in range(n)])
    w = np.array([R.choice([1, 2, 0.5]) for _ in range(n)])
    for name, f in [("mean_absolute_error", lambda: np.average(np.abs(a - b), weights=w)),
                    ("mean_squared_error", lambda: np.average((a - b) ** 2, weights=w)),
                    ("median_absolute_error", None),
                    ("r2_score", lambda: 1 - np.sum(w * (a - b) ** 2) / np.sum(w * (a - np.average(a, weights=w)) ** 2) if np.sum(w * (a - np.average(a, weights=w)) ** 2) else None),
                    ("explained_variance_score", lambda: 1 - (np.average((a - b - np.average(a - b, weights=w)) ** 2, weights=w)) / np.average((a - np.average(a, weights=w)) ** 2, weights=w) if np.average((a - np.average(a, weights=w)) ** 2, weights=w) else None),
                    ("mean_absolute_percentage_error", lambda: np.average(np.abs(a - b) / np.maximum(np.abs(a), np.finfo(float).eps), weights=w)),
                    ("max_error", None)]:
        if f is None: continue
        e = f()
        if e is None: continue
        try:
            g = getattr(M, name)(a, b, sample_weight=w)
            if not close(g, e, 1e-8): report(name, f"a={a.round(3).tolist()} b={b.round(3).tolist()} w={w.tolist()} got {g} exp {e}")
        except Exception as ex: report(f"{name}.raised", str(ex)[:200])
    try:
        g = M.d2_absolute_error_score(a, b)
        e = 1 - np.sum(np.abs(a - b)) / np.sum(np.abs(a - np.median(a))) if np.sum(np.abs(a - np.median(a))) else None
        if e is not None and not close(g, e, 1e-8): report("d2_absolute_error_score", f"got {g} exp {e}")
    except Exception as ex: report("d2.raised", str(ex)[:200])

# ---------------- torch.nn.functional ----------------
import torch, torch.nn.functional as F
torch.manual_seed(5)
def T(x): return torch.tensor(x, dtype=torch.float64)
for _ in range(1500):
    N = R.randint(1, 5); C = R.randint(2, 5)
    x = np.array([[R.uniform(-6, 6) for _ in range(C)] for _ in range(N)])
    t = np.array([R.randrange(C) for _ in range(N)])
    ign = R.choice([None, int(t[0])])
    wcls = np.array([R.choice([1, 2, 0.5]) for _ in range(C)]) if R.random() < 0.5 else None
    ls = R.choice([0.0, 0.1, 0.3])
    red = R.choice(["mean", "sum", "none"])
    logp = x - np.log(np.exp(x).sum(1, keepdims=True))
    # reference cross entropy with label smoothing, weights, ignore_index (torch docs semantics)
    ww = np.ones(C) if wcls is None else wcls
    losses = []; denom = 0.0
    for i in range(N):
        if ign is not None and t[i] == ign: losses.append(0.0); continue
        nll = -ww[t[i]] * logp[i, t[i]]
        smooth = -np.sum(ww * logp[i]) / C
        losses.append((1 - ls) * nll + ls * smooth); denom += ww[t[i]]
    losses = np.array(losses)
    if red == "none": e = losses
    elif red == "sum": e = losses.sum()
    else: e = losses.sum() / denom if denom else float("nan")
    kw = dict(reduction=red, label_smoothing=ls)
    if ign is not None: kw["ignore_index"] = ign
    if wcls is not None: kw["weight"] = T(wcls)
    try:
        g = F.cross_entropy(T(x), torch.tensor(t), **kw).numpy()
        if not close(g, e, 1e-9): report("F.cross_entropy", f"x={x.round(2).tolist()} t={t.tolist()} w={wcls} ign={ign} ls={ls} red={red} got {g} exp {e}")
    except Exception as ex: report("F.cross_entropy.raised", str(ex)[:200])
    # probabilities target with smoothing
    pt = np.abs(np.array([[R.random() for _ in range(C)] for _ in range(N)])); pt /= pt.sum(1, keepdims=True)
    tgt = (1 - ls) * pt + ls / C
    l2 = -(tgt * logp * ww).sum(1)
    e2 = l2 if red == "none" else (l2.sum() if red == "sum" else l2.mean())
    try:
        g = F.cross_entropy(T(x), T(pt), reduction=red, label_smoothing=ls, weight=None if wcls is None else T(wcls)).numpy()
        if not close(g, e2, 1e-9): report("F.cross_entropy(prob)", f"w={wcls} ls={ls} red={red} got {g} exp {e2}")
    except Exception as ex: report("F.cross_entropy(prob).raised", str(ex)[:200])
    # BCE with logits + pos_weight
    z = np.array([R.uniform(-30, 30) for _ in range(N)]); yb = np.array([R.choice([0.0, 1.0, 0.3]) for _ in range(N)])
    pw = R.choice([None, 2.0, 0.5])
    lsig = -np.logaddexp(0, -z); l1sig = -np.logaddexp(0, z)
    lb = -((pw if pw else 1.0) * yb * lsig + (1 - yb) * l1sig)
    try:
        g = F.binary_cross_entropy_with_logits(T(z), T(yb), pos_weight=None if pw is None else T([pw]), reduction="none").numpy()
        if not close(g, lb, 1e-9): report("F.bce_with_logits", f"z={z.round(2).tolist()} y={yb.tolist()} pw={pw} got {g} exp {lb}")
    except Exception as ex: report("F.bce_with_logits.raised", str(ex)[:200])
    # smooth_l1 / huber
    a = np.array([R.uniform(-3, 3) for _ in range(N)]); b = np.array([R.uniform(-3, 3) for _ in range(N)]); beta = R.choice([0.0, 0.5, 1.0, 2.0])
    d = np.abs(a - b)
    sl1 = np.where(d < beta, 0.5 * d ** 2 / beta if beta else 0, d - 0.5 * beta) if beta else d
    hub = np.where(d <= beta, 0.5 * d ** 2, beta * (d - 0.5 * beta)) if beta else None
    g = F.smooth_l1_loss(T(a), T(b), beta=beta, reduction="none").numpy()
    if not close(g, sl1): report("F.smooth_l1_loss", f"a={a} b={b} beta={beta} got {g} exp {sl1}")
    if beta:
        g = F.huber_loss(T(a), T(b), delta=beta, reduction="none").numpy()
        if not close(g, hub): report("F.huber_loss", f"beta={beta} got {g} exp {hub}")
    # kl_div
    q = np.abs(np.array([R.random() + 1e-3 for _ in range(C)])); q /= q.sum(); lq = np.log(q)
    pr = np.abs(np.array([R.choice([0.0, R.random()]) for _ in range(C)]))
    if pr.sum() == 0: pr[0] = 1
    pr /= pr.sum()
    e = np.sum(np.where(pr > 0, pr * (np.log(np.where(pr > 0, pr, 1)) - lq), 0.0))
    g = F.kl_div(T(lq), T(pr), reduction="sum").item()
    if not close(g, e): report("F.kl_div", f"p={pr} q={q} got {g} exp {e}")
    g = F.kl_div(T(lq), T(np.log(np.where(pr > 0, pr, 1e-300))), reduction="sum", log_target=True).item()
    # cosine similarity / pairwise
    u = np.array([R.uniform(-2, 2) for _ in range(C)]); v = np.array([R.choice([0.0, R.uniform(-2, 2)]) for _ in range(C)]); eps = 1e-8
    g = F.cosine_similarity(T(u)[None], T(v)[None], eps=eps).item()
    e = u @ v / (max(np.linalg.norm(u), eps) * max(np.linalg.norm(v), eps))
    if not close(g, e, 1e-9): report("F.cosine_similarity", f"u={u} v={v} got {g} exp {e}")
    pn = R.choice([1.0, 2.0, 3.0]); epsd = 1e-6
    g = F.pairwise_distance(T(u)[None], T(v)[None], p=pn, eps=epsd).item()
    e = np.sum(np.abs(u - v + epsd) ** pn) ** (1 / pn)
    if not close(g, e, 1e-9): report("F.pairwise_distance", f"p={pn} got {g} exp {e}")
    # norms
    X = np.array([[R.uniform(-3, 3) for _ in range(C)] for _ in range(N)])
    mu = X.mean(1, keepdims=True); var = X.var(1, keepdims=True)
    g = F.layer_norm(T(X), (C,), eps=1e-5).numpy(); e = (X - mu) / np.sqrt(var + 1e-5)
    if not close(g, e, 1e-9): report("F.layer_norm", f"got {g} exp {e}")
    g = F.rms_norm(T(X), (C,), eps=1e-6).numpy(); e = X / np.sqrt((X ** 2).mean(1, keepdims=True) + 1e-6)
    if not close(g, e, 1e-9): report("F.rms_norm", f"got {g} exp {e}")
    g = F.normalize(T(X), p=2.0, dim=1, eps=1e-12).numpy(); e = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    if not close(g, e, 1e-9): report("F.normalize", f"got {g}")
    # margin / ranking / poisson / gaussian nll
    marg = R.choice([0.0, 0.5, 1.0])
    yy = np.array([R.choice([-1.0, 1.0]) for _ in range(N)]); a1 = np.array([R.uniform(-2, 2) for _ in range(N)]); a2 = np.array([R.uniform(-2, 2) for _ in range(N)])
    g = F.margin_ranking_loss(T(a1), T(a2), T(yy), margin=marg, reduction="none").numpy(); e = np.maximum(0, -yy * (a1 - a2) + marg)
    if not close(g, e): report("F.margin_ranking_loss", f"got {g} exp {e}")
    lam = np.array([R.uniform(0.1, 5) for _ in range(N)]); kobs = np.array([float(R.randint(0, 6)) for _ in range(N)])
    for full in [False, True]:
        g = F.poisson_nll_loss(T(lam), T(kobs), log_input=False, full=full, reduction="none", eps=1e-8).numpy()
        e = lam - kobs * np.log(lam + 1e-8)
        if full: e = e + np.where(kobs > 1, kobs * np.log(np.where(kobs > 0, kobs, 1)) - kobs + 0.5 * np.log(2 * np.pi * np.where(kobs > 0, kobs, 1)), 0)
        if not close(g, e, 1e-9): report(f"F.poisson_nll_loss(full={full})", f"lam={lam.round(3)} k={kobs} got {g} exp {e}")
    vv = np.array([R.choice([R.uniform(1e-8, 3), 0.0]) for _ in range(N)])
    for full in [False, True]:
        g = F.gaussian_nll_loss(T(a1), T(a2), T(vv), full=full, eps=1e-6, reduction="none").numpy()
        vc = np.maximum(vv, 1e-6)
        e = 0.5 * (np.log(vc) + (a1 - a2) ** 2 / vc) + (0.5 * np.log(2 * np.pi) if full else 0)
        if not close(g, e, 1e-9): report(f"F.gaussian_nll_loss(full={full})", f"var={vv} got {g} exp {e}")
    # softmax/log_softmax extreme
    big = np.array([R.choice([-1e308, 1e308, -np.inf, 0.0, 700.0, -745.0]) for _ in range(C)])
    if np.isfinite(big).any():
        with np.errstate(all="ignore"):
            mx = np.max(big); ex_ = np.exp(big - mx); e = ex_ / ex_.sum()
        g = F.softmax(T(big), 0).numpy()
        if not close(g, e): report("F.softmax(extreme)", f"x={big} got {g} exp {e}")
    # multilabel soft margin, hinge embedding
    yl = np.array([R.choice([0.0, 1.0]) for _ in range(C)]); xl = np.array([R.uniform(-40, 40) for _ in range(C)])
    g = F.multilabel_soft_margin_loss(T(xl)[None], T(yl)[None]).item()
    e = -np.mean(yl * (-np.logaddexp(0, -xl)) + (1 - yl) * (-np.logaddexp(0, xl)))
    if not close(g, e, 1e-9): report("F.multilabel_soft_margin_loss", f"x={xl.round(2)} y={yl} got {g} exp {e}")
    # triplet with swap
    an, po, ne = (np.array([R.uniform(-2, 2) for _ in range(C)]) for _ in range(3))
    mg = R.choice([0.5, 1.0]); pnn = 2.0
    dist = lambda p_, q_: np.sum(np.abs(p_ - q_ + 1e-6) ** pnn) ** (1 / pnn)
    for swap in [False, True]:
        dn = min(dist(an, ne), dist(po, ne)) if swap else dist(an, ne)
        e = max(dist(an, po) - dn + mg, 0)
        g = F.triplet_margin_loss(T(an)[None], T(po)[None], T(ne)[None], margin=mg, swap=swap).item()
        if not close(g, e, 1e-9): report(f"F.triplet_margin_loss(swap={swap})", f"got {g} exp {e}")

print("sklearn", sklearn.__version__, "torch", torch.__version__, "numpy", np.__version__)
for area, msgs in sorted(hits.items()):
    print(f"### {area}")
    for m in msgs: print("   ", m[:450])
print("DONE", len(hits), "areas")
