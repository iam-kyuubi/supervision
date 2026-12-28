"""Round 7: peft invariants on tiny CPU models for every tuner type."""
import copy, os, tempfile, traceback, warnings, random
from collections import defaultdict
import torch, torch.nn as nn
warnings.simplefilter("ignore")
import peft
from peft import get_peft_model, PeftModel
hits = defaultdict(list)
def report(area, msg):
    if len(hits[area]) < 4: hits[area].append(msg)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = nn.Linear(16, 32); self.lin1 = nn.Linear(32, 32, bias=False); self.lin2 = nn.Linear(32, 8)
    def forward(self, x):
        return self.lin2(torch.relu(self.lin1(torch.relu(self.lin0(x)))))
class Conv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = nn.Conv2d(3, 8, 3, padding=1); self.conv1 = nn.Conv2d(8, 8, 1); self.c1d = nn.Conv1d(8, 8, 3, padding=1); self.lin = nn.Linear(8 * 25, 4)
    def forward(self, x):
        h = torch.relu(self.conv1(torch.relu(self.conv0(x))))
        b, c, H, W = h.shape
        h = self.c1d(h.reshape(b, c, H * W)).reshape(b, -1)
        return self.lin(h)
class Emb(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 16); self.lin0 = nn.Linear(16, 16)
    def forward(self, x):
        return self.lin0(self.emb(x))

MODELS = {
    "mlp": (MLP, lambda: torch.randn(4, 16), ["lin0", "lin1", "lin2"]),
    "conv": (Conv, lambda: torch.randn(2, 3, 5, 5), ["conv0", "conv1", "c1d", "lin"]),
    "emb": (Emb, lambda: torch.randint(0, 50, (3, 7)), ["emb", "lin0"]),
}

C = peft
def cfgs(targets):
    out = []
    L = lambda **kw: ("lora " + ",".join(f"{k}={v}" for k, v in kw.items()), lambda: C.LoraConfig(target_modules=targets, init_lora_weights=False, r=4, lora_alpha=8, **kw))
    out += [L(), L(use_rslora=True), L(use_dora=True), L(lora_dropout=0.0, bias="lora_only"), L(r=2, lora_alpha=3, rank_pattern={"lin1": 3}, alpha_pattern={"lin1": 5}), L(fan_in_fan_out=False, layers_to_transform=None)]
    for name, mk in [("loha", lambda: C.LoHaConfig(target_modules=targets, init_weights=False, r=4, alpha=8)),
                     ("loha_eff", lambda: C.LoHaConfig(target_modules=targets, init_weights=False, r=4, alpha=8, use_effective_conv2d=True)),
                     ("lokr", lambda: C.LoKrConfig(target_modules=targets, init_weights=False, r=4, alpha=8)),
                     ("lokr_eff", lambda: C.LoKrConfig(target_modules=targets, init_weights=False, r=4, alpha=8, use_effective_conv2d=True, decompose_both=True)),
                     ("ia3", lambda: C.IA3Config(target_modules=targets, feedforward_modules=targets[-1:], init_ia3_weights=False)),
                     ("oft", lambda: C.OFTConfig(target_modules=targets, init_weights=False, r=0, oft_block_size=4)),
                     ("oft_cayley", lambda: C.OFTConfig(target_modules=targets, init_weights=False, r=0, oft_block_size=4, use_cayley_neumann=True)),
                     ("boft", lambda: C.BOFTConfig(target_modules=targets, init_weights=False, boft_block_size=4)),
                     ("vera", lambda: C.VeraConfig(target_modules=targets, init_weights=False, r=4)),
                     ("fourierft", lambda: C.FourierFTConfig(target_modules=targets, init_weights=False, n_frequency=20)),
                     ("hra", lambda: C.HRAConfig(target_modules=targets, init_weights=False, r=4)),
                     ("bone", lambda: C.BoneConfig(target_modules=targets, init_weights=False, r=4)) if hasattr(C, "BoneConfig") else None,
                     ("miss", lambda: C.MissConfig(target_modules=targets, init_weights=False, r=4)) if hasattr(C, "MissConfig") else None,
                     ("c3a", lambda: C.C3AConfig(target_modules=targets, init_weights="xavier_uniform", block_size=4)) if hasattr(C, "C3AConfig") else None,
                     ("randlora", lambda: C.RandLoraConfig(target_modules=targets, r=4, init_weights=False)) if hasattr(C, "RandLoraConfig") else None,
                     ("shira", lambda: C.ShiraConfig(target_modules=targets, r=4, init_weights=False)) if hasattr(C, "ShiraConfig") else None,
                     ("road", lambda: C.RoadConfig(target_modules=targets, init_weights=False)) if hasattr(C, "RoadConfig") else None,
                     ("vblora", lambda: C.VBLoRAConfig(target_modules=targets, r=4, vector_length=4, num_vectors=16, init_logits_std=0.5)) if hasattr(C, "VBLoRAConfig") else None,
                     ("delora", lambda: C.DeloraConfig(target_modules=targets, r=4, init_weights=False)) if hasattr(C, "DeloraConfig") else None,
                     ("waveft", lambda: C.WaveFTConfig(target_modules=targets, init_weights=False)) if hasattr(C, "WaveFTConfig") else None,
                     ("gralora", lambda: C.GraloraConfig(target_modules=targets, r=8, gralora_k=2)) if hasattr(C, "GraloraConfig") else None]:
        pass
    pairs = [("loha", lambda: C.LoHaConfig(target_modules=targets, init_weights=False, r=4, alpha=8)),
             ("loha_eff", lambda: C.LoHaConfig(target_modules=targets, init_weights=False, r=4, alpha=8, use_effective_conv2d=True)),
             ("lokr", lambda: C.LoKrConfig(target_modules=targets, init_weights=False, r=4, alpha=8)),
             ("lokr_eff", lambda: C.LoKrConfig(target_modules=targets, init_weights=False, r=4, alpha=8, use_effective_conv2d=True, decompose_both=True)),
             ("ia3", lambda: C.IA3Config(target_modules=targets, feedforward_modules=targets[-1:], init_ia3_weights=False)),
             ("oft", lambda: C.OFTConfig(target_modules=targets, init_weights=False, r=0, oft_block_size=4)),
             ("oft_cayley", lambda: C.OFTConfig(target_modules=targets, init_weights=False, r=0, oft_block_size=4, use_cayley_neumann=True)),
             ("boft", lambda: C.BOFTConfig(target_modules=targets, init_weights=False, boft_block_size=4)),
             ("vera", lambda: C.VeraConfig(target_modules=targets, init_weights=False, r=4)),
             ("fourierft", lambda: C.FourierFTConfig(target_modules=targets, init_weights=False, n_frequency=20)),
             ("hra", lambda: C.HRAConfig(target_modules=targets, init_weights=False, r=4))]
    for nm, cls, kw in [("bone", "BoneConfig", dict(init_weights=False, r=4)), ("miss", "MissConfig", dict(init_weights=False, r=4)),
                        ("c3a", "C3AConfig", dict(init_weights="xavier_uniform", block_size=4)), ("randlora", "RandLoraConfig", dict(r=4, init_weights=False)),
                        ("shira", "ShiraConfig", dict(r=4, init_weights=False)), ("road", "RoadConfig", dict(init_weights=False)),
                        ("vblora", "VBLoRAConfig", dict(r=4, vector_length=4, num_vectors=16, init_logits_std=0.5)),
                        ("delora", "DeloraConfig", dict(r=4, init_weights=False)), ("waveft", "WaveFTConfig", dict(init_weights=False)),
                        ("gralora", "GraloraConfig", dict(r=8, gralora_k=2)), ("lily", "LilyConfig", dict(r=4)), ("tinylora", "TinyLoraConfig", dict()),
                        ("psoft", "PsoftConfig", dict()), ("cartridge", None, None)]:
        if cls and hasattr(C, cls):
            pairs.append((nm, (lambda cls=cls, kw=kw: getattr(C, cls)(target_modules=targets, **kw))))
    return out + pairs

def run(m, x):
    with torch.no_grad(): return m(x)
def same(a, b, tol=1e-4): return torch.allclose(a, b, atol=tol, rtol=tol)

for mname, (Mcls, xf, targets) in MODELS.items():
    for cname, mk in cfgs(targets):
        tag = f"{cname}|{mname}"
        torch.manual_seed(0)
        base = Mcls().eval(); x = xf()
        y0 = run(base, x)
        try:
            cfg = mk()
            pm = get_peft_model(copy.deepcopy(base), cfg).eval()
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:150]}"
            if not any(s in msg for s in ["not supported", "Target module", "only supports", "is not supported", "Unsupported", "currently"]):
                report("create.raised", f"{tag} {msg}")
            continue
        try:
            # make sure adapter is non-trivial
            with torch.no_grad():
                for n, p in pm.named_parameters():
                    if p.requires_grad: p.add_(torch.randn_like(p) * 0.05)
            y1 = run(pm, x)
            if same(y0, y1, 1e-6): report("adapter_noop", tag)
            with pm.disable_adapter(): yd = run(pm, x)
            if not same(yd, y0): report("disable_adapter", f"{tag} maxdiff={(yd - y0).abs().max():.3g}")
            # save/load
            with tempfile.TemporaryDirectory() as d:
                pm.save_pretrained(d)
                torch.manual_seed(123)
                re = PeftModel.from_pretrained(copy.deepcopy(base), d).eval()
                yr = run(re, x)
                if not same(yr, y1): report("save_load", f"{tag} maxdiff={(yr - y1).abs().max():.3g} files={os.listdir(d)}")
            # merge / unmerge
            try:
                pm.merge_adapter(); ym = run(pm, x)
                if not same(ym, y1, 1e-3): report("merge", f"{tag} maxdiff={(ym - y1).abs().max():.3g}")
                pm.unmerge_adapter(); yu = run(pm, x)
                if not same(yu, y1, 1e-3): report("unmerge", f"{tag} maxdiff={(yu - y1).abs().max():.3g}")
                with pm.disable_adapter(): yd2 = run(pm, x)
                if not same(yd2, y0, 1e-3): report("disable_after_unmerge", f"{tag} maxdiff={(yd2 - y0).abs().max():.3g}")
                mu = copy.deepcopy(pm).merge_and_unload(); ymu = run(mu, x)
                if not same(ymu, y1, 1e-3): report("merge_and_unload", f"{tag} maxdiff={(ymu - y1).abs().max():.3g}")
                if any("lora_" in n or "hada_" in n or "lokr_" in n for n, _ in mu.named_parameters()): report("merge_and_unload.leftover", tag)
                ub = copy.deepcopy(pm).unload(); yub = run(ub, x)
                if not same(yub, y0, 1e-4): report("unload", f"{tag} maxdiff={(yub - y0).abs().max():.3g}")
                # safe_merge
                sm = copy.deepcopy(pm).merge_and_unload(safe_merge=True)
                if not same(run(sm, x), y1, 1e-3): report("safe_merge", tag)
            except (NotImplementedError, ValueError) as e:
                if "not" not in str(e).lower() and "support" not in str(e).lower(): report("merge.raised", f"{tag} {type(e).__name__}: {e}"[:200])
            except Exception as e:
                report("merge.raised", f"{tag} {type(e).__name__}: {str(e)[:150]}")
            # second adapter, switching, deleting
            try:
                pm2 = get_peft_model(copy.deepcopy(base), mk()).eval()
                with torch.no_grad():
                    for n, p in pm2.named_parameters():
                        if p.requires_grad: p.add_(torch.randn_like(p) * 0.05)
                ya = run(pm2, x)
                pm2.add_adapter("other", mk())
                with torch.no_grad():
                    for n, p in pm2.named_parameters():
                        if ".other" in n or n.endswith("other"): p.add_(torch.randn_like(p) * 0.05)
                if not same(run(pm2, x), ya): report("add_adapter_changes_active", tag)
                pm2.set_adapter("other"); yo = run(pm2, x)
                pm2.set_adapter("default")
                if not same(run(pm2, x), ya): report("set_adapter_roundtrip", tag)
                tr = [n for n, p in pm2.named_parameters() if p.requires_grad and ".other" in n]
                if tr: report("inactive_adapter_trainable", f"{tag} {tr[:3]}")
                with tempfile.TemporaryDirectory() as d:
                    pm2.save_pretrained(d)
                    rr = PeftModel.from_pretrained(copy.deepcopy(base), d).eval()
                    rr.load_adapter(os.path.join(d, "other"), adapter_name="other")
                    if not same(run(rr, x), ya): report("multi_save_load.default", tag)
                    rr.set_adapter("other")
                    if not same(run(rr, x), yo): report("multi_save_load.other", f"{tag} maxdiff={(run(rr, x) - yo).abs().max():.3g}")
                pm2.delete_adapter("other")
                if not same(run(pm2, x), ya): report("delete_adapter", tag)
                left = [n for n, _ in pm2.named_parameters() if ".other" in n]
                if left: report("delete_adapter.leftover", f"{tag} {left[:3]}")
                # merging both then unmerging
                pm2.add_adapter("other", mk()); pm2.set_adapter("default")
                pm2.base_model.merge_adapter(["default", "other"]) if hasattr(pm2.base_model, "merge_adapter") else None
                pm2.unmerge_adapter()
                with pm2.disable_adapter():
                    if not same(run(pm2, x), y0, 1e-3): report("merge_two_unmerge", tag)
            except (NotImplementedError,) as e:
                pass
            except Exception as e:
                report("multi.raised", f"{tag} {type(e).__name__}: {str(e)[:160]}")
        except Exception as e:
            report("flow.raised", f"{tag} {type(e).__name__}: {str(e)[:160]} @ {traceback.extract_tb(e.__traceback__)[-1].name}")

# lora-specific: add_weighted_adapter with a single adapter at weight 1 reproduces it
for mname, (Mcls, xf, targets) in MODELS.items():
    for ct in ["linear", "cat", "svd", "ties", "dare_linear", "magnitude_prune"]:
        torch.manual_seed(1); base = Mcls().eval(); x = xf()
        pm = get_peft_model(copy.deepcopy(base), peft.LoraConfig(target_modules=targets, init_lora_weights=False, r=4, lora_alpha=8)).eval()
        y1 = run(pm, x)
        try:
            kw = dict(density=1.0) if ct in ("ties", "dare_linear", "magnitude_prune") else {}
            if ct == "svd": kw["svd_rank"] = 4
            pm.add_weighted_adapter(["default"], [1.0], "w", combination_type=ct, **kw)
            pm.set_adapter("w"); yw = run(pm, x)
            if not same(yw, y1, 1e-3): report(f"add_weighted_adapter({ct})", f"{mname} maxdiff={(yw - y1).abs().max():.3g}")
        except Exception as e:
            report(f"add_weighted_adapter({ct}).raised", f"{mname} {type(e).__name__}: {str(e)[:150]}")

print("peft", peft.__version__, "torch", torch.__version__)
for area, msgs in sorted(hits.items()):
    print(f"### {area}")
    for m in msgs: print("   ", m[:400])
print("DONE", len(hits), "areas")
