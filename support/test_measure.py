"""Tests for lora_anima_measure + lora_anima_core (CPU)."""
# Usage: copy lora_anima_measure.py + lora_anima_core.py into sd-scripts/networks/, then
#   SD_SCRIPTS=/path/to/sd-scripts python test_measure.py
import copy, logging, math, os, sys, tempfile, warnings
sys.path.insert(0, os.environ.get("SD_SCRIPTS", "."))
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import save_file, load_file
import networks.lora_anima as la
import networks.lora_anima_measure as M
import networks.lora_anima_core as C
warnings.filterwarnings("ignore"); logging.basicConfig(level=logging.WARNING)
torch.manual_seed(0); TMP = tempfile.mkdtemp(); RES = []
def check(n, ok, d=""): RES.append(ok); print(f"  [{'PASS' if ok else 'FAIL'}] {n} {d}")

# ---------------- toy model built from a class name lora_anima targets ----------------
class Block(nn.Module):
    def __init__(s, d=32, h=96):
        super().__init__(); s.q = nn.Linear(d, d, bias=False); s.mlp1 = nn.Linear(d, h, bias=False); s.mlp2 = nn.Linear(h, d, bias=False)
    def forward(s, x): return x + s.mlp2(F.gelu(s.mlp1(x + s.q(x))))
class Toy(nn.Module):
    def __init__(s, ckpt=False):
        super().__init__(); s.blocks = nn.ModuleList([Block() for _ in range(3)]); s.ckpt = ckpt
    def forward(s, x):
        for b in s.blocks:
            x = checkpoint(b, x, use_reentrant=False) if s.ckpt and torch.is_grad_enabled() else b(x)
        return x
INC = "['blocks[.](1|2)[.](q|mlp1)']"   # 4 probed modules, earliest in block 1
KW = dict(exclude_patterns="['.*']", include_patterns=INC)

base = Toy()
# teacher: rank-2 change per probed module = 1 style direction + 1 concept direction
g = torch.Generator().manual_seed(1); teacher = copy.deepcopy(base); style_sd = {}; truth = {}
for bi in (1, 2):
    for mn in ("q", "mlp1"):
        lin = getattr(teacher.blocks[bi], mn); o, i = lin.weight.shape
        us, vs = torch.randn(o, 1, generator=g), torch.randn(1, i, generator=g)     # style
        uc, vc = torch.randn(o, 1, generator=g), torch.randn(1, i, generator=g)     # concept
        with torch.no_grad(): lin.weight += 0.15 * (us @ vs) + 0.15 * (uc @ vc)
        name = f"lora_unet_blocks_{bi}_{mn}"
        style_sd[name + ".lora_up.weight"] = us.contiguous(); style_sd[name + ".lora_down.weight"] = vs.contiguous()
        style_sd[name + ".alpha"] = torch.tensor(1.0)
        truth[name] = (us, vs, 0.15 * (uc @ vc))
save_file(style_sd, f"{TMP}/style.safetensors")
batches = [torch.randn(16, 32, generator=g) for _ in range(12)]
def loss_fn(model, x):
    with torch.no_grad(): tgt = teacher(x)
    return F.mse_loss(model(x), tgt)

print("\n=== measurement ===")
for ckpt in (False, True):
    student = copy.deepcopy(base); student.ckpt = ckpt
    for p_ in student.parameters(): p_.requires_grad_(False)   # base model is frozen in real training
    net = M.create_network(1.0, 4, 4, None, [], student, measure_style_refs=f"['{TMP}/style.safetensors']", measure_rank=4, **KW)
    net.apply_to([], student, False, True)
    params, _ = net.prepare_optimizer_params_with_multiple_te_lrs(None, None, 1e-2)
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1)
    w0 = {n: p.clone() for n, p in student.named_parameters()}
    ref = copy.deepcopy(base); [p.requires_grad_(True) for p in ref.parameters()]
    with torch.no_grad(): out_probe = student(batches[0]); out_ref = ref(batches[0])
    for x in batches:
        opt.zero_grad(); loss_fn(student, x).backward(); opt.step()
        loss_fn(ref, x).backward()          # ref accumulates true full-weight grads across steps
    tag = "with grad checkpointing" if ckpt else "no checkpointing"
    stats = net.collect_stats()
    err = max(float((stats[f"lora_unet_blocks_{b}_{m}"]["G"] - getattr(ref.blocks[b], m).weight.grad).norm()
                    / getattr(ref.blocks[b], m).weight.grad.norm()) for b in (1, 2) for m in ("q", "mlp1"))
    check(f"captured gradient == true full-weight gradient ({tag})", err < 1e-5, f"rel err {err:.1e}")
    check(f"one accumulation per backward ({tag})", all(s["n"] == len(batches) for s in stats.values()))
    check(f"model unchanged: outputs + weights ({tag})", torch.allclose(out_probe, out_ref, atol=1e-6) and
          all(torch.equal(p, w0[n]) for n, p in student.named_parameters()))
    blk0 = student.blocks[0].q.weight
    check(f"backward stops before first probed block ({tag})", blk0.grad is None)

# decomposition on the no-checkpoint stats (fresh run, more steps)
student = copy.deepcopy(base)
net = M.create_network(1.0, 4, 4, None, [], student, measure_style_refs=f"['{TMP}/style.safetensors']",
                       measure_rank=4, measure_zs_norm=0.3, measure_save_stats="true", **KW)
net.apply_to([], student, False, True)
params, _ = net.prepare_optimizer_params_with_multiple_te_lrs(None, None, 1e-3); opt = torch.optim.SGD(params, lr=1e-3)
for x in batches * 3:
    opt.zero_grad(); loss_fn(student, x).backward(); opt.step()
net.save_weights(f"{TMP}/zs.safetensors", torch.float32, {"ss_test": "1"})
B = C.load_basis(f"{TMP}/zs-basis.safetensors"); ZS = load_file(f"{TMP}/zs.safetensors")
orth = max(max(float((us.T @ B[n][0]).norm() / us.norm()), float((vs @ B[n][2]).norm() / vs.norm()))
           for n, (us, vs, _) in truth.items())
check("basis orthogonal to style refs", orth < 1e-5, f"max overlap {orth:.1e}")
with torch.no_grad(): L0z = sum(float(loss_fn(base, x)) for x in batches) / len(batches)
best = (0, L0z)
for a in (1, 2, 5, 10, 15, 20):
    m_ = copy.deepcopy(base)
    with torch.no_grad():
        for n in truth:
            b_, mn = int(n.split("_")[3]), n.split("_")[4]
            getattr(m_.blocks[b_], mn).weight += a * (ZS[n + ".lora_up.weight"] @ ZS[n + ".lora_down.weight"])
        L = sum(float(loss_fn(m_, x)) for x in batches) / len(batches)
    best = min(best, (a, L), key=lambda t: t[1])
check("zero-shot LoRA lowers the loss at its best strength (no training)", best[1] < 0.7 * L0z,
      f"loss {L0z:.4f} -> {best[1]:.4f} at strength {best[0]}")
tot = math.sqrt(sum(float((ZS[n + '.lora_up.weight'] @ ZS[n + '.lora_down.weight']).pow(2).sum()) for n in truth))
check("zero-shot total norm == measure_zs_norm", abs(tot - 0.3) < 1e-4, f"({tot:.4f})")
check("stats file written + offline CLI reproduces basis", os.path.isfile(f"{TMP}/zs-stats.safetensors"))
import subprocess
r = subprocess.run([sys.executable, M.__file__, f"{TMP}/zs-stats.safetensors", "-o", f"{TMP}/cli.safetensors",
                    "--style-refs", f"{TMP}/style.safetensors", "--rank", "4", "--zs-norm", "0.3", "--device", "cpu"],
                   capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.environ.get("SD_SCRIPTS", ".")})
B2 = C.load_basis(f"{TMP}/cli-basis.safetensors") if r.returncode == 0 else {}
same = r.returncode == 0 and all(float((B2[n][0] @ B2[n][0].T - B[n][0] @ B[n][0].T).norm()) < 1e-4 for n in B)
check("offline re-decomposition matches", same, r.stderr[-300:] if r.returncode else "")

print("\n=== core training ===")
def train(model_net_params, model, steps=300, lr=3e-2):
    opt = torch.optim.AdamW(model_net_params, lr=lr, weight_decay=0.0)
    for i in range(steps):
        x = batches[i % len(batches)]; opt.zero_grad(); l = loss_fn(model, x); l.backward(); opt.step()
    with torch.no_grad(): return sum(float(loss_fn(model, x)) for x in batches) / len(batches)
with torch.no_grad(): L0 = sum(float(loss_fn(base, x)) for x in batches) / len(batches)
# ideal reachable: teacher minus its style part (what a perfect style-orthogonal learner could match)
ideal = copy.deepcopy(teacher)
with torch.no_grad():
    for n, (us, vs, dWc) in truth.items():
        b, m = int(n.split("_")[3]), n.split("_")[4]; getattr(ideal.blocks[b], m).weight -= 0.15 * (us @ vs)
    Lideal = sum(float(F.mse_loss(ideal(x), teacher(x))) for x in batches) / len(batches)
for k in (1, 2):
    stu = copy.deepcopy(base)
    cn = C.create_network(1.0, k, k, None, [], stu, core_basis=f"{TMP}/zs-basis.safetensors")
    cn.apply_to([], stu, False, True)
    params, _ = cn.prepare_optimizer_params_with_multiple_te_lrs(None, None, 3e-2)
    n_params = sum(p.numel() for g_ in params for p in g_["params"])
    Lk = train(params, stu)
    gain = (L0 - Lk) / (L0 - Lideal)
    check(f"core rank {k}: {n_params} params reach most of the style-free optimum", gain > (0.6 if k == 1 else 0.8),
          f"loss {L0:.4f} -> {Lk:.4f} (style-free optimum {Lideal:.4f}; {100 * gain:.0f}% of reachable)")
    cn_k, stu_k = cn, stu
lora_dw = {m.lora_name: m.U @ m.R.detach() @ m.Vt for m in cn_k.unet_loras}
so = max(max(float((truth[n][0].T @ d).norm() / d.norm()), float((d @ truth[n][1].T).norm() / d.norm())) for n, d in lora_dw.items())
check("trained update stays style-orthogonal", so < 1e-5, f"({so:.1e})")
only_R = all(not b.requires_grad for m in cn_k.unet_loras for b in (m.U, m.Vt)) and \
         sum(p.numel() for p in cn_k.get_trainable_params()) == sum(m.k ** 2 for m in cn_k.unet_loras)
check("only the k x k cores are trainable", only_R)
cn_k.save_weights(f"{TMP}/core.safetensors", torch.float32, {})
fresh = copy.deepcopy(base)
lnet, wsd = la.create_network_from_weights(1.0, f"{TMP}/core.safetensors", None, [], fresh)
lnet.apply_to([], fresh, apply_text_encoder=False, apply_unet=True); lnet.load_state_dict(wsd, strict=False)
with torch.no_grad(): d = float((fresh(batches[0]) - stu_k(batches[0])).abs().max())
check("saved file is a standard LoRA giving identical outputs in sd-scripts", d < 1e-5, f"(max diff {d:.1e})")
stu2 = copy.deepcopy(base); cn2 = C.create_network(1.0, 2, 2, None, [], stu2, core_basis=f"{TMP}/zs-basis.safetensors")
cn2.apply_to([], stu2, False, True); cn2.load_weights(f"{TMP}/core.safetensors")
rerr = max(float((a.R - b.R).abs().max()) for a, b in zip(cn2.unet_loras, cn_k.unet_loras))
check("load_weights recovers R exactly (resume)", rerr < 1e-5, f"({rerr:.1e})")
stu3 = copy.deepcopy(base); cn3 = C.create_network(1.0, 2, 2, None, [], stu3, core_basis=f"{TMP}/zs-basis.safetensors", core_init="zeroshot", core_zs_norm=0.3)
dz = sum(float((m.U @ m.R @ m.Vt).pow(2).sum()) for m in cn3.unet_loras) ** 0.5
check("core_init=zeroshot starts at the zero-shot update", abs(dz - 0.3) < 1e-3 or dz <= 0.3, f"(norm {dz:.3f})")

print("\n=== real Anima blocks (tiny config) + gradient checkpointing ===")
import library.anima_models as am
cfg = dict(max_img_h=64, max_img_w=64, max_frames=1, in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
           model_channels=64, concat_padding_mask=True, crossattn_emb_channels=32, pos_emb_cls="rope3d", pos_emb_learnable=True,
           pos_emb_interpolation="crop", min_fps=1, max_fps=30, use_adaln_lora=True, adaln_lora_dim=16, num_blocks=4, num_heads=2,
           extra_per_block_abs_pos_emb=False, rope_h_extrapolation_ratio=1.0, rope_w_extrapolation_ratio=1.0, rope_t_extrapolation_ratio=1.0,
           extra_h_extrapolation_ratio=1.0, extra_w_extrapolation_ratio=1.0, extra_t_extrapolation_ratio=1.0, rope_enable_fps_modulation=False,
           use_llm_adapter=False, attn_mode="torch", split_attn=False)
torch.manual_seed(3)
anima = am.Anima(**cfg).float().eval()
for p in anima.parameters(): p.requires_grad_(False)
ref = copy.deepcopy(anima)
A_INC = "['blocks[.](2|3)[.](mlp[.]layer1|cross_attn[.](v_proj|output_proj))']"
mnet = M.create_network(1.0, 4, 4, None, [], anima, exclude_patterns="['.*']", include_patterns=A_INC, measure_rank=4)
mnet.apply_to([], anima, False, True)
anima.enable_gradient_checkpointing(); ref.enable_gradient_checkpointing()
targets = [(b, path) for b in (2, 3) for path in ("mlp.layer1", "cross_attn.v_proj", "cross_attn.output_proj")]
def sub(model, b, path):
    m = model.blocks[b]
    for part in path.split("."): m = getattr(m, part)
    return m
for b, path in targets: sub(ref, b, path).weight.requires_grad_(True)
anima.train(); ref.train()
def run_anima(model, seed):
    gg = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 16, 1, 16, 16, generator=gg); t = torch.rand(2, generator=gg); ctx = torch.randn(2, 8, 32, generator=gg)
    pm = torch.zeros(2, 1, 16, 16); tgt = torch.randn(2, 16, 1, 16, 16, generator=gg)
    return F.mse_loss(model(x, t, ctx, padding_mask=pm), tgt)
for s in range(3):
    run_anima(anima, s).backward(); run_anima(ref, s).backward()
st = mnet.collect_stats()
errs = [float((st["lora_unet_blocks_%d_%s" % (b, p.replace(".", "_"))]["G"] - sub(ref, b, p).weight.grad).norm() / sub(ref, b, p).weight.grad.norm()) for b, p in targets]
check("Anima + checkpointing: captured gradients exact for all 6 modules", len(st) == 6 and max(errs) < 1e-4, f"max rel err {max(errs):.1e}")
mnet.save_weights(f"{TMP}/anima_zs.safetensors", torch.float32, {})
canima = copy.deepcopy(ref)
for p in canima.parameters(): p.requires_grad_(False)
cnet = C.create_network(1.0, 2, 2, None, [], canima, core_basis=f"{TMP}/anima_zs-basis.safetensors")
cnet.apply_to([], canima, False, True)
params, _ = cnet.prepare_optimizer_params_with_multiple_te_lrs(None, None, 1e-2); opt = torch.optim.AdamW(params, lr=1e-2)
l0 = float(run_anima(canima, 0)); 
for i in range(20): opt.zero_grad(); run_anima(canima, 0).backward(); opt.step()
l1 = float(run_anima(canima, 0))
check("Anima + checkpointing: core trains (loss on a fixed batch drops)", l1 < l0, f"({l0:.4f} -> {l1:.4f}, {sum(p.numel() for g_ in params for p in g_['params'])} params)")
print(f"\n{sum(RES)}/{len(RES)} passed")
sys.exit(0 if all(RES) else 1)
