"""lora_anima_measure.py - measure a style-orthogonal LoRA basis from the dataset (no weight training).

Stage 1 of the "measure, then train a tiny core" pipeline. Use it as an sd-scripts network module
with a normal train_network run, so data loading, caching, timestep sampling and loss weighting are
exactly those of your real training:

  --network_module networks.lora_anima_measure
  --network_args "measure_style_refs=['/abs/ref-A.safetensors','/abs/ref-B.safetensors']"
  --optimizer_type AdamW --learning_rate 1e-4 --max_train_steps 300   (lr is irrelevant, see below)

Nothing in the model changes. Each target Linear gets a zero "probe" whose only job is to make its
output require grad; a hook then captures the module's output gradient g and input x on every
backward and accumulates the full-weight gradient sum(g^T x) plus Adafactor-style row/column second
moments. The probe's own gradient is exactly zero, so the optimizer step is a no-op. Backward stops
at the earliest probed block, so a measurement step costs no more than a LoRA training step on the
same modules.

At save time (end of the run, and every --save_every_n_steps/epochs) it writes:
  <name>.safetensors         zero-shot LoRA: dW = -c * truncated SVD of the style-projected,
                             Adafactor-normalized mean gradient. Standard keys; load it anywhere and
                             set the strength by eye (the magnitude is the least certain part).
  <name>-basis.safetensors   per module U (out,k), S (k), V (in,k): the input for lora_anima_core
  <name>-stats.safetensors   (measure_save_stats=true) raw accumulators, so you can re-decompose
                             offline with different settings:  python lora_anima_measure.py --help

network_args (all optional):
  include_patterns / exclude_patterns   module selection, passed to networks.lora_anima. If neither
                         is given, defaults to the 18-module "recipe 5" set: mlp.layer1,
                         cross_attn.v_proj, cross_attn.output_proj in blocks 14-19.
  measure_style_refs     style LoRA file(s); the basis is projected out of their column/row spaces
  measure_rank           directions kept per module in the basis and zero-shot LoRA (default 16)
  measure_fro            per-module sv_fro for the zero-shot LoRA rank (default: use measure_rank)
  measure_precond        adafactor (default: direction an Adam-family optimizer would take) | none
  measure_zs_norm        total ||dW||_F of the zero-shot LoRA over all measured modules (default 1.0;
                         your good bdl / skinny-fox LoRAs have about 0.9-1.4 in the recipe 5 modules)
  measure_zs_match       LoRA file: use its total norm over the same modules instead
  measure_save_stats     true | false (default false; dense fp32 out x in per module, ~0.6 GB for 18)

Use AdamW or SGD for the measurement run; any lr. Optimizers that divide by gradient statistics
see all-zero gradients here; the probe is NaN-guarded, but AdamW/SGD avoid the question.
"""
import ast
import json
import logging
import math
import os
import sys

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)
RECIPE5_INCLUDE = r"blocks[.]1[4-9][.](mlp[.]layer1|cross_attn[.](v_proj|output_proj))"


def _info(msg):
    logger.info(f"[measure] {msg}")


# ---------------------------------------------------------------------------
# small shared helpers
# ---------------------------------------------------------------------------

def _load_sd(path):
    if os.path.splitext(path)[1].lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def _parse_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    s = str(value).strip()
    if s.startswith("["):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, (list, tuple)):
                return [str(x) for x in v]
        except (SyntaxError, ValueError):
            pass
    return [p.strip() for p in s.split(",") if p.strip()]


def _bool(value, default):
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _lora_dW(sd, name):
    """Return (up, down, scale) for one module of a LoRA state dict, or None."""
    for uk, dk in ((".lora_up.weight", ".lora_down.weight"), (".lora_B.weight", ".lora_A.weight")):
        if name + uk in sd and name + dk in sd:
            up = sd[name + uk].double().reshape(sd[name + uk].shape[0], -1)
            down = sd[name + dk].double().reshape(sd[name + dk].shape[0], -1)
            ak = name + ".alpha"
            scale = float(sd[ak].flatten()[0]) / down.shape[0] if ak in sd else 1.0
            return up, down, scale
    return None


def style_bases(ref_sds, name, rtol=1e-6):
    """Orthonormal bases (QL out x kL, QR in x kR, float32) of the refs' dW column/row spaces."""
    Bs, Cs = [], []
    for sd in ref_sds:
        t = _lora_dW(sd, name)
        if t is None:
            continue
        up, down, s = t
        _, Rd = torch.linalg.qr(down.T)
        _, Ru = torch.linalg.qr(up)
        Bs.append(s * up @ Rd.T)
        Cs.append(s * down.T @ Ru.T)

    def basis(blocks):
        if not blocks:
            return None
        Q, R = torch.linalg.qr(torch.cat(blocks, 1))
        Ur, S, _ = torch.linalg.svd(R, full_matrices=False)
        if S.numel() == 0 or S[0] <= 0:
            return None
        return (Q @ Ur[:, S > rtol * S[0]]).float()

    return basis(Bs), basis(Cs)


def lora_norm_over(sd, names):
    tot = 0.0
    for n in names:
        t = _lora_dW(sd, n)
        if t is None:
            continue
        up, down, s = t
        _, Ru = torch.linalg.qr(up)
        _, Rd = torch.linalg.qr(down.T)
        tot += float((s * Ru @ Rd.T).pow(2).sum())
    return math.sqrt(tot)


# ---------------------------------------------------------------------------
# decomposition (shared by the network's save and the offline CLI)
# ---------------------------------------------------------------------------

def decompose(stats, ref_sds, rank=16, fro=None, precond="adafactor", zs_norm=1.0, device=None):
    """stats: name -> dict(G, R, C, n). Returns (basis, zeroshot, report, zero-shot scale)."""
    basis, comps, report = {}, {}, []
    for name, st in stats.items():
        n = max(int(st["n"]), 1)
        dev = device or st["G"].device
        G = st["G"].to(dev, torch.float32) / n
        if precond == "adafactor":
            Rr, Cc = st["R"].to(dev, torch.float32), st["C"].to(dev, torch.float32)
            V = torch.outer(Rr, Cc) / (Rr.sum().clamp_min(1e-30) * n)
            D = G / (V + 1e-12 * V.mean().clamp_min(1e-30)).sqrt()
        elif precond == "none":
            D = G
        else:
            raise ValueError(f"measure_precond must be adafactor|none, got {precond!r}")
        QL, QR = style_bases(ref_sds, name) if ref_sds else (None, None)
        pre = float(D.pow(2).sum())
        if QL is not None:
            QL = QL.to(dev)
            D = D - QL @ (QL.T @ D)
        if QR is not None:
            QR = QR.to(dev)
            D = D - (D @ QR) @ QR.T
        post = float(D.pow(2).sum())
        U, S, Vh = torch.linalg.svd(D, full_matrices=False)
        k = min(rank, S.numel())
        S2 = S.pow(2)
        # sum over steps of ||G_step||^2 equals R.sum(); 1 = every step agrees, 1/n = pure noise
        coherence = float(st["G"].double().pow(2).sum() / (n * float(st["R"].double().sum()) + 1e-30))
        basis[name] = (U[:, :k].cpu().contiguous(), S[:k].cpu().contiguous(), Vh[:k].T.cpu().contiguous())
        kz = k
        if fro is not None:
            c = torch.cumsum(S2, 0) / S2.sum().clamp_min(1e-30)
            kz = min(k, int((c < fro ** 2 - 1e-12).sum()) + 1)
        comps[name] = kz
        report.append(dict(module=name, steps=n, coherence=coherence, style_removed=1 - post / max(pre, 1e-30),
                           top1=float(S2[0] / S2.sum()) if S2.sum() > 0 else 0.0,
                           top4=float(S2[:4].sum() / S2.sum()) if S2.sum() > 0 else 0.0,
                           energy=float(S2[:kz].sum()), zs_rank=kz))
    tot = math.sqrt(sum(r["energy"] for r in report)) or 1.0
    c = zs_norm / tot
    zeroshot = {}
    for name, (U, S, V) in basis.items():
        k = comps[name]
        sq = (c * S[:k]).sqrt()
        zeroshot[name] = (-(U[:, :k] * sq), sq[:, None] * V[:, :k].T, k)  # dW = up @ down = -c U S V^T
    for r in report:
        r["zs_share"] = r["energy"] / tot ** 2
    return basis, zeroshot, report, c


def write_outputs(file, dtype, metadata, basis, zeroshot, report, c, extra_meta):
    from safetensors.torch import save_file

    stem = os.path.splitext(file)[0]
    meta = dict(metadata or {})
    meta = {k: v for k, v in meta.items() if not k.startswith("sshs_")}
    meta.update(extra_meta)
    meta["ss_measure_zs_scale"] = f"{c:.6g}"
    zs = {}
    for name, (up, down, k) in zeroshot.items():
        zs[name + ".lora_up.weight"] = up.to(dtype or torch.float32).contiguous()
        zs[name + ".lora_down.weight"] = down.to(dtype or torch.float32).contiguous()
        zs[name + ".alpha"] = torch.tensor(float(k))
    meta["ss_network_dim"] = str(max(k for _, _, k in zeroshot.values()))
    meta["ss_network_alpha"] = meta["ss_network_dim"]
    save_file(zs, file, metadata=meta)
    bs = {}
    for name, (U, S, V) in basis.items():
        bs[name + ".U"], bs[name + ".S"], bs[name + ".V"] = U.float(), S.float(), V.float()
    bmeta = {k: v for k, v in meta.items() if k.startswith("ss_measure")}
    bmeta["format"] = "lora_anima_measure basis v1: dW_direction = U diag(S) V^T (descent is -dW)"
    save_file(bs, stem + "-basis.safetensors", metadata=bmeta)
    return stem + "-basis.safetensors"


def print_report(report, c):
    _info(f"{'module':<46}{'steps':>6}{'coher':>7}{'style-':>7}{'top1':>6}{'top4':>6}{'zsR':>4}{'zs%':>6}")
    for r in sorted(report, key=lambda r: -r["zs_share"]):
        _info(f"{r['module'][:45]:<46}{r['steps']:>6}{r['coherence']:7.3f}{100 * r['style_removed']:6.1f}%"
              f"{r['top1']:6.2f}{r['top4']:6.2f}{r['zs_rank']:>4}{100 * r['zs_share']:5.1f}%")
    _info("coher = |mean grad|^2 / mean |grad|^2 (1 = every step agrees, 1/steps = pure noise); "
          "style- = share of the direction removed by the style projection; top1/top4 = share of its "
          f"energy in the top 1/4 singular directions. zero-shot scale c = {c:.4g}")


# ---------------------------------------------------------------------------
# sd-scripts network
# ---------------------------------------------------------------------------

class ProbeModule(nn.Module):
    def __init__(self, lora_name, org_module):
        super().__init__()
        if org_module.__class__.__name__ != "Linear":
            raise ValueError(f"{lora_name}: only Linear modules are supported (got {org_module.__class__.__name__})")
        self.lora_name = lora_name
        self._org = [org_module]  # list: keep it out of this module's parameters
        self.out_dim, self.in_dim = org_module.out_features, org_module.in_features
        self.probe = nn.Parameter(torch.zeros(()))
        self.multiplier = 1.0
        self.enabled = True
        self.G = self.R = self.C = None
        self.n = 0

    def apply_to(self):
        org = self._org[0]
        self.org_forward = org.forward
        org.forward = self.forward

    def forward(self, x):
        y = self.org_forward(x)
        if not (self.enabled and torch.is_grad_enabled()):
            return y
        # zero contribution, but makes y require grad so dL/dy exists; NaN-guarded in case an
        # optimizer misbehaves on the all-zero probe gradient
        y = y + torch.nan_to_num(self.probe * 0.0).to(y.dtype)
        xd = x.detach()
        y.register_hook(lambda g, xd=xd: self._accumulate(g, xd))
        return y

    @torch.no_grad()
    def _accumulate(self, g, x):
        dev = g.device
        with torch.autocast(device_type=dev.type, enabled=False):
            g2 = g.reshape(-1, g.shape[-1]).float()
            x2 = x.reshape(-1, x.shape[-1]).to(dev).float()
            Gs = g2.T @ x2  # this backward's full-weight gradient (out x in)
            if self.G is None or self.G.device != dev:
                self.G = torch.zeros(self.out_dim, self.in_dim, device=dev)
                self.R = torch.zeros(self.out_dim, device=dev)
                self.C = torch.zeros(self.in_dim, device=dev)
            self.G += Gs
            Gs2 = Gs.square_()
            self.R += Gs2.sum(1)
            self.C += Gs2.sum(0)
            self.n += 1
        return None

    def stats(self):
        if self.G is None:
            return None
        return {"G": self.G, "R": self.R, "C": self.C, "n": self.n}


class MeasureNetwork(nn.Module):
    def __init__(self, probes, kwargs):
        super().__init__()
        self.unet_loras = probes
        self.text_encoder_loras = []
        self.multiplier = 1.0
        for p in probes:
            self.add_module(p.lora_name, p)
        self.ref_paths = _parse_list(kwargs.get("measure_style_refs"))
        for p in self.ref_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"measure_style_refs file not found: {p}")
        self.rank = int(kwargs.get("measure_rank", 16) or 16)
        self.fro = float(kwargs["measure_fro"]) if kwargs.get("measure_fro") not in (None, "") else None
        self.precond = str(kwargs.get("measure_precond", "adafactor")).lower()
        self.zs_norm = float(kwargs.get("measure_zs_norm", 1.0) or 1.0)
        self.zs_match = str(kwargs.get("measure_zs_match", "") or "").strip()
        if self.zs_match and not os.path.isfile(self.zs_match):
            raise FileNotFoundError(f"measure_zs_match file not found: {self.zs_match}")
        self.save_stats = _bool(kwargs.get("measure_save_stats"), False)
        _info(f"probing {len(probes)} modules; refs={len(self.ref_paths)}; rank={self.rank}; precond={self.precond}")

    # --- API used by train_network
    def set_multiplier(self, multiplier):
        self.multiplier = multiplier

    def set_enabled(self, is_enabled):
        for p in self.unet_loras:
            p.enabled = is_enabled

    def apply_to(self, text_encoders, unet, apply_text_encoder=True, apply_unet=True):
        if not apply_unet:
            raise ValueError("lora_anima_measure measures DiT modules; do not use --network_train_text_encoder_only")
        for p in self.unet_loras:
            p.apply_to()

    def prepare_optimizer_params_with_multiple_te_lrs(self, text_encoder_lr, unet_lr, default_lr):
        self.requires_grad_(True)
        lr = unet_lr if unet_lr is not None else default_lr
        return [{"params": [p.probe for p in self.unet_loras], "lr": lr}], ["probes (zero gradient)"]

    def prepare_optimizer_params(self, text_encoder_lr, unet_lr, default_lr=None):
        return self.prepare_optimizer_params_with_multiple_te_lrs(text_encoder_lr, unet_lr, default_lr)

    def enable_gradient_checkpointing(self):
        pass

    def prepare_grad_etc(self, text_encoder, unet):
        self.requires_grad_(True)

    def on_epoch_start(self, text_encoder, unet):
        self.train()

    def get_trainable_params(self):
        return self.parameters()

    def is_mergeable(self):
        return False

    def load_weights(self, file):
        raise ValueError("lora_anima_measure has no weights to load")

    def collect_stats(self):
        return {p.lora_name: s for p in self.unet_loras if (s := p.stats()) is not None}

    def save_weights(self, file, dtype, metadata):
        stats = self.collect_stats()
        if not stats:
            _info("no gradients measured yet; nothing written")
            return
        ref_sds = [_load_sd(p) for p in self.ref_paths]
        zs_norm = self.zs_norm
        if self.zs_match:
            zs_norm = lora_norm_over(_load_sd(self.zs_match), list(stats))
            _info(f"zero-shot norm matched to {os.path.basename(self.zs_match)}: {zs_norm:.4f}")
        basis, zeroshot, report, c = decompose(stats, ref_sds, self.rank, self.fro, self.precond, zs_norm)
        extra = {
            "ss_measure_steps": str(max(s["n"] for s in stats.values())),
            "ss_measure_refs": json.dumps([os.path.basename(p) for p in self.ref_paths]),
            "ss_measure_precond": self.precond,
            "ss_measure_rank": str(self.rank),
            "ss_measure_zs_norm": f"{zs_norm:.6g}",
        }
        bpath = write_outputs(file, dtype, metadata, basis, zeroshot, report, c, extra)
        if self.save_stats:
            from safetensors.torch import save_file

            raw = {}
            for name, s in stats.items():
                raw[name + ".G"], raw[name + ".R"], raw[name + ".C"] = s["G"].cpu(), s["R"].cpu(), s["C"].cpu()
                raw[name + ".n"] = torch.tensor(float(s["n"]))
            save_file(raw, os.path.splitext(file)[0] + "-stats.safetensors", metadata=extra)
        print_report(report, c)
        _info(f"wrote zero-shot LoRA {file} and basis {bpath}")


def _build(kwargs, unet, text_encoders, vae):
    from networks import lora_anima

    kw = dict(kwargs)
    if not kw.get("include_patterns") and not kw.get("exclude_patterns"):
        kw["exclude_patterns"] = "['.*']"
        kw["include_patterns"] = f"['{RECIPE5_INCLUDE}']"
        _info("no include/exclude patterns given: probing the recipe-5 set (blocks 14-19 mlp.layer1, "
              "cross_attn.v_proj, cross_attn.output_proj)")
    base = lora_anima.create_network(1.0, 1, 1.0, vae, text_encoders or [], unet, **kw)
    probes = [ProbeModule(l.lora_name, l.org_module) for l in base.unet_loras]
    if not probes:
        raise RuntimeError("module selection matched no DiT Linear modules")
    return probes


def create_network(multiplier, network_dim, network_alpha, vae, text_encoders, unet, neuron_dropout=None, **kwargs):
    return MeasureNetwork(_build(kwargs, unet, text_encoders, vae), kwargs)


def create_network_from_weights(*args, **kwargs):
    raise ValueError("lora_anima_measure cannot be created from weights (use it without --dim_from_weights)")


# ---------------------------------------------------------------------------
# offline re-decomposition from a -stats file
# ---------------------------------------------------------------------------

def _cli():
    import argparse

    ap = argparse.ArgumentParser(description="Re-decompose saved measurement stats with different settings.")
    ap.add_argument("stats", help="<name>-stats.safetensors written with measure_save_stats=true")
    ap.add_argument("-o", "--output", required=True, help="zero-shot LoRA path (basis goes next to it)")
    ap.add_argument("--style-refs", nargs="*", default=[])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--fro", type=float)
    ap.add_argument("--precond", default="adafactor", choices=["adafactor", "none"])
    ap.add_argument("--zs-norm", type=float, default=1.0)
    ap.add_argument("--zs-match")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raw = _load_sd(a.stats)
    names = sorted({k.rsplit(".", 1)[0] for k in raw})
    stats = {n: {"G": raw[n + ".G"], "R": raw[n + ".R"], "C": raw[n + ".C"], "n": int(raw[n + ".n"])} for n in names}
    refs = [_load_sd(p) for p in a.style_refs]
    zs_norm = lora_norm_over(_load_sd(a.zs_match), names) if a.zs_match else a.zs_norm
    basis, zeroshot, report, c = decompose(stats, refs, a.rank, a.fro, a.precond, zs_norm, device=torch.device(a.device))
    extra = {"ss_measure_refs": json.dumps([os.path.basename(p) for p in a.style_refs]), "ss_measure_precond": a.precond,
             "ss_measure_rank": str(a.rank), "ss_measure_zs_norm": f"{zs_norm:.6g}", "ss_measure_from_stats": os.path.basename(a.stats)}
    bpath = write_outputs(a.output, torch.float32, {}, basis, zeroshot, report, c, extra)
    print_report(report, c)
    print(f"wrote {a.output} and {bpath}")


if __name__ == "__main__":
    _cli()
