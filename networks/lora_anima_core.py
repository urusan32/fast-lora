"""lora_anima_core.py - train only a tiny r x r core inside a measured, style-orthogonal basis.

Stage 2 of the "measure, then train a tiny core" pipeline. Each module's update is

    dW = U R V^T        U (out x k), V (in x k): frozen, from lora_anima_measure's -basis file
                        R (k x k): the only trainable parameters (k^2 per module)

U and V are already orthogonal to the style subspace, so every R is style-orthogonal by
construction: no projection, no hooks, no style refs needed here. Only the modules present in the
basis file get adapters, so backward stops at the earliest of them.

  --network_module networks.lora_anima_core
  --network_dim 4                                   (core rank k per module, capped by the basis)
  --network_args "core_basis=/abs/path/name-basis.safetensors"

Saved files are ordinary LoRAs (lora_up = U R, lora_down = V^T, alpha = k), loadable anywhere,
including by --network_weights here (R is recovered exactly as U^T dW V).

network_args (all optional except core_basis):
  core_basis   the -basis.safetensors from lora_anima_measure (REQUIRED)
  core_rank    rank per module (default --network_dim)
  core_fro     per-module sv_fro on the basis singular values; rank = min(this, core_rank)
  core_init    zero (default) | zeroshot: start from the measured direction, scaled like the zero-shot
               LoRA (core_zs_norm, default 1.0 total over all modules)
  core_zs_norm see core_init
"""
import logging
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _info(msg):
    logger.info(f"[core] {msg}")


def load_basis(path):
    from safetensors.torch import load_file

    raw = load_file(path)
    out = {}
    for k in raw:
        if k.endswith(".U"):
            n = k[:-2]
            out[n] = (raw[n + ".U"].float(), raw[n + ".S"].float(), raw[n + ".V"].float())
    if not out:
        raise ValueError(f"{path}: no basis entries (expected <module>.U/.S/.V tensors from lora_anima_measure)")
    return out


class CoreModule(nn.Module):
    def __init__(self, lora_name, org_module, U, V, R0):
        super().__init__()
        if org_module.__class__.__name__ != "Linear":
            raise ValueError(f"{lora_name}: only Linear modules are supported")
        if U.shape[0] != org_module.out_features or V.shape[0] != org_module.in_features:
            raise ValueError(f"{lora_name}: basis shapes U{tuple(U.shape)} V{tuple(V.shape)} don't match "
                             f"Linear({org_module.in_features}->{org_module.out_features}) (wrong base model?)")
        self.lora_name = lora_name
        self._org = [org_module]
        self.register_buffer("U", U.contiguous())  # out x k
        self.register_buffer("Vt", V.T.contiguous())  # k x in
        self.R = nn.Parameter(R0.clone())
        self.k = U.shape[1]
        self.multiplier = 1.0
        self.enabled = True

    def apply_to(self):
        org = self._org[0]
        self.org_forward = org.forward
        org.forward = self.forward

    def forward(self, x):
        y = self.org_forward(x)
        if not self.enabled or self.multiplier == 0:
            return y
        h = F.linear(x, self.Vt.to(x.dtype))
        h = F.linear(h, self.R.to(h.dtype))
        return y + F.linear(h, self.U.to(h.dtype)) * self.multiplier

    def to_lora(self):
        """(lora_up, lora_down, alpha) with dW = up @ down, alpha = k (scale 1)."""
        up = self.U.float() @ self.R.detach().float()
        return up, self.Vt.float(), float(self.k)


class CoreNetwork(nn.Module):
    def __init__(self, modules):
        super().__init__()
        self.unet_loras = modules
        self.text_encoder_loras = []
        self.multiplier = 1.0
        for m in modules:
            self.add_module(m.lora_name, m)

    def set_multiplier(self, multiplier):
        self.multiplier = multiplier
        for m in self.unet_loras:
            m.multiplier = multiplier

    def set_enabled(self, is_enabled):
        for m in self.unet_loras:
            m.enabled = is_enabled

    def apply_to(self, text_encoders, unet, apply_text_encoder=True, apply_unet=True):
        if not apply_unet:
            raise ValueError("lora_anima_core trains DiT modules; do not use --network_train_text_encoder_only")
        for m in self.unet_loras:
            m.apply_to()
        n = sum(m.R.numel() for m in self.unet_loras)
        _info(f"{len(self.unet_loras)} modules, {n:,} trainable core parameters")

    def prepare_optimizer_params_with_multiple_te_lrs(self, text_encoder_lr, unet_lr, default_lr):
        self.requires_grad_(True)
        lr = unet_lr if unet_lr is not None else default_lr
        return [{"params": [m.R for m in self.unet_loras], "lr": lr}], ["unet core"]

    def prepare_optimizer_params(self, text_encoder_lr, unet_lr, default_lr=None):
        return self.prepare_optimizer_params_with_multiple_te_lrs(text_encoder_lr, unet_lr, default_lr)

    def enable_gradient_checkpointing(self):
        pass

    def prepare_grad_etc(self, text_encoder, unet):
        self.requires_grad_(True)

    def on_epoch_start(self, text_encoder, unet):
        self.train()

    def get_trainable_params(self):
        return [m.R for m in self.unet_loras]

    def is_mergeable(self):
        return False

    def lora_state_dict(self, dtype=None):
        sd = {}
        for m in self.unet_loras:
            up, down, alpha = m.to_lora()
            sd[m.lora_name + ".lora_up.weight"] = up.to(dtype or torch.float32).cpu().contiguous()
            sd[m.lora_name + ".lora_down.weight"] = down.to(dtype or torch.float32).cpu().contiguous()
            sd[m.lora_name + ".alpha"] = torch.tensor(alpha)
        return sd

    def save_weights(self, file, dtype, metadata):
        sd = self.lora_state_dict(dtype)
        meta = dict(metadata or {})
        meta["ss_network_module"] = "networks.lora_anima_core (saved as a standard LoRA)"
        meta["ss_core_params"] = str(sum(m.R.numel() for m in self.unet_loras))
        if os.path.splitext(file)[1] == ".safetensors":
            from safetensors.torch import save_file

            try:
                from library import train_util

                h, lh = train_util.precalculate_safetensors_hashes(sd, meta)
                meta["sshs_model_hash"], meta["sshs_legacy_hash"] = h, lh
            except Exception:
                pass
            save_file(sd, file, meta)
        else:
            torch.save(sd, file)

    def load_weights(self, file):
        """Load a standard LoRA (e.g. one this network saved) and recover R = U^T dW V."""
        if os.path.splitext(file)[1] == ".safetensors":
            from safetensors.torch import load_file

            sd = load_file(file)
        else:
            sd = torch.load(file, map_location="cpu", weights_only=True)
        loaded, missing = 0, []
        with torch.no_grad():
            for m in self.unet_loras:
                uk, dk, ak = m.lora_name + ".lora_up.weight", m.lora_name + ".lora_down.weight", m.lora_name + ".alpha"
                if uk not in sd or dk not in sd:
                    missing.append(m.lora_name)
                    continue
                up, down = sd[uk].float(), sd[dk].float().reshape(sd[dk].shape[0], -1)
                scale = float(sd[ak].flatten()[0]) / down.shape[0] if ak in sd else 1.0
                U, Vt = m.U.float().cpu(), m.Vt.float().cpu()
                R = (U.T @ up) @ (down @ Vt.T) * scale  # U^T dW V
                m.R.copy_(R.to(m.R.dtype))
                loaded += 1
        _info(f"loaded {loaded}/{len(self.unet_loras)} modules from {os.path.basename(file)}"
              + (f" (missing: {missing[0]} ...)" if missing else ""))
        return {"loaded": loaded, "missing": missing}


def create_network(multiplier, network_dim, network_alpha, vae, text_encoders, unet, neuron_dropout=None, **kwargs):
    path = str(kwargs.get("core_basis", "") or "").strip()
    if not path:
        raise ValueError("lora_anima_core requires core_basis=<name>-basis.safetensors (from lora_anima_measure)")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"core_basis file not found: {path}")
    basis = load_basis(path)
    rank = int(kwargs.get("core_rank", 0) or network_dim or 4)
    fro = float(kwargs["core_fro"]) if kwargs.get("core_fro") not in (None, "") else None
    init = str(kwargs.get("core_init", "zero")).lower()
    if init not in ("zero", "zeroshot"):
        raise ValueError(f"core_init must be zero|zeroshot, got {init!r}")
    zs_norm = float(kwargs.get("core_zs_norm", 1.0) or 1.0)

    linears = {"lora_unet_" + n.replace(".", "_"): m for n, m in unet.named_modules() if m.__class__.__name__ == "Linear"}
    missing = [n for n in basis if n not in linears]
    if missing:
        raise ValueError(f"{len(missing)} basis module(s) not found in this model (first: {missing[0]}); wrong base model?")

    chosen = {}
    for name, (U, S, V) in basis.items():
        k = min(rank, S.numel())
        if fro is not None:
            S2 = S.pow(2)
            c = torch.cumsum(S2, 0) / S2.sum().clamp_min(1e-30)
            k = min(k, int((c < fro ** 2 - 1e-12).sum()) + 1)
        chosen[name] = max(1, k)
    c = 0.0
    if init == "zeroshot":
        tot = math.sqrt(sum(float(basis[n][1][:k].pow(2).sum()) for n, k in chosen.items())) or 1.0
        c = zs_norm / tot
    modules = []
    for name, (U, S, V) in sorted(basis.items()):
        k = chosen[name]
        R0 = torch.diag(-c * S[:k]) if init == "zeroshot" else torch.zeros(k, k)
        modules.append(CoreModule(name, linears[name], U[:, :k], V[:, :k], R0))
    _info(f"basis {os.path.basename(path)}: {len(modules)} modules, ranks "
          f"{sorted(set(chosen.values()))}, init={init}")
    return CoreNetwork(modules)


def create_network_from_weights(*args, **kwargs):
    raise ValueError("lora_anima_core cannot be created from weights alone; pass core_basis and use --network_weights to resume")
