"""lora_anima_ortho.py - drop-in sd-scripts network module for STYLE-ORTHOGONAL Anima LoRA training.

Install: copy this file into your sd-scripts checkout's `networks/` directory, then train with:

  --network_module networks.lora_anima_ortho
  --network_args "ortho_style_refs=['/abs/path/urusan-reg-AB10-01.safetensors','/abs/path/urusan-reg-AB10-01-rerun.safetensors']"

Mechanism: every LoRA module's forward is wrapped so that, before each forward pass, its
lora_up / lora_down weights are projected out of the column/row space spanned by the style
reference LoRAs (same math as lora-RnD `style_debias.py --mode reachable` and as
make_small_debiased.py). Since the optimizer can only move weights at feasible (projected)
points and every checkpoint save re-projects, the trained LoRA is style-debiased *by
construction* - no post-hoc debias step, no 6-60x strength penalty. Works with any
optimizer (Prodigy included) because it never touches the training loop.

Extra network_args (all optional):
  ortho_style_refs   list or comma-separated string of style LoRA .safetensors paths (REQUIRED)
  ortho_init_from    path to an existing LoRA to initialize from (e.g. a debiased candidate);
                     weights are copied in, alphas/scales restored, and immediately projected
  ortho_sides        both | up | down   (which sides to project; default both)
  ortho_reach_k      0 (default, exact full subspace) or int: approximate the ref subspace
                     with a top-k randomized range finder (saves VRAM: k=64 -> ~1/4 memory)

VRAM cost of full (k = sum of ref ranks per module, e.g. 2x128=256) projections is roughly
2 * (in_dim + out_dim) * k * dtype_bytes summed over modules (~0.5-1.5 GB typical). Use
ortho_reach_k or a single ref to cut it.

Verified against sd-scripts commit 706a95edd00d795c8f7c0f59e93b1ada1f704f3f (networks.lora_anima).
"""
import ast
import os

import torch

try:
    from networks.lora_anima import create_network as _base_create_network
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "lora_anima_ortho.py must live inside an sd-scripts checkout (networks/ directory) "
        "so that `networks.lora_anima` is importable. Original error: %s" % e
    )


# ---------------------------------------------------------------------------
# pure-torch core (no sd-scripts deps; unit-testable on CPU)
# ---------------------------------------------------------------------------

def load_ref_sd(path):
    if os.path.splitext(path)[1] == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path)
    return torch.load(path, map_location="cpu")


def _flatten2(t):
    """(out, r) or (out, r, 1, 1) -> (out, r); (r, in) or (r, in, kh, kw) -> (r, in*kh*kw)."""
    return t.reshape(t.shape[0], -1)


def build_projection(ref_sds, lora_name, sides="both", reach_k=0, generator=None):
    """Build (QL, QR) orthonormal bases for the style subspace of one module.

    QL: (out_dim, k1) basis of the concatenated ref lora_up column space.
    QR: (in_dim_flat, k2) basis of the concatenated ref lora_down row space.
    Returns (None, None) if no ref has this module.
    """
    ups, downs = [], []
    for sd in ref_sds:
        uk, dk = lora_name + ".lora_up.weight", lora_name + ".lora_down.weight"
        if uk in sd:
            ups.append(_flatten2(sd[uk].float()))
        if dk in sd:
            downs.append(_flatten2(sd[dk].float()))

    QL = QR = None
    if sides in ("both", "up") and ups:
        U = torch.cat(ups, dim=1)  # (out, k)
        QL, _ = _range_finder(U, reach_k, generator)
    if sides in ("both", "down") and downs:
        D = torch.cat(downs, dim=0)  # (k, in)
        QR, _ = _range_finder(D.T, reach_k, generator)
    return QL, QR


def _range_finder(M, k, generator=None):
    """Orthonormal basis of M's column space; randomized top-k if k > 0."""
    M = M.contiguous()
    if k and k > 0 and k < M.shape[1]:
        omega = torch.randn(M.shape[1], k + 8, generator=generator)
        M = M @ omega
    Q, _ = torch.linalg.qr(M)
    # drop numerically-zero columns (rank-deficient refs)
    col_norms = Q.norm(dim=0)
    keep = col_norms > 1e-6 * (col_norms.max() + 1e-12)
    return Q[:, keep], keep


def project_up(up, QL):
    """In-place-ish projection of up (any shape, first dim = out) against QL. Returns new tensor."""
    u2 = _flatten2(up)
    return u2 - QL @ (QL.T @ u2)


def project_down(down, QR):
    d2 = _flatten2(down)
    return d2 - (d2 @ QR) @ QR.T


def project_module(lora, proj, sides):
    """Project a LoRA module's weights in place. proj = (QL, QR) fp32 CPU tensors (or None)."""
    QL, QR = proj
    with torch.no_grad():
        if sides in ("both", "up") and QL is not None:
            up = lora.lora_up.weight
            QLd = QL.to(device=up.device, dtype=up.dtype)
            u2 = _flatten2(up)
            u2.copy_(project_up(u2, QLd).to(up.dtype))
        if sides in ("both", "down") and QR is not None:
            down = lora.lora_down.weight
            QRd = QR.to(device=down.device, dtype=down.dtype)
            d2 = _flatten2(down)
            d2.copy_(project_down(d2, QRd).to(down.dtype))


# ---------------------------------------------------------------------------
# sd-scripts glue
# ---------------------------------------------------------------------------

def _parse_refs(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    s = str(value).strip()
    if s.startswith("["):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [str(v) for v in parsed]
        except (SyntaxError, ValueError):
            pass
    return [p.strip() for p in s.split(",") if p.strip()]


def _init_from_file(lora, path_sd, lora_name, verbose=False):
    """Copy weights/alpha from a LoRA file directly into a LoRA module. Returns True if copied."""
    uk, dk, ak = lora_name + ".lora_up.weight", lora_name + ".lora_down.weight", lora_name + ".alpha"
    up_w, down_w = path_sd.get(uk), path_sd.get(dk)
    if up_w is None or down_w is None:
        if verbose:
            print(f"[ortho] init: no weights for {lora_name} in {path_sd and 'file'}; keeping init")
        return False
    up, down = lora.lora_up.weight, lora.lora_down.weight
    if up.shape != up_w.shape or down.shape != down_w.shape:
        print(f"[ortho] init: shape mismatch for {lora_name} "
              f"(file up {tuple(up_w.shape)} down {tuple(down_w.shape)} vs net up {tuple(up.shape)} "
              f"down {tuple(down.shape)}); skipping")
        return False
    with torch.no_grad():
        up.copy_(up_w.to(up.dtype))
        down.copy_(down_w.to(down.dtype))
        if ak in path_sd:
            alpha_val = float(path_sd[ak].flatten()[0])
            buf = getattr(lora, "alpha", None)
            if torch.is_tensor(buf):
                buf.fill_(alpha_val)  # registered buffer; must match scale or saved alpha is wrong
            lora.scale = alpha_val / lora.lora_dim
    return True


def install_ortho(network, kwargs, logger=None):
    """Wrap every LoRA module of `network` with style projection. Mutates and returns network."""
    def info(msg):
        print(f"[ortho] {msg}")

    ref_paths = _parse_refs(kwargs.get("ortho_style_refs"))
    if not ref_paths:
        raise ValueError("lora_anima_ortho requires ortho_style_refs (path or list of style LoRA files)")
    for p in ref_paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"ortho_style_refs file not found: {p}")
    ref_sds = [load_ref_sd(p) for p in ref_paths]

    sides = str(kwargs.get("ortho_sides", "both")).lower()
    assert sides in ("both", "up", "down"), f"ortho_sides must be both|up|down, got {sides}"
    reach_k = int(kwargs.get("ortho_reach_k", 0) or 0)
    init_path = str(kwargs.get("ortho_init_from", "") or "").strip()
    init_sd = load_ref_sd(init_path) if init_path else None

    gen = torch.Generator().manual_seed(1234)
    all_loras = list(getattr(network, "unet_loras", [])) + list(getattr(network, "text_encoder_loras", []))
    if not all_loras:
        raise RuntimeError("no LoRA modules found on network; cannot install ortho projection")

    n_proj = n_init = 0
    projections = []  # (lora, proj) for modules with a style subspace
    for lora in all_loras:
        name = lora.lora_name
        proj = build_projection(ref_sds, name, sides=sides, reach_k=reach_k, generator=gen)
        has_proj = proj[0] is not None or proj[1] is not None
        if init_sd is not None:
            n_init += int(_init_from_file(lora, init_sd, name))
        if not has_proj:
            continue
        n_proj += 1
        projections.append((lora, proj))
        orig_forward = lora.forward

        def make_wrapper(l, p, f):
            def wrapped_forward(x):
                project_module(l, p, sides)
                return f(x)
            return wrapped_forward

        # instance attribute shadows the class method; apply_to() later copies it onto
        # org_module.forward, so projection runs before every forward (train + validation).
        lora.forward = make_wrapper(lora, proj, orig_forward)

    # re-project at checkpoint save so saved files are exactly orthogonal
    orig_save_weights = network.save_weights

    def save_weights_ortho(file, dtype, metadata):
        for lora, p in projections:
            project_module(lora, p, sides)
        return orig_save_weights(file, dtype, metadata)

    network.save_weights = save_weights_ortho

    info(f"style refs: {len(ref_sds)} file(s); sides={sides}; reach_k={reach_k or 'full'}")
    info(f"modules: {len(all_loras)} total, {n_proj} projected against style subspace")
    if init_sd is not None:
        info(f"initialized {n_init}/{len(all_loras)} modules from {init_path} (projected on first forward)")
    network._ortho_proj_count = n_proj
    return network


def create_network(
    multiplier: float,
    network_dim,
    network_alpha,
    vae,
    text_encoders: list,
    unet,
    neuron_dropout=None,
    **kwargs,
):
    network = _base_create_network(
        multiplier, network_dim, network_alpha, vae, text_encoders, unet, neuron_dropout, **kwargs
    )
    return install_ortho(network, kwargs)
