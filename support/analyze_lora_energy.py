#!/usr/bin/env python3
"""analyze_lora_energy.py - where does a LoRA's weight energy actually live?

For each LoRA file, reports for every module's delta-W = (alpha/rank) * up @ down:
  * energy (||dW||_F^2) and how concentrated it is across modules
    (how many modules hold 50 / 90 / 99 % of the total)
  * energy by module type (self-attn q/k/v/out, cross-attn q/k/v/out, mlp, LLM adapter, TE)
  * energy by block depth
  * spectral concentration: effective rank, rank needed for 90 % / 99 % of a module's energy,
    and the fraction of total energy captured if every module were truncated to rank r
  * a parameter budget for a frozen-basis "tiny core" LoRA (dW = U R V^T, R is r x r)
    covering 90 % of the energy, vs the file's own parameter count
  * with --style-refs: fraction of each module's energy inside the style column / row
    subspace (should be ~0 for a debiased LoRA)
  * with two or more LoRAs: whether their energy lives in SHARED directions per module
    (would a reusable concept basis work?)

Nothing is trained and nothing touches a GPU: it works on the r x r core of each module
(via QR of up and down), so even 8192-wide layers take milliseconds. Needs torch + safetensors.

Usage:
  python analyze_lora_energy.py debiased_a.safetensors [debiased_b.safetensors ...] \
      [--style-refs ref1.safetensors ref2.safetensors] [--csv modules.csv] [--top 25]

Accepts sd-scripts keys (lora_up/lora_down/alpha) and lora_A/lora_B keys; ComfyUI-style
"diffusion_model.x.y" names are normalized to sd-scripts "lora_unet_x_y" names.
"""
import argparse
import csv
import math
import os
import re
import sys
from collections import OrderedDict, defaultdict

import torch

TARGETS = (0.5, 0.9, 0.99)
RANKS = (1, 2, 4, 8, 16, 32, 64, 128)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load_sd(path):
    if os.path.splitext(path)[1].lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path)
    return torch.load(path, map_location="cpu", weights_only=True)  # never unpickle arbitrary objects


def _norm_name(base):
    for pre in ("diffusion_model.", "model.diffusion_model.", "transformer.", "unet."):
        if base.startswith(pre):
            return "lora_unet_" + base[len(pre):].replace(".", "_")
    return base


def modules_of(sd):
    """name -> (up (out,r), down (r,in_flat), scale) in float64."""
    groups = defaultdict(dict)
    for k, v in sd.items():
        for suf, role in ((".lora_up.weight", "up"), (".lora_down.weight", "down"),
                          (".lora_B.weight", "up"), (".lora_A.weight", "down"), (".alpha", "alpha")):
            if k.endswith(suf):
                groups[_norm_name(k[: -len(suf)])][role] = v
                break
    out = OrderedDict()
    for name in sorted(groups):
        g = groups[name]
        if "up" not in g or "down" not in g:
            continue
        up = g["up"].double().reshape(g["up"].shape[0], -1)
        down = g["down"].double().reshape(g["down"].shape[0], -1)
        rank = down.shape[0]
        scale = float(g["alpha"].flatten()[0]) / rank if "alpha" in g else 1.0
        out[name] = (up, down, scale)
    return out


# ---------------------------------------------------------------------------
# per-module spectral decomposition on the r x r core
# ---------------------------------------------------------------------------

def decompose(up, down, scale):
    """dW = U diag(S) V^T with U (out,r), V (in,r) orthonormal, without forming dW."""
    Qu, Ru = torch.linalg.qr(up)
    Qd, Rd = torch.linalg.qr(down.T)
    Uc, S, Vch = torch.linalg.svd(scale * Ru @ Rd.T)
    return Qu @ Uc, S, Qd @ Vch.T


def rank_for(S2, frac):
    tot = float(S2.sum())
    if tot <= 0:
        return 0
    c = torch.cumsum(S2, 0) / tot
    return int((c < frac - 1e-12).sum()) + 1


def eff_rank(S2):
    tot = float(S2.sum())
    if tot <= 0:
        return 0.0
    p = S2 / tot
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def style_bases(ref_sds, name):
    """Orthonormal bases of the refs' dW column / row spaces for one module (or None)."""
    Us, Vs = [], []
    for mods in ref_sds:
        if name in mods:
            U, S, V = decompose(*mods[name])
            keep = S > 1e-9 * S.max() if S.numel() else S > 0
            Us.append(U[:, keep])
            Vs.append(V[:, keep])
    if not Us:
        return None, None

    def orth(blocks):
        M = torch.cat(blocks, 1)
        Q, R = torch.linalg.qr(M)
        Ur, s, _ = torch.linalg.svd(R, full_matrices=False)
        return Q @ Ur[:, s > 1e-9 * s.max()]

    return orth(Us), orth(Vs)


# ---------------------------------------------------------------------------
# grouping by Anima module naming
# ---------------------------------------------------------------------------

def classify(name):
    m = re.match(r"lora_unet_llm_adapter_blocks_(\d+)_(.+)$", name)
    if m:
        return "adapter:" + m.group(2), int(m.group(1))
    m = re.match(r"lora_unet_blocks_(\d+)_(.+)$", name)
    if m:
        return m.group(2), int(m.group(1))
    if name.startswith("lora_te"):
        return "text_encoder", None
    return "other", None


def bar(frac, width=30):
    n = frac * width
    full = int(n)
    return "#" * full + ("+" if n - full >= 0.5 else "")


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def analyze(path, ref_mods, top):
    mods = modules_of(load_sd(path))
    if not mods:
        sys.exit(f"{path}: no LoRA modules found (expected lora_up/lora_down or lora_A/lora_B keys)")
    rows, spectra = [], {}
    n_params = 0
    for name, (up, down, scale) in mods.items():
        U, S, V = decompose(up, down, scale)
        S2 = S ** 2
        kind, block = classify(name)
        row = OrderedDict(
            module=name, kind=kind, block=block, out_dim=up.shape[0], in_dim=down.shape[1], file_rank=down.shape[0],
            energy=float(S2.sum()), eff_rank=eff_rank(S2), r90=rank_for(S2, 0.9), r99=rank_for(S2, 0.99),
        )
        if ref_mods:
            QL, QR = style_bases(ref_mods, name)
            tot = row["energy"]
            if QL is not None and tot > 0:
                # ||P_L dW||^2 = ||QL^T U S||^2 ; ||dW P_R||^2 = ||S V^T QR||^2
                row["style_col_frac"] = float(((QL.T @ U) * S).pow(2).sum()) / tot
                row["style_row_frac"] = float((S[:, None] * (V.T @ QR)).pow(2).sum()) / tot
            else:
                row["style_col_frac"] = row["style_row_frac"] = float("nan")
        rows.append(row)
        spectra[name] = (U, S, V)
        n_params += up.numel() + down.numel()
    return rows, spectra, n_params


def report(path, rows, spectra, n_params, top, has_refs):
    total = sum(r["energy"] for r in rows)
    print("=" * 100)
    print(f"{path}")
    print(f"  {len(rows)} modules, {n_params / 1e6:.2f}M params, total energy ||dW||^2 = {total:.4g}")
    if total <= 0:
        print("  (all-zero LoRA)")
        return
    for r in rows:
        r["energy_frac"] = r["energy"] / total

    srt = sorted(rows, key=lambda r: -r["energy"])
    cum, need = 0.0, {}
    for i, r in enumerate(srt, 1):
        cum += r["energy_frac"]
        for t in TARGETS:
            if t not in need and cum >= t - 1e-12:
                need[t] = i
    print("\n  Module concentration: " + ", ".join(
        f"{int(t * 100)}% of energy in {need[t]} modules ({100 * need[t] / len(rows):.1f}%)" for t in TARGETS))

    print(f"\n  Top {min(top, len(srt))} modules:")
    hdr = f"    {'module':<52}{'energy%':>8}{'cum%':>7}{'effR':>6}{'r90':>5}{'r99':>5}{'rank':>5}"
    if has_refs:
        hdr += f"{'styleC%':>9}{'styleR%':>9}"
    print(hdr)
    cum = 0.0
    for r in srt[:top]:
        cum += r["energy_frac"]
        line = (f"    {r['module'][:51]:<52}{100 * r['energy_frac']:8.2f}{100 * cum:7.1f}{r['eff_rank']:6.1f}"
                f"{r['r90']:5d}{r['r99']:5d}{r['file_rank']:5d}")
        if has_refs:
            line += f"{100 * r['style_col_frac']:9.3f}{100 * r['style_row_frac']:9.3f}"
        print(line)

    by_kind = defaultdict(lambda: [0.0, 0, 0.0])
    for r in rows:
        k = by_kind[r["kind"]]
        k[0] += r["energy_frac"]
        k[1] += 1
        k[2] += r["energy_frac"] * r["r90"]
    print("\n  Energy by module type:")
    print(f"    {'type':<34}{'modules':>8}{'energy%':>9}  {'wtd r90':>7}")
    for kind, (e, n, er) in sorted(by_kind.items(), key=lambda kv: -kv[1][0]):
        print(f"    {kind:<34}{n:8d}{100 * e:9.2f}  {er / e if e > 0 else 0:7.1f}  {bar(e)}")

    by_block = defaultdict(float)
    for r in rows:
        if r["block"] is not None and not r["kind"].startswith("adapter:"):
            by_block[r["block"]] += r["energy_frac"]
    if by_block:
        mx = max(by_block.values())
        print("\n  DiT energy by block depth:")
        for b in sorted(by_block):
            print(f"    block {b:3d} {100 * by_block[b]:6.2f}%  {bar(by_block[b] / mx, 40)}")

    print("\n  Energy kept if every module were truncated to rank r:")
    max_rank = max(r["file_rank"] for r in rows)
    parts = []
    for rr in RANKS:
        if rr > max_rank:
            break
        kept = sum(float((spectra[r["module"]][1][:rr] ** 2).sum()) for r in rows) / total
        parts.append(f"r={rr}: {100 * kept:.1f}%")
    print("    " + "   ".join(parts))

    # tiny-core budget: modules covering 90 % of energy, each at its own r90
    chosen = srt[: need[0.9]]
    core = sum(r["r90"] ** 2 for r in chosen)
    kept = sum(float((spectra[r["module"]][1][: r["r90"]] ** 2).sum()) for r in chosen) / total
    print(f"\n  Tiny-core budget (dW = U R V^T, frozen U/V, train R): {len(chosen)} modules at their own r90 ->"
          f" {core:,} trainable params, keeps {100 * kept:.1f}% of energy"
          f"  (file has {n_params:,}: {n_params / max(core, 1):,.0f}x more)")
    if has_refs:
        e_col = sum(r["energy"] * r["style_col_frac"] for r in rows if not math.isnan(r["style_col_frac"])) / total
        e_row = sum(r["energy"] * r["style_row_frac"] for r in rows if not math.isnan(r["style_row_frac"])) / total
        print(f"\n  Style overlap (energy-weighted): {100 * e_col:.4f}% in style column space, "
              f"{100 * e_row:.4f}% in style row space")


def shared_basis(paths, all_spectra, all_rows):
    """Per module present in every LoRA: do the LoRAs' top directions overlap?"""
    common = set(all_spectra[0])
    for s in all_spectra[1:]:
        common &= set(s)
    if not common:
        print("\nNo modules common to all LoRAs; skipping shared-basis analysis.")
        return
    row_maps = [{r["module"]: r for r in rows} for rows in all_rows]
    res = []
    for name in common:
        weight = sum(rm[name].get("energy_frac", 0.0) for rm in row_maps) / len(row_maps)
        side = {}
        for s_i, which in ((0, "col"), (2, "row")):
            blocks, sum_r = [], 0
            for spec, rm in zip(all_spectra, row_maps):
                U_or_V, S = spec[name][s_i], spec[name][1]
                k = rm[name]["r90"]
                if k == 0:
                    continue
                Sk = S[:k] / S[:k].norm()  # unit energy per LoRA: compare directions, not magnitude
                blocks.append(U_or_V[:, :k] * Sk)
                sum_r += k
            if len(blocks) < 2:
                continue
            sv = torch.linalg.svd(torch.cat(blocks, 1), full_matrices=False)[1]
            joint = rank_for(sv ** 2, 0.9)
            side[which] = (joint, sum_r, max(b.shape[1] for b in blocks))
        if side:
            res.append((name, weight, side))
    if not res:
        return
    n = len(paths)
    print("\n" + "=" * 100)
    print(f"Shared-basis check across {n} LoRAs ({len(res)} common modules)")
    print("  joint r90 = directions needed for 90% of the stacked (unit-energy) top directions.")
    print(f"  ratio = (joint - max single) / (sum - max single): 0 = fully shared basis, 1 = disjoint.")
    tot_w = sum(w for _, w, _ in res)
    for which in ("col", "row"):
        num = 0.0
        for name, w, side in res:
            if which in side:
                joint, sm, mx = side[which]
                num += w * ((joint - mx) / (sm - mx) if sm > mx else 0.0)
        print(f"  energy-weighted ratio ({'output/column' if which == 'col' else 'input/row'} side): {num / tot_w:.3f}")
    print("\n  Top modules by mean energy:")
    print(f"    {'module':<52}{'mean e%':>8}  {'col: joint/sum':>15}  {'row: joint/sum':>15}")
    for name, w, side in sorted(res, key=lambda t: -t[1])[:15]:
        c = side.get("col", (0, 0, 0))
        r_ = side.get("row", (0, 0, 0))
        print(f"    {name[:51]:<52}{100 * w:8.2f}  {c[0]:>7d}/{c[1]:<7d}  {r_[0]:>7d}/{r_[1]:<7d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("loras", nargs="+", help="LoRA files to analyze (.safetensors preferred)")
    ap.add_argument("--style-refs", nargs="*", default=[], help="style LoRAs: report energy inside their subspace")
    ap.add_argument("--csv", help="write per-module rows (all LoRAs) to this CSV")
    ap.add_argument("--top", type=int, default=25, help="rows in the top-module table (default 25)")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    ref_mods = [modules_of(load_sd(p)) for p in args.style_refs]
    all_rows, all_spectra = [], []
    for p in args.loras:
        rows, spectra, n_params = analyze(p, ref_mods, args.top)
        report(p, rows, spectra, n_params, args.top, bool(ref_mods))
        all_rows.append(rows)
        all_spectra.append(spectra)
    if len(args.loras) > 1:
        shared_basis(args.loras, all_spectra, all_rows)
    if args.csv:
        fields = list(OrderedDict.fromkeys(["lora"] + [k for rows in all_rows for r in rows for k in r]))
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for p, rows in zip(args.loras, all_rows):
                for r in rows:
                    w.writerow({"lora": os.path.basename(p), **r})
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
