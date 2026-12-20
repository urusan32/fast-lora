#!/usr/bin/env python3
"""prune_lora.py - cut a LoRA down to a candidate "tiny-core" recipe and report what survives.

Selects modules (by type, block, energy share, or an explicit list), truncates each kept module's
delta-W = (alpha/rank) * up @ down to a lower rank via its exact SVD, and writes a new LoRA in the
same key format (sd-scripts lora_up/lora_down/alpha, or lora_A/lora_B). The output loads anywhere
the input did; per-module ranks may differ, and every module gets alpha = its new rank (scale 1).

Module selection (combined as an intersection; default = all modules):
  --kinds K[,K...]       module types, prefix match: mlp_layer1, cross_attn_v_proj, cross_attn, self_attn, ...
  --blocks SPEC          DiT block indices, e.g. 9-19 or 14-19,22
  --top-energy F         the fewest modules holding fraction F of this LoRA's total energy
  --union-with FILE      (repeatable, with --top-energy) also keep modules in FILE's top-F set,
                         so one recipe can be applied identically to several characters
  --modules-file PATH    explicit module names, one per line
  --quality Q            0..1 dial along a nested module ladder (see QUALITY below)

QUALITY: modules are ordered into tiers, smallest first:
  tier 0  core kinds in core blocks   (default: mlp_layer1, cross_attn_v_proj, cross_attn_output_proj
                                       in blocks 14-19 -> your "recipe 5" set)
  tier 1  core kinds in other blocks  (with tier 0 -> the 33-module "recipe 3/4" set)
  tier 2  everything else
Inside a tier, modules are ordered by energy share (averaged with any --union-with files, so the
same Q gives the same kind of cut on every character). --quality Q keeps the shortest prefix of
that order holding fraction Q of this LoRA's energy, so sets are nested: raising Q only adds
modules. The report prints the Q value where each tier ends for this file. Use --fro (the same
sv_fro you know from resize) as the second dial, for rank. Tiers: --core-kinds, --core-blocks.

Rank per kept module (default = keep full rank):
  --rank N               cap at N
  --energy E             smallest rank keeping fraction E of that module's energy
  --fro F                same as sd-scripts resize --dynamic_method sv_fro F (keeps F^2 of energy)
  --global-energy G      instead of per-module rules: keep the strongest singular directions across
                         ALL kept modules until fraction G of the kept modules' energy (energy-optimal
                         for a given total rank budget). --rank still caps each module. Whole
                         directions are added until G is reached, and every kept module keeps at
                         least rank 1, so the result can land slightly above G.

Energy is ||dW||_F^2 throughout, matching analyze_lora_energy.py. Norm kept = sqrt(energy kept).

Examples (the three recipes to render-compare; same seeds/prompts as the original):
  python prune_lora.py char.safetensors -o char_all_r8.safetensors      --rank 8
  python prune_lora.py char.safetensors -o char_union_r8.safetensors    --top-energy 0.9 \
        --union-with other_char.safetensors --rank 8
  python prune_lora.py char.safetensors -o char_core33_r4.safetensors   \
        --kinds mlp_layer1,cross_attn_v_proj,cross_attn_output_proj --rank 4
  python prune_lora.py char.safetensors -o char_q60.safetensors --quality 0.6 --fro 0.9
  add --dry-run to see the report without writing a file.
"""
import argparse
import json
import math
import os
import re
import sys
from collections import OrderedDict, defaultdict

import torch

SUFFIXES = (
    (".lora_up.weight", "up"), (".lora_down.weight", "down"),
    (".lora_B.weight", "up"), (".lora_A.weight", "down"), (".alpha", "alpha"),
)


# ---------------------------------------------------------------------------
# loading / naming (kept compatible with analyze_lora_energy.py)
# ---------------------------------------------------------------------------

def load(path):
    if os.path.splitext(path)[1].lower() == ".safetensors":
        from safetensors import safe_open

        sd, meta = {}, {}
        with safe_open(path, framework="pt") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        return sd, meta
    return torch.load(path, map_location="cpu", weights_only=True), {}


def norm_name(base):
    for pre in ("diffusion_model.", "model.diffusion_model.", "transformer.", "unet."):
        if base.startswith(pre):
            return "lora_unet_" + base[len(pre):].replace(".", "_")
    return base


def group_modules(sd):
    """name -> dict(base=original key prefix, keys={role: full key}); plus leftover non-LoRA keys."""
    mods, used = OrderedDict(), set()
    for k in sd:
        for suf, role in SUFFIXES:
            if k.endswith(suf):
                base = k[: -len(suf)]
                m = mods.setdefault(norm_name(base), {"base": base, "keys": {}})
                m["keys"][role] = k
                used.add(k)
                break
    mods = OrderedDict((n, m) for n, m in sorted(mods.items()) if "up" in m["keys"] and "down" in m["keys"])
    for m in mods.values():
        used.update(m["keys"].values())
    other = [k for k in sd if k not in used]
    return mods, other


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


def parse_blocks(spec):
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


# ---------------------------------------------------------------------------
# math
# ---------------------------------------------------------------------------

def decompose(sd, keys):
    up = sd[keys["up"]].double()
    down = sd[keys["down"]].double()
    up2 = up.reshape(up.shape[0], -1)
    down2 = down.reshape(down.shape[0], -1)
    rank = down2.shape[0]
    scale = float(sd[keys["alpha"]].flatten()[0]) / rank if "alpha" in keys else 1.0
    Qu, Ru = torch.linalg.qr(up2)
    Qd, Rd = torch.linalg.qr(down2.T)
    Uc, S, Vch = torch.linalg.svd(scale * Ru @ Rd.T)
    return Qu @ Uc, S, Qd @ Vch.T, up.shape, down.shape


def rank_for(S2, frac):
    tot = float(S2.sum())
    if tot <= 0:
        return 1
    c = torch.cumsum(S2, 0) / tot
    return min(int((c < frac - 1e-12).sum()) + 1, S2.numel())


def energies_of(sd, mods):
    return {n: float((decompose(sd, m["keys"])[1] ** 2).sum()) for n, m in mods.items()}


def quality_ladder(own_e, ref_es, core_kinds, core_blocks):
    """Module order for --quality: (tier, -mean energy share). Returns (order, tier_of)."""
    tot = sum(own_e.values()) or 1.0
    ref_tots = [sum(e.values()) or 1.0 for e in ref_es]

    def share(n):
        vals = [own_e[n] / tot] + [e.get(n, 0.0) / t for e, t in zip(ref_es, ref_tots)]
        return sum(vals) / len(vals)

    def tier_of(n):
        kind, blk = classify(n)
        if any(kind.startswith(k) for k in core_kinds):
            return 0 if blk in core_blocks else 1
        return 2

    return sorted(own_e, key=lambda n: (tier_of(n), -share(n), n)), tier_of


def top_energy_set(sd, mods, frac):
    energies = energies_of(sd, mods)
    tot = sum(energies.values())
    chosen, cum = set(), 0.0
    for n in sorted(energies, key=lambda n: -energies[n]):
        if cum >= frac * tot - 1e-15:
            break
        chosen.add(n)
        cum += energies[n]
    return chosen


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lora")
    ap.add_argument("-o", "--output", help="output .safetensors (omit with --dry-run)")
    ap.add_argument("--kinds")
    ap.add_argument("--blocks")
    ap.add_argument("--top-energy", type=float)
    ap.add_argument("--union-with", action="append", default=[])
    ap.add_argument("--modules-file")
    ap.add_argument("--quality", type=float)
    ap.add_argument("--core-kinds", default="mlp_layer1,cross_attn_v_proj,cross_attn_output_proj")
    ap.add_argument("--core-blocks", default="14-19")
    ap.add_argument("--rank", type=int)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--energy", type=float)
    g.add_argument("--fro", type=float)
    g.add_argument("--global-energy", type=float)
    ap.add_argument("--dtype", choices=["same", "fp16", "bf16", "fp32"], default="same")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.dry_run and not args.output:
        ap.error("-o/--output is required unless --dry-run")
    if args.union_with and args.top_energy is None and args.quality is None:
        ap.error("--union-with needs --top-energy or --quality")
    if args.quality is not None and args.top_energy is not None:
        ap.error("use either --quality or --top-energy, not both")
    if args.quality is not None and not 0.0 <= args.quality <= 1.0:
        ap.error("--quality must be between 0 and 1")
    if args.output and os.path.abspath(args.output) == os.path.abspath(args.lora):
        ap.error("refusing to overwrite the input file")
    torch.set_grad_enabled(False)

    sd, meta = load(args.lora)
    mods, other = group_modules(sd)
    if not mods:
        sys.exit("no LoRA modules found")

    # ---- module selection
    selected = set(mods)
    if args.kinds:
        kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
        selected = {n for n in selected if any(classify(n)[0].startswith(k) for k in kinds)}
    if args.blocks:
        blocks = parse_blocks(args.blocks)
        selected = {n for n in selected if classify(n)[1] in blocks}
    if args.modules_file:
        wanted = {norm_name(l.strip()) for l in open(args.modules_file) if l.strip() and not l.startswith("#")}
        missing = wanted - set(mods)
        if missing:
            print(f"warning: {len(missing)} listed module(s) not in this LoRA (first: {sorted(missing)[0]})")
        selected &= wanted
    if args.top_energy is not None:
        top = top_energy_set(sd, mods, args.top_energy)
        for other_path in args.union_with:
            osd, _ = load(other_path)
            omods, _ = group_modules(osd)
            top |= top_energy_set(osd, omods, args.top_energy) & set(mods)
        selected &= top
    ladder_info = None
    if args.quality is not None:
        own_e = energies_of(sd, mods)
        ref_es = []
        for other_path in args.union_with:
            osd, _ = load(other_path)
            ref_es.append(energies_of(osd, group_modules(osd)[0]))
        core_kinds = [k.strip() for k in args.core_kinds.split(",") if k.strip()]
        order, tier_of = quality_ladder(own_e, ref_es, core_kinds, parse_blocks(args.core_blocks))
        tot = sum(own_e.values())
        keep, cum, tier_end = set(), 0.0, {}
        for n in order:
            if cum < args.quality * tot * (1 - 1e-12):
                keep.add(n)
                cum += own_e[n]
        cum = 0.0
        for n in order:
            cum += own_e[n]
            tier_end[tier_of(n)] = cum / tot
        ladder_info = (tier_end, sum(1 for n in mods if tier_of(n) == 0), sum(1 for n in mods if tier_of(n) <= 1))
        selected &= keep
    if not selected:
        sys.exit("selection is empty")

    # ---- decompose everything (dropped modules count against energy kept)
    dec = {n: decompose(sd, m["keys"]) for n, m in mods.items()}
    total = sum(float((d[1] ** 2).sum()) for d in dec.values())
    sel_total = sum(float((dec[n][1] ** 2).sum()) for n in selected)

    # ---- rank per kept module
    ranks = {}
    if args.global_energy is not None:
        comps = []
        for n in selected:
            S = dec[n][1]
            cap = min(args.rank or S.numel(), S.numel())
            comps += [(float(S[i] ** 2), n, i) for i in range(cap)]
        comps.sort(key=lambda t: -t[0])
        cum, target = 0.0, args.global_energy * sel_total
        for e, n, i in comps:
            ranks.setdefault(n, 0)
            if cum >= target - 1e-15:
                break
            ranks[n] = max(ranks[n], i + 1)
            cum += e
        for n in selected:
            ranks[n] = max(ranks.get(n, 0), 1)
    else:
        for n in selected:
            S2 = dec[n][1] ** 2
            r = S2.numel()
            if args.energy is not None:
                r = rank_for(S2, args.energy)
            elif args.fro is not None:
                r = rank_for(S2, args.fro ** 2)
            if args.rank:
                r = min(r, args.rank)
            ranks[n] = max(1, r)

    # ---- build output + report
    out_sd = OrderedDict()
    kept_total, n_params, core_params = 0.0, 0, 0
    by_kind = defaultdict(lambda: [0.0, 0.0, 0, 0])  # orig energy, kept energy, modules kept, modules total
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    for n, m in mods.items():
        U, S, V, up_shape, down_shape = dec[n]
        kind = classify(n)[0]
        e_orig = float((S ** 2).sum())
        by_kind[kind][0] += e_orig
        by_kind[kind][3] += 1
        if n not in selected:
            continue
        k = ranks[n]
        e_kept = float((S[:k] ** 2).sum())
        kept_total += e_kept
        by_kind[kind][1] += e_kept
        by_kind[kind][2] += 1
        sq = S[:k].sqrt()
        new_up = (U[:, :k] * sq).reshape((up_shape[0], k) + tuple(up_shape[2:]))
        new_down = (sq[:, None] * V[:, :k].T).reshape((k,) + tuple(down_shape[1:]))
        odt = sd[m["keys"]["up"]].dtype if args.dtype == "same" else dtype_map[args.dtype]
        out_sd[m["keys"]["up"]] = new_up.to(odt).contiguous()
        out_sd[m["keys"]["down"]] = new_down.to(odt).contiguous()
        alpha_key = m["keys"].get("alpha", m["base"] + ".alpha")
        out_sd[alpha_key] = torch.tensor(float(k), dtype=sd[alpha_key].dtype if alpha_key in sd else torch.float32)
        n_params += new_up.numel() + new_down.numel()
        core_params += k * k
    for k in other:
        out_sd[k] = sd[k]

    orig_params = sum(sd[m["keys"]["up"]].numel() + sd[m["keys"]["down"]].numel() for m in mods.values())
    kept_ranks = [ranks[n] for n in selected]
    frac = kept_total / total if total > 0 else 0.0
    print(f"{args.lora}")
    print(f"  modules kept: {len(selected)}/{len(mods)}   ranks: min {min(kept_ranks)}, "
          f"median {sorted(kept_ranks)[len(kept_ranks) // 2]}, max {max(kept_ranks)}, sum {sum(kept_ranks)}")
    print(f"  energy kept: {100 * frac:.2f}% of total  (norm kept {100 * math.sqrt(frac):.2f}%, "
          f"i.e. like a global sv_fro of {math.sqrt(frac):.3f})")
    print(f"  params: {n_params:,} (was {orig_params:,}, {orig_params / max(n_params, 1):.1f}x fewer);"
          f"  frozen-basis core params (sum k^2): {core_params:,}")
    print(f"\n  {'type':<30}{'kept/total':>11}{'energy%':>9}{'kept% of type':>15}")
    for kind, (eo, ek, mk, mt) in sorted(by_kind.items(), key=lambda kv: -kv[1][0]):
        print(f"  {kind:<30}{mk:>5d}/{mt:<5d}{100 * eo / total:9.2f}{100 * ek / eo if eo > 0 else 0:15.1f}")

    if ladder_info:
        tier_end, n0, n01 = ladder_info
        print(f"\n  quality ladder for this file (core kinds {args.core_kinds}; core blocks {args.core_blocks}):")
        fl = lambda x: math.floor(x * 1e4) / 1e4  # rounded down: --quality <printed value> lands on that tier
        print(f"    Q <= {fl(tier_end.get(0, 0)):.4f}  inside tier 0 ({n0} modules: core kinds, core blocks)")
        print(f"    Q <= {fl(tier_end.get(1, tier_end.get(0, 0))):.4f}  inside tier 1 ({n01} modules: core kinds, all blocks)")
        print(f"    Q <= 1.000  tier 2 adds remaining modules by energy ({len(mods)} total)")

    if args.dry_run:
        print("\n  (dry run: nothing written)")
        return
    recipe = {k: v for k, v in vars(args).items() if v not in (None, [], False) and k not in ("lora", "output")}
    meta = {k: v for k, v in meta.items() if not k.startswith("sshs_")}  # file hashes would be stale
    meta["ss_pruned_from"] = os.path.basename(args.lora)
    meta["ss_pruned_recipe"] = json.dumps(recipe)
    meta["ss_pruned_energy_kept"] = f"{frac:.6f}"
    meta["ss_network_dim"] = str(max(kept_ranks))
    meta["ss_network_alpha"] = str(max(kept_ranks))
    meta["ss_network_dim_note"] = "per-module ranks vary; each module's alpha equals its rank"
    if args.output.lower().endswith(".safetensors"):
        from safetensors.torch import save_file

        save_file(dict(out_sd), args.output, metadata=meta)
    else:
        torch.save(dict(out_sd), args.output)
    print(f"\n  wrote {args.output}")


if __name__ == "__main__":
    main()
