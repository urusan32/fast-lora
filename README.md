# fast-lora

Train character LoRAs for the **Anima** DiT model in a few hundred steps, with the style
already removed, by **measuring** the direction first and then training a **tiny core**
inside it.

This project follows on from [lora-RnD](https://git.silvana.moe/urusan/lora-RnD), which
fixes existing LoRA files after training (orthogonalizing, de-styling, resizing). That
work found two things:

- A character LoRA's useful energy sits in a small number of modules and directions. The
  "recipe 5" set is 18 modules: `mlp.layer1`, `cross_attn.v_proj` and
  `cross_attn.output_proj` in DiT blocks 14–19.
- Removing style after training costs a lot. Projecting it out afterwards can leave a LoRA
  that needs 6–60× strength to show the character again.

fast-lora puts both findings into training itself. It picks only the modules that matter,
keeps the style out from the first step, and trains far fewer parameters.

> **Status:** experimental. All the tests in `support/test_measure.py` pass on CPU,
> including against a small instance of the real Anima model with gradient checkpointing
> on. The pipeline has **not** yet been run on the full model, on a GPU or on a real
> dataset. Treat your first run as the real test.

---

## How it works

Both stages are ordinary sd-scripts **network modules**. You run them through your normal
`train_network` setup, so dataset handling, latent caching, timestep sampling and loss
weighting are the same as in your real training.

### Stage 1: measure (`networks/lora_anima_measure.py`)

This stage measures the model and does not train it.

1. Each target `Linear` gets a zero-valued **probe**. The probe adds nothing to the
   output. It exists only so that the module's output needs a gradient.
2. On every backward pass a hook records the module's output gradient `g` and its input
   `x`, and adds `gᵀx` to a running sum. That sum is the full weight gradient of the
   module. It also keeps Adafactor-style row and column second moments.
3. The probe's own gradient is exactly zero, so the optimizer step does nothing and the
   model never changes. Backward stops at the earliest probed block (block 14 by
   default), so a measurement step costs about as much as a LoRA training step on the
   same modules.

At save time, for each module, it:

- averages the gradient and normalizes it with the Adafactor second moments, which gives
  roughly the direction an Adam-family optimizer would move in;
- **projects out the style subspace**, meaning the column and row spaces of the style
  reference LoRAs you pass in;
- takes a truncated SVD: `D ≈ U S Vᵀ`.

It writes:

| File | What it is |
|---|---|
| `<name>.safetensors` | A **zero-shot LoRA**, `dW = −c·U S Vᵀ`, built straight from the measured gradient with no training. It uses standard keys, so it loads anywhere. The direction is reliable. The **strength is the least certain part**, so set it by eye. |
| `<name>-basis.safetensors` | The per-module `U`, `S`, `V`: style-orthogonal directions that stage 2 trains inside. |
| `<name>-stats.safetensors` | Only with `measure_save_stats=true`. The raw sums, so you can re-decompose offline with other settings without measuring again. |

It also logs a per-module table. The important column is **coherence**:
`|mean grad|² / mean |grad|²`. A value of 1 means every step agreed, and `1/steps` means
pure noise. If most modules sit near the noise level, measure for more steps.

### Stage 2: train the core (`networks/lora_anima_core.py`)

The zero-shot LoRA is a good start but not the final answer. In a multi-layer network the
first gradient also carries errors caused by the other modules. Stage 2 fixes this with a
very small amount of training:

```
dW = U · R · Vᵀ       U, V : frozen, from the -basis file (already style-orthogonal)
                      R    : k × k, the only trainable parameters
```

At rank 4 over the 18 recipe-5 modules, that is **288 trainable parameters**. Because `U`
and `V` are already orthogonal to the style references, every update stays style-free by
construction. No projection step and no style refs are needed at this stage.

The result is saved as an **ordinary LoRA** (`lora_up = U·R`, `lora_down = Vᵀ`,
`alpha = k`). It loads in ComfyUI or anywhere else, and `--network_weights` can resume
from it, because `R` is recovered exactly as `Uᵀ·dW·V`.

### Alternative: `support/lora_anima_ortho.py`

This is a drop-in network module for **regular full LoRA training with style projection**.
Before every forward pass it projects each module's `lora_up` and `lora_down` out of the
style references' subspace. You get a style-debiased LoRA without the post-hoc strength
penalty, at normal LoRA training cost. It works with any optimizer, Prodigy included.

---

## Installation

You need a working [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) checkout
that can already train Anima LoRAs, i.e. one that has `networks/lora_anima.py`.
`lora_anima_ortho.py` was checked against sd-scripts commit `706a95e`.

1. Copy the network modules into sd-scripts:

   ```bash
   cp networks/lora_anima_measure.py networks/lora_anima_core.py /path/to/sd-scripts/networks/
   # optional, for the full-training alternative:
   cp support/lora_anima_ortho.py /path/to/sd-scripts/networks/
   ```

2. Optionally, run the tests on CPU. No GPU or model download is needed:

   ```bash
   SD_SCRIPTS=/path/to/sd-scripts python support/test_measure.py
   ```

There are no other dependencies. Everything uses the `torch` and `safetensors` that
sd-scripts already installs. The scripts in `support/` run standalone with the same
environment.

---

## Usage and recommended parameters

Keep your usual dataset, caching, resolution, timestep and loss settings. Change only the
network module, the step count and the optimizer settings below. Use **absolute paths**
inside `--network_args`.

### 1. Measure (about one pass over the dataset)

```bash
--network_module networks.lora_anima_measure
--optimizer_type AdamW --learning_rate 1e-4      # lr is irrelevant: nothing is trained
--max_train_steps 300
--output_name mychar-measure
--network_args "measure_style_refs=['/abs/style-ref-A.safetensors','/abs/style-ref-B.safetensors']"
```

- **Use AdamW or SGD here, not Prodigy or other adaptive-LR optimizers.** They see
  all-zero gradients. The probe is NaN-guarded, but AdamW and SGD avoid the question
  entirely.
- **Style refs:** LoRAs trained on your regularization or style set, for example two runs
  on the same reg data. The more completely they span the style, the cleaner the result.
- **Steps:** 300 is a good start. Check the coherence table and add steps if it looks
  noisy.
- With no `include_patterns` or `exclude_patterns`, the recipe-5 modules are probed. Your
  usual patterns still work if you want a different set.

| `network_args` | Default | Meaning |
|---|---|---|
| `measure_style_refs` | none | Style LoRA files to project out. Strongly recommended. |
| `measure_rank` | `16` | Directions kept per module in the basis and the zero-shot LoRA. |
| `measure_fro` | off | Per-module `sv_fro` rank choice for the zero-shot LoRA, like resize's `--dynamic_param`. |
| `measure_precond` | `adafactor` | `adafactor` (Adam-like direction) or `none` (raw gradient). |
| `measure_zs_norm` | `1.0` | Total ‖dW‖_F of the zero-shot LoRA. Good hand-trained character LoRAs measure about 0.9–1.4 on the recipe-5 modules. |
| `measure_zs_match` | none | Take the norm from an existing LoRA over the same modules instead. |
| `measure_save_stats` | `false` | Save the raw sums (dense fp32, about 0.6 GB for 18 modules). |

**Memory:** about 0.6 GB for the gradient sums of 18 modules, plus a few hundred MB of
module inputs that gradient checkpointing would normally free.

### 2. Look at the zero-shot LoRA

Render `mychar-measure.safetensors` at strengths from about **0.5 to 3**. This tells you
whether the measured direction captured the character, and it is a usable LoRA in its
own right.

### 3. Train the core

```bash
--network_module networks.lora_anima_core
--network_dim 4
--max_train_steps 400
--optimizer_type AdamW --learning_rate 1e-3      # or Prodigy
--network_args "core_basis=/abs/mychar-measure-basis.safetensors" "core_init=zeroshot"
```

- **Rank:** 4 is the suggested start. On the toy tests, rank 2 (16 parameters) already
  reached the best style-free loss.
- **Steps:** 300–500. Compare with your usual 1,000–4,000.
- **Learning rate:** about `1e-3` with AdamW, or Prodigy. These are reasonable first
  guesses, not tuned values.
- **`core_init=zeroshot`** starts from the measured direction instead of zero, which
  should save steps.

| `network_args` | Default | Meaning |
|---|---|---|
| `core_basis` | **required** | The `-basis.safetensors` file from stage 1. |
| `core_rank` | `--network_dim` | Rank per module, capped by the basis rank. |
| `core_fro` | off | Per-module `sv_fro` on the basis singular values. Rank = min(this, `core_rank`). |
| `core_init` | `zero` | `zero` or `zeroshot`. |
| `core_zs_norm` | `1.0` | Total norm of the start point when `core_init=zeroshot`. |

**Compute:** about 300 measurement steps plus 300–500 core steps. Each costs about as much
as a recipe-5 training step, and about 15% less than a block-limited full LoRA step.

**How to judge it:** compare the core LoRA with a pruned recipe-5 file of a normal LoRA,
and with a direct recipe-5 training run at the same total step count.

### Re-decomposing offline

If you measured with `measure_save_stats=true`, you can try other ranks, norms or style
refs without another measurement run:

```bash
PYTHONPATH=/path/to/sd-scripts python networks/lora_anima_measure.py mychar-measure-stats.safetensors \
    -o mychar-r8.safetensors --rank 8 --style-refs /abs/ref-A.safetensors /abs/ref-B.safetensors
```

### Full training with style projection (`lora_anima_ortho`)

```bash
--network_module networks.lora_anima_ortho
--network_args "ortho_style_refs=['/abs/ref-A.safetensors','/abs/ref-B.safetensors']"
```

Optional arguments: `ortho_init_from=<lora>` starts from an existing LoRA and projects it
immediately. `ortho_sides=both|up|down` sets which sides are projected. `ortho_reach_k=64`
approximates the style subspace to save VRAM, at about ¼ of the memory. Full projections
cost roughly 0.5–1.5 GB of VRAM.

---

## Support tools (`support/`)

These are standalone CPU tools for looking at and cutting down existing LoRAs. They don't
need sd-scripts.

- **`analyze_lora_energy.py`** shows where a LoRA's weight energy lives: by module, module
  type and block, and its effective rank. It also shows how much energy sits inside a
  style subspace (`--style-refs`) and whether several LoRAs share directions. It runs in
  milliseconds per file.
  ```bash
  python support/analyze_lora_energy.py char.safetensors --style-refs ref-A.safetensors ref-B.safetensors
  ```
- **`prune_lora_v2.py`** cuts a LoRA down to a subset of modules and a lower rank using
  exact SVD, and writes a normal LoRA. `--quality Q` (0–1) walks a nested module ladder:
  recipe-5 first, then the same kinds in other blocks, then everything else. `--fro` sets
  the rank, just like resize's `sv_fro`.
  ```bash
  python support/prune_lora_v2.py char.safetensors -o char_q60.safetensors --quality 0.6 --fro 0.9
  python support/prune_lora_v2.py char.safetensors -o char_r5.safetensors \
      --kinds mlp_layer1,cross_attn_v_proj,cross_attn_output_proj --blocks 14-19 --rank 4
  ```
  Add `--dry-run` to see the report without writing a file. `prune_lora.py` is the
  earlier version without `--quality`.
- **`test_measure.py`** is the CPU test suite for the measure and core modules (see
  Installation).

---

## Files

```
networks/lora_anima_measure.py   stage 1: measure gradients, write zero-shot LoRA + basis
networks/lora_anima_core.py      stage 2: train a k×k core inside the basis
support/lora_anima_ortho.py      full LoRA training with style projection
support/analyze_lora_energy.py   energy / rank / style-overlap analysis
support/prune_lora_v2.py         module + rank pruning (prune_lora.py: older version)
support/test_measure.py          CPU tests
claude-lora-writeup.txt          original design notes
```
