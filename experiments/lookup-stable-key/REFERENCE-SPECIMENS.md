# Neural reference specimens: stable key binding

This is a retained population, not an additional experiment or a new
registry. It preserves two same-seed comparisons of structured and
balanced candidate pairings. Architecture, tokenizer, optimizer, target
budget, and within-seed initial weights and block-index order are
matched. Pairing changes the contents of those blocks. Seed and outcome
are not interchangeable causal labels.

| Run ID | Role on the shared final panel |
| --- | --- |
| `balanced-key-283` | Positive behavioral control: 256/256 strict groups, including on independent position swaps. |
| `balanced-key-281` | Partial acquisition: 76/256 strict groups; correct first component on 874/896 different-prefix items but only 425/896 complete. |
| `stable-key-283-stable` | Structured same-start control: 68/256 strict groups. |
| `stable-key-281-stable` | Structured same-start control: 53/256 strict groups. |

The [study](BALANCED-RESULT.md) did not pass its two-start gate. The
good seed is a useful behavior to reproduce, not a solved internal
mechanism. The weaker seed is useful precisely because it separates
recognizing a component from reconstructing the full answer.

## Retrieve and verify

Find `2026-12-08-learning-collider-stable-key-v1` in either owner-side
store: the `darkmatter-capability-research` checkpoint store on the ROCm
workstation (primary), or the existing ZFS research archive on the Intel
workstation (backup). On 2026-12-08 both read-only copies matched all
274 payload hashes against the same checksum list. The backups remain
outside Git and are not public downloads. Set `SPECIMEN` to either local
archive root and verify its digest before copying or using it. The
[reference receipt](reference-specimens.json) pins the archive checksum
list, exact Model Lab and Workshop commits, per-generation weights and
training-state hashes, and the verified replay.

- `runs/` contains unchanged native run directories: steps 0, 512,
  1,024 and 1,536 (0, 98,304, 196,608 and 294,912 applied targets),
  full-resume states, resolved configs, packed arrays and manifests,
  runtime authorization, progress, and native eval and triage records.
  The step-zero state preserves initialization, RNG, and an empty
  AdamW slot map before the first update.
- `balanced/` and `structured/` hold the original source generators,
  training JSONL, shared validation JSONL (in `structured/`), derivation
  receipts, training and packing logs, exact answer and ranking
  panels, group definitions, original per-item outputs, and prior
  mathematical diagnostic receipts.
- `tokenizer/` includes the exact tokenizer bytes, source manifest
  and pinned fit/validation inputs. `provenance/` preserves the
  execution profile and pinned source commits. Historical training
  runtime versions come from the saved manifests; a verification-host
  package snapshot is labeled separately.
- `derived/` records component correctness and out-of-list status
  recomputed from saved responses, and the expected native block-index
  permutations for the 12 epochs. The training states pin the seed and
  cursor at each checkpoint. The permutation fingerprints are derived
  from the pinned sampler, not historical per-update observations.

Peak transient activations, full per-update gradients, and a historical
per-batch capture were not recorded. A complete historical OS/package
image and exact GPU driver version were not retained; the model
framework, runtime, device, Python version and runtime profile are
preserved. No metrics or state were filled in by guessing.

~~~sh
: "${SPECIMEN:?Set the absolute path to the retained specimen directory}"
test -f "$SPECIMEN/SHA256SUMS" || exit 1
# First compare this digest to archive_checksum_list_sha256 in the Workshop receipt.
sha256sum "$SPECIMEN/SHA256SUMS"
(cd "$SPECIMEN" && sha256sum --check --quiet SHA256SUMS) || exit 1
for cp in "$SPECIMEN"/runs/*/checkpoints/step_*_gen_*; do
  klab checkpoint verify "$cp" --json || exit 1
done
~~~

## Restore a working copy

If the primary is unavailable, copy the backup directory (including
`SHA256SUMS`) to a new directory on the target machine with `cp -a`
or `rsync -a`. Run the checks above against the copy before choosing a
checkpoint. Keep the archive read-only; enable owner writes only in a
new scratch run store for replay. A verified state does not recreate
the original software image or any of the unrecorded training traces.

## Native replay

Use the pinned Model Lab checkout and the [original runtime
setup](../lookup-order-confirmation/REPRODUCE.md). Score a writable
copy, since the native evaluator writes a receipt to the run store.
The archive check replayed all four copied endpoints on CPU and matched
the 4,096 saved responses item for item. Exact comparison of score
receipt files should exclude output paths and runtime metadata; compare
the `answers` payload and checkpoint identity.

~~~sh
COPY=$(mktemp -d)
cp -a -- "$SPECIMEN/runs" "$COPY/runs"
chmod -R u+w -- "$COPY/runs"
for run in balanced-key-281 balanced-key-283 stable-key-281-stable stable-key-283-stable; do
  for step in 512 1024 1536; do
    prefix=$(printf 'step_%08d_gen_' "$step")
    set -- "$COPY/runs/$run/checkpoints/$prefix"*
    [ "$#" = 1 ] && [ -d "$1" ] || exit 1
    klab eval "$run" --runs-dir "$COPY/runs" --checkpoint "$1" --backend cpu \
      --answers "$SPECIMEN/balanced/panel-0.json" > "$COPY/$run-$step.json" || exit 1
  done
done
~~~

Use archived panels and `klab eval --ranking` for the suffix-foil
check. The exact train-from-scratch commands for [structured](README.md#native-reproduction)
and [balanced](BALANCED.md#reproduce-the-balanced-corpus) remain native
and pinned. Their original absolute paths in the archived configs are
historical evidence; use the documented path bindings when reproducing
on another machine. No new training or resume step was performed for
this preservation.

## Use the matched snapshots

Compare within seed first, using the same examples and exposures.
Relevant readouts include weight/activation differences, task-conditioned
rank, LM-head gradient transmission, residual coherence and learning
dynamic range, and when partial labels become complete associations.
Use the successful and partial runs together to test constrained or
pointer-based reconstruction, source-informed correction, calculated
weight interventions versus tuning, and external/compiled memory.
Train-time signatures need validation on independent trajectories;
correlated checkpoints of these four runs are not additional seeds.
Retaining the specimens leaves all existing research gates unchanged.
