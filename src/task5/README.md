# Frozen PGD residual evaluation

The [report](../../reports/task5/residual/task5_report.tex) covers the final
matched geometry-only, fixed RGB and gated RGB models. They use the same 126
training objects, 24 validation objects and 3,024 updates per training seed.
The test uses 60 held-out objects from Google Scanned Objects. The controlled
colour-boundary analysis uses the 46 objects with an eligible crease and flat
patch. The [reported results](../../results/task5/residual_matched) include
the whole-object scores, colour ablations and regional comparisons.

## Inputs and runtime

Run the [GSO dataset notebook](../../notebooks/Task3_GSO_Team_Dataset_Colab.ipynb)
to export the first split and the sibling candidate archives. Use a T4 with
the pinned PGD checkpoint in `external/PGD`. The [Task 4 runtime setup](../task4/README.md)
describes how to prepare PGD and its CUDA extensions. The cache commands run
in that PGD environment. The residual and probe commands use a CUDA PyTorch
environment with NumPy, pandas, SciPy, scikit-learn, requests, matplotlib,
point-cloud-utils and trimesh. The scoring run used trimesh 5.2.2.

From the repository root, set `DATA` to the original GSO export and
`CANDIDATES` to its candidate archives. Set `PGD_PYTHON` to the executable
Python in the PGD environment. Set `EXTRA`, `HOLDOUT`, `PGD_RUN`, `PGD_CACHE`,
`MESH_CACHE` and `MATCHED_RUN` to paths in your run storage. The dataset and
cache directories can live on Google Drive.

## Prepare data and frozen predictions

```sh
python src/task4/expand_gso.py prepare \
  --data "$DATA" --candidates "$CANDIDATES" --extra "$EXTRA"
python src/task4/expand_gso.py holdout \
  --data "$DATA" --expanded "$EXTRA" --candidates "$CANDIDATES" --out "$HOLDOUT"

"$PGD_PYTHON" src/task4/train_rgb_pgd.py --cache-only \
  --data "$DATA" --pgd external/PGD --out "$PGD_RUN" --cache "$PGD_CACHE"
"$PGD_PYTHON" src/task4/expand_gso.py pgd \
  --extra "$EXTRA" --run "$PGD_RUN" --pgd external/PGD --pgd-cache "$PGD_CACHE"
"$PGD_PYTHON" src/task4/expand_gso.py pgd --test-only \
  --extra "$HOLDOUT" --run "$PGD_RUN" --pgd external/PGD --pgd-cache "$PGD_CACHE"

python src/task5/audit_holdout.py --data "$DATA" --expanded "$EXTRA" \
  --holdout "$HOLDOUT" --candidates "$CANDIDATES" --mesh-cache "$MESH_CACHE"
```

The holdout selection records checksums for both earlier splits, filters
overlapping object IDs and retains one candidate per remaining name family.
The audit checks mesh alignment, sharp-region coverage and eligibility for
the local colour experiment before scoring any model output.

## Fit the three models and score the holdout

```sh
python src/task4/surface_residual.py --data "$DATA" --extra "$EXTRA" \
  --run "$PGD_RUN" --pgd-cache "$PGD_CACHE" --candidates "$CANDIDATES" \
  --mesh-cache "$MESH_CACHE" --out "$MATCHED_RUN" --holdout "$HOLDOUT" \
  --match-capacity --repeat-seed 20261125 --repeat-seed 20261126

for seed in 20261124 20261125 20261126; do
  model="$MATCHED_RUN"
  if [ "$seed" != 20261124 ]; then
    model="$MATCHED_RUN/repeats/$seed"
  fi
  python src/task5/aligned_colour_probe.py --data "$DATA" --extra "$EXTRA" \
    --run "$PGD_RUN" --pgd-cache "$PGD_CACHE" --candidates "$CANDIDATES" \
    --mesh-cache "$MESH_CACHE" --holdout "$HOLDOUT" --model "$model" \
    --allow-separate --out "$MATCHED_RUN/test_probe/$seed"
done

python src/task5/summarise_matched.py "$MATCHED_RUN" --split test
```

The training command selects the checkpoint and correction scale on validation
data. It saves model weights, training history and per-object natural RGB
scores. The probe holds model weights and XYZ fixed while changing the
colour at a mesh crease or on a flat patch. The last command writes paired
object-level summaries to `test_summary`.
