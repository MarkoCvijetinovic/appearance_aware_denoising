# L335 MiniProject: Appearance-Aware Geometric Denoising of Coloured Point Clouds

Can colour help a denoiser recover the geometry of a noisy point cloud, and when does it mislead it? We reproduce two baselines (PGD and P2P-Bridge), build a coloured dataset from Google Scanned Objects, extend PGD with colour in two ways and test when colour helps or harms.

**Final report:** [`reports/final/final_report.pdf`](reports/final/final_report.pdf)

## Where to find what

| Part | Notebook or entry point | Report | Results |
|---|---|---|---|
| Task 2: baseline reproduction | [`L335_MVP_Task2.ipynb`](notebooks/L335_MVP_Task2.ipynb) | [`reports/task2`](reports/task2) | [`results/task2`](results/task2) |
| Task 3: coloured GSO dataset | [`Task3_GSO_Team_Dataset_Colab.ipynb`](notebooks/Task3_GSO_Team_Dataset_Colab.ipynb) | [`reports/task3`](reports/task3) | |
| Task 4: colour-weighted PGD encoder | [`L335_MVP_Task4.ipynb`](notebooks/L335_MVP_Task4.ipynb) | [`reports/task4`](reports/task4) | [`results/task4/colour_weighted_pgd`](results/task4/colour_weighted_pgd) |
| Task 5: colour reliability of the encoder | [`L335_MVP_Task5.ipynb`](notebooks/L335_MVP_Task5.ipynb) | [`reports/task5/colour_weighted_pgd`](reports/task5/colour_weighted_pgd) | [`results/task5/colour_weighted_pgd`](results/task5/colour_weighted_pgd) |
| Tasks 4 and 5: residual correction after frozen PGD | [`src/task5/README.md`](src/task5/README.md) | [`reports/task5/residual`](reports/task5/residual) | [`results/task5/residual_matched`](results/task5/residual_matched) |

The `Task4_*` and `Task5_*` Colab notebooks and the `.docx` reports belong to the earlier residual prototype.

## Layout

```
external/    PGD and P2P-Bridge (git submodules, unchanged)
configs/     training configurations of the colour-weighted encoder
notebooks/   Colab notebooks that run the experiments
src/         data generation, models, training, evaluation and plots
results/     result tables (CSV) behind the reports
reports/     LaTeX reports per task and the final report
tests/       unit tests (CPU stand-ins for the CUDA packages in tests/cpu_shims)
```

Data, checkpoints and raw outputs are not tracked. They live in Google Drive (`MyDrive/L335_MiniProject`), and the notebooks recreate them.

## Setup

```bash
git clone --recurse-submodules https://github.com/milanagm/L335_MiniProject.git
```

- Both baselines compile custom CUDA code (CUDA 11.8), so the experiments run on a Colab T4 GPU, not on Apple Silicon.
- Open a notebook in Colab via File → Open notebook → GitHub. The repository is private, so cloning it on Colab needs a GitHub access token.
- PU-Net test data: [ScoreDenoise](https://github.com/luost26/score-denoise). PGD checkpoint: `external/PGD/pretrained/PGD.ckpt`. P2P-Bridge checkpoint: [Google Drive](https://drive.google.com/drive/folders/1hkd_gTU2EAMFJmgUzHmifviKDVunb6aK?usp=sharing), folder `PVDS_PUNet`.
