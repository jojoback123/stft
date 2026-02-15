# STFT + CNN-FasterViT Bearing Fault Diagnosis

This project is a standalone skeleton aligned with the original repository layout.

## Structure

- `data/`: raw and processed data
- `fig/`: training curves and confusion matrix outputs
- `model/`: model modules
  - `backbone/`: FasterViT-like backbone
  - `rep/`: CNN stem blocks (RepVGG, MobileOne, DDB, ACNet style)
- `getSTFTData.py`: STFT preprocessing pipeline
- `train.py`: training entry
- `utils.py`: dataset, dataloader, train/eval helpers

## Quick Start

1. Configure dataset paths in:

`configs/datasets.json`

- `datasets.CWRU.mat_root`: CWRU `.mat` root
- `datasets.PU.mat_root`: PU `.mat` root

2. Build index from `.mat` (CWRU + PU):

```bash
python STFT/build_dataset.py --config configs/datasets.json --out_csv data/meta/index.csv
```

3. Build train/val/test splits (grouped by source file + signal key):

```bash
python STFT/make_splits.py --index_csv data/meta/index.csv --out_dir data/splits
```

4. Build STFT tensors:

```bash
python STFT/build_stft.py --splits_dir data/splits --out_root data/processed/stft_npy
```

Optional STFT ablation examples:

```bash
python STFT/build_stft.py --splits_dir data/splits --out_root data/processed/stft_npy_nfft512 --n_fft 512 --hop_length 128 --win_length 512
```

5. Train:

```bash
python train.py --data_root data/processed/stft_npy --num_classes 3 --epochs 50 --use_manifest
```

## Ablation

Edit plan:

`experiments/ablation_plan.csv`

Run:

```bash
python experiments/run_ablation.py --plan experiments/ablation_plan.csv --save_root fig/ablation
```

---

Raw folder example (optional if you use absolute `mat_root` paths):

```text
STFT_FasterViT/data/raw/
  Normal/
    a.npy
  IR/
    b.npy
  OR/
    c.npy
```

```text
STFT_FasterViT/data/raw/
  CWRU/
  PU/
```

Legacy quick start (single folder input):

```bash
python STFT/getSTFTData.py --input_root data/raw --output_root data/processed
```
