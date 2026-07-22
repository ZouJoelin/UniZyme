# UniZyme

## 📑 Introduction
UniZyme is a multi-task enzyme property prediction project based on protein structure graphs. The open-source release is organized around two fixed modes:

- main-task mode: `pHopt`, `Topt`, `Tm`, `sol`
- pretraining mode: `pHenv`, `Togt`

<img src="img/architecture.png" alt="architecture">

The repository contains the cleaned training code, the dataset preprocessing notebook, the feature extraction pipeline, a demo package, and command-line shell wrappers under `scripts/`.

### Tasks

| Task | Type | Mode | Description |
| --- | --- | --- | --- |
| `pHopt` | regression | main | optimal pH |
| `Topt` | regression | main | optimal temperature |
| `Tm` | regression | main | melting temperature |
| `sol` | classification | main | solubility |
| `pHenv` | regression | pretraining | environmental pH |
| `Togt` | regression | pretraining | organism growth temperature |

Prediction entrypoints are restricted as follows:

- `predict_main.sh` supports `pHopt`, `Topt`, `Tm`, `sol`
- `predict_pretraining.sh` supports `pHenv`, `Togt`

----
## 🚀 Environment Setup

### 1. Create the base conda environment

```bash
cd UniZyme
conda env create -f environment.yml
conda activate UniZyme
```

`environment.yml` contains the common Python runtime and general scientific dependencies.

### 2. Install the PyTorch and geometric stack

```bash
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116
pip install torch_geometric==2.1.0.post1
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-1.13.1+cu116.html
pip install torchdrug==0.2.1 torchmetrics
# Note: If your machine requires a different CUDA or CPU-only PyTorch build, adjust the PyTorch-related lines accordingly before installation.

```

### 3. Extra Tools:

UniZyme needs two non-repo assets for full feature extraction and offline reproduction.

- DSSP
Place the `mkdssp` executable at ``./tools/mkdssp``. You can obtain the binary from the official DSSP repository.

- ProtTrans
Download the ProtTrans weights from the official Zenodo release:
` https://zenodo.org/records/4644188`. Unzip it to directory `./tools/Prot-T5-XL-U50/`.


----
## 🧬 Release Assets

The GitHub repository is intended to stay lightweight. Large data and checkpoints should be distributed through release packages instead of Git history.

### 1. Checkpoints
- required for inference
- `UniZyme-checkpoints.zip`: `https://zenodo.org/records/21476833/files/UniZyme-checkpoints.zip`, extract to `./checkpoints/`

### 2. Training data (Optional)
- required for reproducing data preprocessing and training
- `UniZyme-data.zip`: `https://zenodo.org/records/21476833/files/UniZyme-data.zip`, extract to `./data/`
### 3. Structure files (Optional)
- required for reproducing training. If you do not use the release `UniZyme-main-pdb.zip`, make sure your own PDB files follow the naming scheme expected by `features/get_features.py`.
- `UniZyme-main-pdb.zip`: `https://zenodo.org/records/21476833/files/UniZyme-main-pdb.zip`, extract to `./features/main/pdb/`
- `UniZyme-pretraining-pdb.zip`: `https://zenodo.org/records/21476833/files/UniZyme-pretraining-pdb.zip`, extract to `./features/pretraining/pdb/`


----
## 🔥 Quick Start

The repository already includes a small demo FASTA and precomputed demo features.

### 1. Prepare your input fasta and structure files
The input fasta file is `./demo/input.fasta`, and the structure files are under `./demo/features/pdb/`.

### 2. Feature Preparation
```bash
INPUT_PDB_DIR=./demo/features/pdb \
OUTPUT_FEATURE_DIR=./demo/features/ \
GPU=0 \
bash scripts/extract_features.sh
```

### 3. Run demo prediction
```bash
CHECKPOINT_FILEPATH=./checkpoints/checkpoint.pth \
OUTPUT_FILENAME=./demo/prediction.csv \
GPU=0 \
bash scripts/predict_demo.sh
```

----
## 📚 Run on your own data

### Dataset Preprocessing 
Steps for dataset preprocessing is provided in `dataset_preprocess.ipynb`. The notebook reads the raw CSV files, performs cleaning and filtering, and outputs the final CSV files used for training is provided in [UniZyme-data.zip](https://zenodo.org/records/21476833/files/UniZyme-data.zip).


### Feature Extraction
If you have already placed:
- structures under `./features/main/pdb/`
- DSSP at `./tools/mkdssp`
- ProtTrans under `./tools/ProtTrans/Prot-T5-XL-U50/`

then the wrapper script can auto-detect the local tools:
```bash
INPUT_PDB_DIR=./features/main/pdb \
OUTPUT_FEATURE_DIR=./features/main/ \
GPU=0 \
bash scripts/extract_features.sh
```

You can explicitly set the tool paths if needed:
```bash
INPUT_PDB_DIR=./features/main/pdb \
OUTPUT_FEATURE_DIR=./features/main/ \
DSSP_BINARY=./tools/mkdssp \
PROTTRANS_MODEL_NAME_OR_PATH=./tools/Prot-T5-XL-U50 \
GPU=0 \
bash scripts/extract_features.sh --overwrite --steps seq_coord prottrans dssp
```


### Training

- from scratch
```bash
FEATURE_DIR=/path/to/main_multitask_features \
GPU=0 \
bash scripts/train_main.sh
```

- from a pretraining checkpoint
```bash
FEATURE_DIR=/path/to/main_multitask_features \
PRETRAINED_CHECKPOINT_FILEPATH=./checkpoints/checkpoint_pretraining.pth \
GPU=0 \
bash scripts/train_main_from_pretrained.sh
```

Training outputs are written under `outputs/<run_id>/`.


### Pretraining

```bash
FEATURE_DIR=/path/to/pHenvTogt_features \
GPU=0 \
bash scripts/train_pretraining.sh
```


### Evaluation

#### 1. Main-task evaluation
```bash
FEATURE_DIR=/path/to/main_multitask_features \
CHECKPOINT_FILEPATH=./checkpoints/checkpoint.pth \
OUTPUT_FILENAME=./outputs/evaluate_main.csv \
GPU=0 \
bash scripts/evaluate_main.sh
```

#### 2. Pretraining evaluation
```bash
FEATURE_DIR=/path/to/pHenvTogt_features \
CHECKPOINT_FILEPATH=./checkpoints/checkpoint_pretraining.pth \
OUTPUT_FILENAME=./outputs/evaluate_pretraining.csv \
GPU=0 \
bash scripts/evaluate_pretraining.sh
```

### Prediction

- Main-task prediction
```bash
FASTA_FILEPATH=/path/to/input.fasta \
FEATURE_DIR=/path/to/main_multitask_features \
CHECKPOINT_FILEPATH=./checkpoints/checkpoint.pth \
TASKS="pHopt Topt Tm sol" \
OUTPUT_FILENAME=./outputs/predict_main.csv \
GPU=0 \
bash scripts/predict_main.sh
```

- Pretraining-task prediction
```bash
FASTA_FILEPATH=/path/to/input.fasta \
FEATURE_DIR=/path/to/pHenvTogt_features \
CHECKPOINT_FILEPATH=./checkpoints/checkpoint_pretraining.pth \
TASKS="pHenv Togt" \
OUTPUT_FILENAME=./outputs/predict_pretraining.csv \
GPU=0 \
bash scripts/predict_pretraining.sh
```

## 🙌 Citation and contact

