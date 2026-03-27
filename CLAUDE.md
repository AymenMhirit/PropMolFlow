# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**PropMolFlow** is a property-guided 3D molecule generation model using geometry-complete flow matching, published in Nature Computational Science (2026). It generates 3D molecules conditioned on specified physicochemical properties (alpha, cv, gap, homo, lumo, mu) using QM9 dataset.

## Environment Setup

```bash
conda env create -f environment.yml
conda activate propmolflow
pip install -e .
```

For manual setup (CUDA 12.8):
```bash
mamba create -n propmolflow python=3.12 nvidia/label/cuda-12.8.1::cuda-toolkit
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install torch-cluster torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.7.0%2Bcu128.html
pip install pytorch-lightning==2.5.2 networkx==3.1 einops==0.8.1 rdkit==2025.3.5 py3Dmol==2.5.2 useful-rdkit-utils==0.90
pip install torchtyping ase wandb posebusters
mamba install -c dglteam/label/th24_cu124 dgl=2.4.0.th24.cu124
pip install -e .
```

## Common Commands

**Data preprocessing:**
```bash
python process_qm9_cond.py --config=configs/without_gaussian_expansion/alpha_sum.yaml
```

**Training:**
```bash
python train.py --config=configs/without_gaussian_expansion/alpha_sum.yaml
# Resume from checkpoint:
python train.py --resume=checkpoints/in-distribution/alpha/epoch=1845-step=721785.ckpt --config=configs/without_gaussian_expansion/alpha_sum.yaml
```

**Sampling/inference:**
```bash
python sample_condition.py \
  --model_checkpoint "checkpoints/in-distribution/alpha/epoch=1845-step=721785.ckpt" \
  --n_mols 10000 --max_batch_size 128 --n_timesteps 100 \
  --properties_handle_method "sum" \
  --multilple_values_file "sampling_input/in_distribution_sampling/train_half_sampled_values_alpha.npy" \
  --number_of_atoms "sampling_input/in_distribution_sampling/train_half_sampled_no_atoms_alpha.npy" \
  --property_name "alpha" \
  --normalization_file_path "data/qm9/train_data_property_normalization.pt" \
  --output_file "output.sdf" --analyze
```

**Train/test property regressor:**
```bash
python propmolflow/property_regressor/train_regressor.py --config=propmolflow/property_regressor/configs/regressor_alpha.yaml
python propmolflow/property_regressor/test_regressor.py \
  --checkpoint=<ckpt_path> --config=propmolflow/property_regressor/configs/test.yaml \
  --input=<samples.sdf> --output=<results.pt> \
  --properties_values=<values.npy> --property_name=alpha
```

## Architecture

### Core Model (`propmolflow/models/`)
- **`flowmol.py`** — Main PyTorch Lightning module (`FlowMol`). Orchestrates training/validation/sampling; connects all sub-components.
- **`vector_field.py`** — GVP-based equivariant neural network backbone; the primary neural network used during training and sampling.
- **`ctmc_vector_field.py`** — Continuous-Time Markov Chain variant of the vector field for discrete features (atom types, bond types, charges, rings).
- **`gvp.py`** — Geometric Vector Perceptron layers for SE(3)-equivariant message passing.
- **`property_embeddings.py`** — Embeds scalar property values (with optional Gaussian expansion) into the network.
- **`interpolant_scheduler.py`** — Controls flow matching interpolation schedules (linear/cosine) per feature type.

### Data Pipeline (`propmolflow/data_processing/`)
- **`dataset.py`** — Loads processed molecular graphs; handles QM9 and custom datasets.
- **`data_module.py`** — PyTorch Lightning `DataModule`; manages train/val/test splits.
- **`priors.py`** — Prior distributions for flow matching (CTMC for discrete features, centered-normal for coordinates, uniform simplex for bonds).
- **`samplers.py`** — Batch samplers that group molecules by atom count for efficient batching.
- **`geom.py` / `prealign.py`** — 3D geometry preprocessing and molecular alignment.

### Analysis & Evaluation (`propmolflow/analysis/`)
- **`metrics.py`** — `SampleAnalyzer`: computes validity and stability of generated molecules.
- **`propmolflow_metrics.py`** — Higher-level metrics: validity, uniqueness, novelty.
- **`molecule_builder.py`** — Reconstructs RDKit molecule objects from generated node/edge features.

### Property Regressor (`propmolflow/property_regressor/`)
- Standalone GVP-based regressor used post-sampling to evaluate property prediction accuracy (MAE).
- Has its own training (`train_regressor.py`), evaluation (`test_regressor.py`), and configs.

## Configuration System

Training is controlled entirely by YAML configs in `configs/`:
- `configs/with_gaussian_expansion/` — Configs using Gaussian expansion on property embeddings (e.g., `alpha_sum.yaml`)
- `configs/without_gaussian_expansion/` — Configs without Gaussian expansion

Config naming: `{property}_{handling_method}.yaml` where:
- **property**: alpha, cv, gap, homo, lumo, mu
- **handling_method**: sum, multiply, concatenate, concatenate_sum, concatenate_multiply

Key YAML sections: `checkpointing`, `dataset`, `model_setting`, `interpolant_scheduler`, `lr_scheduler`, `mol_fm`, `vector_field`, `wandb`, `training`.

The `conditioning` block in `dataset` controls which property is used and how normalization is applied.

## Key Design Decisions

- **Mixed discrete/continuous flow matching**: Coordinates use continuous flows; atom types, bond types, ring membership, and charges use CTMC (discrete).
- **GVP equivariance**: The network is SE(3)-equivariant by construction — coordinate outputs transform correctly under rotation/translation.
- **Gaussian expansion**: Property scalars can optionally be expanded to a basis of Gaussians before embedding, controlled per-config.
- **Batch by atom count**: Molecules are grouped by number of atoms in batches (see `samplers.py`) to avoid excessive padding.

## Custom Dataset Integration

See `CustomDataset/` for an example of integrating a non-QM9 dataset (QMe14S). The key steps are preprocessing raw SDF+CSV into graph tensors following the same schema as `data/qm9/`.
