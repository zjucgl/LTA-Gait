# LTA-Gait: In-Network Temporal Activation of Large Vision Models for Gait Recognition

## Abstract

While gait recognition based on Large Vision Models (LVMs) benefits from powerful spatial representations, existing paradigms often reduce video sequences to unordered image sets, inherently neglecting the inter-frame temporal causality. To bridge the modal gap between static image perception and dynamic video understanding, we propose the **Layer-wise Spatio-Temporal Activation (LTA)** framework and the **LTA-Gait** model.

Leveraging the linear complexity of State Space Models (SSM), our method resolves the "depth-efficiency paradox" associated with introducing temporal modeling into deep LVMs, achieving full-level dense temporal activation for the first time. Addressing the challenges of recursive noise sensitivity and spatio-temporal granularity misalignment specific to gait video, we design an **Anatomy-Aware Temporal Adapter (AATA)**. By introducing an input-output synergistic dual-gating mechanism, we employ hard topological constraints at the input to block noise propagation at the source, while utilizing adaptive soft gating at the output to ensure fine-tuning stability.

---



### Data Preparation

1. **Preprocess RGB Data**
   ```bash
   python datasets/pretreatment_rgb.py --input_path /path/to/raw/data --output_path /path/to/processed/data
   ```

2. **Update Config**
   
   Modify `dataset_root` in config files:
   ```yaml
   data_cfg:
     dataset_root: /path/to/processed/data
   ```

### Dataset Structure
```
datasets/
├── CCPG/
│   ├── CCPG.json          # Partition file
│   └── processed_data/    # Preprocessed RGB frames
├── CCGR/
│   └── ...
└── CASIA-B/
    └── ...
```

---

## Training

### Single-GPU Training
```bash
python opengait/main.py \
    --cfgs ./configs/LTA-Gait/LTA_Gait_CCPG.yaml \
    --phase train
```

### Multi-GPU Training (Recommended)
```bash
# 2 GPUs
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
    --nproc_per_node=2 \
    opengait/main.py \
    --cfgs ./configs/LTA-Gait/LTA_Gait_CCPG.yaml \
    --phase train

# 4 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
    --nproc_per_node=4 \
    opengait/main.py \
    --cfgs ./configs/LTA-Gait/LTA_Gait_CCPG.yaml \
    --phase train
```

### Training Configuration

Key hyperparameters in `configs/LTA-Gait/LTA_Gait_CCPG.yaml`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `batch_size` | [8, 4] | [Identities, Sequences per ID] |
| `frames_num_fixed` | 48 | Fixed frames for training |
| `total_iter` | 30000 | Total training iterations |
| `lr` | 0.1 | Initial learning rate |
| `milestones` | [15000, 25000] | LR decay steps |

---

## Evaluation

### Run Evaluation
```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
    --nproc_per_node=2 \
    opengait/main.py \
    --cfgs ./configs/LTA-Gait/LTA_Gait_CCPG.yaml \
    --phase test
```

### Expected Results

#### CCPG Dataset

| Method | CL (%) | UP (%) | DN (%) | BG (%) | Avg (%) |
|--------|--------|--------|--------|--------|---------|
| GaitBase | 58.2 | 79.9 | 75.7 | 92.9 | 76.7 |
| BigGait | 72.9 | 93.7 | 92.5 | 96.4 | 88.9 |
| BiggerGait | 90.5 | 96.9 | 96.4 | 97.6 | 95.4 |
| **LTA-Gait (Ours)** | **91.4** | **97.2** | **96.8** | **97.7** | **95.8** |



## Model Architecture

### Key Components

```
LTA-Gait
├── Frozen DINOv2 Backbone          # Pretrained LVM for spatial features
├── Anatomy-Aware Temporal Adapter  # AATA modules at each layer group
│   ├── Hard Topological Constraint # Input-side noise blocking
│   ├── Mamba/SSM Core              # Linear-complexity temporal modeling
│   └── Soft Semantic Gating        # Output-side adaptive modulation
├── Progressive Temporal Kernels    # K=3→5 for granularity alignment
└── Gait Recognition Head           # Feature aggregation & classification
```

### Dual-Gating Mechanism

| Component | Function |
|-----------|----------|
| **Hard Gate (Input)** | Uses human semantic masks to block background noise from entering SSM recursion |
| **Soft Gate (Output)** | Zero-initialized adaptive gating for stable fine-tuning |

---


## Ablation Studies

### Effect of Dual-Gating

| Mask | Soft Gate | Zero-Init | Avg (%) |
|:----:|:---------:|:---------:|:-------:|
| ✗ | ✗ | ✗ | 90.6 |
| ✓ | ✗ | ✗ | 89.9 |
| ✗ | ✓ | ✓ | 92.3 |
| ✓ | ✓ | ✓ | **94.1** |

### Temporal Kernel Strategy

| Strategy | Avg (%) |
|----------|:-------:|
| Fixed K=2 | 94.2 |
| Fixed K=4 | 93.6 |
| Progressive 3→7 | 93.8 |
| **Progressive 3→5 (Ours)** | **94.5** |

---



## Acknowledgments

- This work is built upon [OpenGait](https://github.com/ShiqiYu/OpenGait) framework

---

