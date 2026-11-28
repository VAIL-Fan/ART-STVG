<h1 align="center">Towards Long-Form Spatio-Temporal Video Grounding</h1>

<p align="center">
  <strong>ART-STVG · ECCV 2026</strong><br>
  Xin Gu, Bing Fan, Jiali Yao, Zhipeng Zhang, Yan Huang, Cheng Han, Heng Fan<sup>†</sup>, Libo Zhang<sup>†</sup><br>
  <sup>†</sup>Equal advising and corresponding authors
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2602.23294">Paper</a> ·
  <a href="https://arxiv.org/pdf/2602.23294">PDF</a> ·
  <a href="https://huggingface.co/datasets/Gstar666/LF-STVG-Test">LF-STVG Test Data</a>
</p>

This repository contains the ART-STVG research code for training on HC-STVG2 and evaluating on LF-STVG-1min, LF-STVG-3min, and LF-STVG-5min. The model class and configuration namespace are `ARTSTVG` and `MODEL.ARTSTVG`.

## Illustration of Idea

**Motivation.** Longer videos contain more unrelated activity and make target localization harder. ART-STVG explores autoregressive grounding with separate spatial and temporal memories, selecting useful context as the video progresses. The task is to recover both the target's boxes and its temporal interval from a language query. See the [paper](https://arxiv.org/abs/2602.23294) for the method and experiments.

![Comparison of existing STVG methods and the ART-STVG approach described in the paper](figures/Idea.jpeg)

## Framework

The paper combines visual and language features, selects decoder memories, and passes target-region information from spatial localization to temporal localization. The figure below shows this cascade.

![ART-STVG framework with multimodal encoding and cascaded spatial and temporal decoding](figures/framework.jpeg)

## Method and Code

ART-STVG treats the video as a streaming input and processes frame $i$ one at a time. The table maps each component of the paper to the code in this repository.

| Paper | Component | Code |
| --- | --- | --- |
| Sec. 3.1 | Multimodal encoder: projection, type/position embeddings, and 6 self-attention blocks over `[appearance, motion, text]` | [`models/grounding_model/modal_encoder.py`](models/grounding_model/modal_encoder.py) |
| Sec. 3.1 | 2D appearance backbone, ResNet-101 | [`models/vision_model/backbone.py`](models/vision_model/backbone.py) |
| Sec. 3.1 | 3D motion backbone, VidSwin-T, kept frozen and fed frames $i-1$ and $i$ | [`models/vidswin/video_swin_transformer.py`](models/vidswin/video_swin_transformer.py) |
| Sec. 3.1 | Text backbone, RoBERTa-base | [`models/language_model/bert.py`](models/language_model/bert.py) |
| Sec. 3.2 | Autoregressive decoding and the cascade from spatial to temporal grounding, including the RoI pooling of the motion feature inside the predicted box | [`models/pipeline.py`](models/pipeline.py) |
| Sec. 3.3 | Memory-augmented spatial decoder blocks | [`models/grounding_model/query_decoder.py`](models/grounding_model/query_decoder.py) |
| Sec. 3.3 | Spatial memory selection: insert the spatial query into the bank, score every memory by similarity to the text feature, keep the top $N_s$ | [`update_memory`](models/net_utils.py) in `models/net_utils.py` |
| Sec. 3.4 | Memory-augmented temporal decoder blocks | [`models/grounding_model/query_decoder.py`](models/grounding_model/query_decoder.py) |
| Sec. 3.4 | Temporal memory selection: TextTiling over the similarities of adjacent memories, keeping the event nearest the current frame | [`VideoTiling`](models/net_utils.py) and `largest_boundary_index` in `models/net_utils.py` |
| Sec. 3.2 | Spatial and temporal heads | `bbox_embed`, `temp_embed`, and `action_embed` in [`models/pipeline.py`](models/pipeline.py) |
| Sec. 3.5 | Loss: KL divergence on the start and end distributions, smooth L1 and IoU on the boxes | [`models/criterion.py`](models/criterion.py) |

Memory selection is applied through the self-attention mask of each decoder block, so a memory that is not selected is masked out rather than removed from the bank. The spatial bank keeps $N_s = 32$ memories, the value used in the paper's ablation, and the temporal tiling uses a smoothing window of 5.

### Key settings

| Setting | Value | Where |
| --- | --- | --- |
| Hidden dimension $C$ | 256 | `MODEL.ARTSTVG.HIDDEN` |
| Encoder blocks $N$ | 6 | `MODEL.ARTSTVG.ENC_LAYERS` |
| Decoder blocks $K$ | 6 | `MODEL.ARTSTVG.DEC_LAYERS` |
| Training frames per clip | 64, plus one preceding frame for the motion backbone | `INPUT.CHUNK_SIZE: 65` |
| Frame sampling rate | 3.2 FPS | `INPUT.SAMPLE_FPS` |
| Loss weights $\lambda_k$, $\lambda_l$, $\lambda_u$ | 10, 5, 4 | `SOLVER.TEMP_COEF`, `SOLVER.BBOX_COEF`, `SOLVER.GIOU_COEF` |

## Results

All numbers are from the paper. Every method, including ART-STVG, is trained **only** on the 20-second HC-STVG2 training set, so the long-form results measure generalization to much longer videos.

### Long-Form STVG

**LF-STVG-1min**

| Method | m_tIoU | m_vIoU | vIoU@0.3 | vIoU@0.5 |
| --- | ---: | ---: | ---: | ---: |
| TubeDETR | 32.5 | 20.8 | 25.7 | 8.7 |
| STCAT | 36.1 | 23.2 | 34.4 | 10.4 |
| CG-STVG | 37.2 | 24.3 | 32.6 | 10.9 |
| TA-STVG | 38.4 | 25.2 | 35.5 | 12.1 |
| Baseline (ours) | 30.1 | 19.7 | 25.5 | 8.3 |
| **ART-STVG (ours)** | **39.1** | **26.1** | **36.8** | **17.6** |

**LF-STVG-3min**

| Method | m_tIoU | m_vIoU | vIoU@0.3 | vIoU@0.5 |
| --- | ---: | ---: | ---: | ---: |
| TubeDETR | 13.6 | 6.4 | 7.2 | 2.9 |
| STCAT | 14.2 | 8.4 | 3.0 | 0.1 |
| CG-STVG | 14.2 | 8.7 | 3.2 | 0.3 |
| TA-STVG | 13.9 | 8.5 | 3.3 | 0.2 |
| Baseline (ours) | 16.2 | 10.7 | 10.5 | 4.5 |
| **ART-STVG (ours)** | **23.0** | **15.3** | **20.1** | **9.5** |

**LF-STVG-5min**

| Method | m_tIoU | m_vIoU | vIoU@0.3 | vIoU@0.5 |
| --- | ---: | ---: | ---: | ---: |
| TubeDETR | 7.8 | 3.9 | 0.7 | 0.1 |
| STCAT | 7.8 | 4.4 | 0.3 | 0.0 |
| CG-STVG | 8.1 | 4.7 | 0.3 | 0.0 |
| TA-STVG | 7.7 | 4.5 | 0.3 | 0.0 |
| Baseline (ours) | 9.2 | 5.3 | 4.5 | 1.1 |
| **ART-STVG (ours)** | **15.0** | **10.0** | **11.4** | **4.7** |

### Short-Form STVG, HC-STVG2 validation set

| Method | m_tIoU | m_vIoU | vIoU@0.3 | vIoU@0.5 |
| --- | ---: | ---: | ---: | ---: |
| TubeDETR | 53.9 | 36.4 | 58.8 | 30.6 |
| STCAT | 56.6 | 36.9 | 60.3 | 33.6 |
| STVGFormer | 58.1 | 38.7 | 65.5 | 33.8 |
| CG-STVG | 60.0 | 39.5 | 64.5 | 36.3 |
| TA-STVG | **60.4** | **40.2** | **65.8** | **36.7** |
| Baseline (ours) | 46.2 | 29.9 | 45.0 | 21.1 |
| ART-STVG (ours) | 59.2 | 39.2 | 64.4 | 33.2 |

ART-STVG is competitive on short videos while being the strongest method by a wide margin on long ones.

## Implementation

### Repository Setup

The contents of this repository correspond to the release's code directory. Run all commands below from the repository root, where `scripts/`, `models/`, and `experiments/` are located.

```bash
git clone https://github.com/HengLan/ART-STVG.git
cd ART-STVG
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

By default, data and weights are stored **beside** the repository:

```text
workspace/
├── ART-STVG/
│   ├── config/
│   ├── datasets/
│   ├── engine/
│   ├── experiments/
│   ├── models/
│   ├── scripts/
│   ├── utils/
│   └── requirements.txt
├── data/
│   ├── hc-stvg2/
│   │   ├── annos/
│   │   │   ├── train.json
│   │   │   └── test.json
│   │   └── v2_video/
│   ├── lf-stvg-1min/
│   │   ├── annos/test.json
│   │   └── video/
│   ├── lf-stvg-3min/
│   │   ├── annos/test.json
│   │   └── video/
│   └── lf-stvg-5min/
│       ├── annos/test.json
│       └── video/
└── weights/
    ├── pretrained_resnet101_checkpoint.pth
    ├── swin_tiny_patch244_window877_kinetics400_1k.pth
    ├── roberta-base/
    └── hcstvg2.pth
```

### Requirements

Install a CUDA-enabled PyTorch build and matching torchvision for your machine, followed by the project dependencies and Hugging Face download tool:

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install huggingface_hub
ffmpeg -version
```

FFmpeg must be available on `PATH`. On Debian/Ubuntu, it can be installed with `sudo apt-get install ffmpeg`.

### Dataset Preparation

**LF-STVG test sets.** The three benchmarks extend the HC-STVG2 validation clips with surrounding footage from the original YouTube videos, padding each clip on either side at random until it reaches the nominal length. The training set is unchanged. Download all three variants from [Gstar666/LF-STVG-Test](https://huggingface.co/datasets/Gstar666/LF-STVG-Test):

```bash
hf download Gstar666/LF-STVG-Test \
    --repo-type dataset \
    --local-dir ../data
```

Each variant contains 1,616 video files and `annos/test.json`, totaling approximately 91 GiB across the three variants. To download one variant, add `--include 'lf-stvg-1min/**'`, replacing the folder name as needed.

| Benchmark | Configuration | Default data directory | Video files | Median duration |
| --- | --- | --- | ---: | ---: |
| LF-STVG-1min | [`test_1min.yaml`](experiments/test_1min.yaml) | `../data/lf-stvg-1min` | 1,616 | 60.054 s |
| LF-STVG-3min | [`test_3min.yaml`](experiments/test_3min.yaml) | `../data/lf-stvg-3min` | 1,616 | 180.054 s |
| LF-STVG-5min | [`test_5min.yaml`](experiments/test_5min.yaml) | `../data/lf-stvg-5min` | 1,616 | 300.050 s |

The names indicate nominal durations; some videos are shorter. Per-file measurements and the known 5-minute annotation inconsistency are documented in the [dataset card](https://huggingface.co/datasets/Gstar666/LF-STVG-Test). The current loader skips that inconsistent item, leaving 1,615 evaluable samples in the 5-minute variant.

**HC-STVG2 training data.** Prepare the training videos and `annos/train.json` and `annos/test.json` under `../data/hc-stvg2/`. The loader accepts `v2_video/` or `video/`. These training data are separate from the LF-STVG test download. See the [HC-STVG dataset project](https://github.com/tzhhhh123/HC-STVG) for the upstream dataset resources. Input and evaluation caches are created automatically in each dataset's `data_cache/` directory.

### Model Preparation

Prepare the following initialization resources:

| Resource | Download | Local location |
| --- | --- | --- |
| ResNet-101 initialization checkpoint | [Checkpoint](https://zenodo.org/record/4721981/files/pretrained_resnet101_checkpoint.pth?download=1) | `../weights/pretrained_resnet101_checkpoint.pth` |
| Video Swin-T | [Checkpoint](https://github.com/SwinTransformer/storage/releases/download/v1.0.4/swin_tiny_patch244_window877_kinetics400_1k.pth) | `../weights/swin_tiny_patch244_window877_kinetics400_1k.pth` |
| RoBERTa-base model and tokenizer | [Model](https://huggingface.co/FacebookAI/roberta-base) | `../weights/roberta-base/` |

```bash
mkdir -p ../weights

wget -O ../weights/pretrained_resnet101_checkpoint.pth \
    'https://zenodo.org/record/4721981/files/pretrained_resnet101_checkpoint.pth?download=1'

wget -O ../weights/swin_tiny_patch244_window877_kinetics400_1k.pth \
    'https://github.com/SwinTransformer/storage/releases/download/v1.0.4/swin_tiny_patch244_window877_kinetics400_1k.pth'

hf download FacebookAI/roberta-base --local-dir ../weights/roberta-base
```

RoBERTa and Video Swin resources are needed when constructing the model for both training and testing. The ResNet backbone also loads torchvision ImageNet weights, which must be downloaded or available in the local torchvision cache. Following CG-STVG, STCAT and STVGFormer, `pretrained_resnet101_checkpoint.pth` carries the MDETR pre-training used to initialize the appearance and text backbones and the fusion module; it is **not** a trained ART-STVG evaluation checkpoint.

Resource locations can be overridden with `MODEL.WEIGHT`, `MODEL.TEXT_MODEL.PRETRAINED`, `MODEL.TEXT_MODEL.TOKENIZER`, and `MODEL.VIDEO_BACKBONE.WEIGHT`. An empty tokenizer setting uses the same directory as the text model. All relative paths are resolved from the repository root.

### Training

Train on HC-STVG2 with [`experiments/train_hcstvg2.yaml`](experiments/train_hcstvg2.yaml). The example below uses one machine with eight GPUs:

```bash
export WORKER_NUM=1
export NODE_ID=0
export WORKER_GPU=8
export WORKER_0_HOST=127.0.0.1
export PORT=29500

python3 -m torch.distributed.launch \
    --nnodes "$WORKER_NUM" \
    --node_rank "$NODE_ID" \
    --nproc_per_node "$WORKER_GPU" \
    --master_addr "$WORKER_0_HOST" \
    --master_port "$PORT" \
    scripts/train_net.py \
    --config-file experiments/train_hcstvg2.yaml \
    OUTPUT_DIR output/hcstvg \
    TENSORBOARD_DIR output/hcstvg/tensorboard
```

For multiple machines, set `WORKER_NUM` to the number of nodes and assign a distinct `NODE_ID` to each node. Use a reachable master address and the same port on every node. Data and output directories must be shared across nodes.

Checkpoints are saved in `output/hcstvg/`. Resume by keeping the same output directory and its `last_checkpoint` file.

### Evaluation

Evaluate the same trained HC-STVG2 checkpoint on all three benchmarks. Set `MODEL_WEIGHTS` to the checkpoint produced by training:

```bash
export MODEL_WEIGHTS=output/hcstvg/model_final.pth
```

**LF-STVG-1min**

```bash
python3 -m torch.distributed.launch \
    --nproc_per_node=8 \
    scripts/test_net.py \
    --config-file experiments/test_1min.yaml \
    MODEL.WEIGHT "$MODEL_WEIGHTS" \
    OUTPUT_DIR output/lf_stvg_1min
```

**LF-STVG-3min**

```bash
python3 -m torch.distributed.launch \
    --nproc_per_node=8 \
    scripts/test_net.py \
    --config-file experiments/test_3min.yaml \
    MODEL.WEIGHT "$MODEL_WEIGHTS" \
    OUTPUT_DIR output/lf_stvg_3min
```

**LF-STVG-5min**

```bash
python3 -m torch.distributed.launch \
    --nproc_per_node=8 \
    scripts/test_net.py \
    --config-file experiments/test_5min.yaml \
    MODEL.WEIGHT "$MODEL_WEIGHTS" \
    OUTPUT_DIR output/lf_stvg_5min
```

Change `--nproc_per_node` to match the available GPUs. Run these commands sequentially; concurrent runs need separate GPUs and master ports. Evaluation reports temporal IoU, video IoU, and video-IoU threshold metrics (m_tIoU, m_vIoU, vIoU@0.3 and vIoU@0.5), the metrics used in the paper. Prediction details are written to `test_results.json` in the selected output directory.

## Acknowledgement

The implementation builds on earlier video-grounding code, including [TA-STVG](https://github.com/HengLan/TA-STVG), and uses evaluation utilities derived from [TubeDETR](https://github.com/antoyang/TubeDETR).

## Citation

⭐ If this work supports your research, please consider giving the repository a star and citing the [paper](https://arxiv.org/abs/2602.23294):

```bibtex
@misc{gu2026towardslongformspatiotemporalvideo,
  title={Towards Long-Form Spatio-Temporal Video Grounding},
  author={Xin Gu and Bing Fan and Jiali Yao and Zhipeng Zhang and Yan Huang and Cheng Han and Heng Fan and Libo Zhang},
  year={2026},
  eprint={2602.23294},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2602.23294}
}
```
