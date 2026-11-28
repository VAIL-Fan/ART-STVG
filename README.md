# Towards Long-Form Spatio-Temporal Video Grounding

🔮 Welcome to the official code repository for [**ART-STVG: Towards Long-Form Spatio-Temporal Video Grounding**](https://arxiv.org/abs/2602.23294), ECCV 2026. We're excited to share our work with you!

Xin Gu, Bing Fan, Jiali Yao, Zhipeng Zhang, Yan Huang, Cheng Han, Heng Fan<sup>†</sup>, Libo Zhang<sup>†</sup> &nbsp;(<sup>†</sup>equal advising and corresponding authors)

## Illustration of Idea

💡 ***A picture is worth a thousand words!*** <br>Real videos last minutes or even hours, but existing STVG methods must see the whole video at once. Can we instead ground the target by reading the video frame by frame, like a stream? Yes!

![ART-STVG](figures/Idea.jpeg)
**Figure:** Illustration of and comparison between (a) existing (SF-)STVG methods that process all frames in one time, and (b) our ART-STVG that processes one frame at a time and is more suitable for long videos in LF-STVG.

## Framework

![ART-STVG](figures/framework.jpeg)
**Figure:** Overview of our method, which consists of a multimodal encoder for feature extraction and an autoregressive decoder with ***cascade connection*** for target localization frame by frame. Spatial and temporal ***memory banks***, together with ***memory selection***, provide the relevant historical context to each decoder. More details can be seen in the [**paper**](https://arxiv.org/abs/2602.23294).

### From Paper to Code

| Paper | Component | Code |
| :---- | :---- | :---- |
| Sec. 3.1 | Multimodal encoder: projection, type and position embeddings, and 6 self-attention blocks over `[appearance, motion, text]` | [`models/grounding_model/modal_encoder.py`](models/grounding_model/modal_encoder.py) |
| Sec. 3.1 | 2D appearance backbone (ResNet-101), 3D motion backbone (VidSwin-T, frozen, fed frames $i-1$ and $i$), text backbone (RoBERTa-base) | [`vision_model/backbone.py`](models/vision_model/backbone.py), [`vidswin/`](models/vidswin/video_swin_transformer.py), [`language_model/bert.py`](models/language_model/bert.py) |
| Sec. 3.2 | Autoregressive decoding and the cascade connection, including RoI pooling of the motion feature inside the predicted box | [`models/pipeline.py`](models/pipeline.py) |
| Sec. 3.3 / 3.4 | Memory-augmented spatial and temporal decoder blocks | [`models/grounding_model/query_decoder.py`](models/grounding_model/query_decoder.py) |
| Sec. 3.3 | ***Spatial memory selection***: insert the query into the bank, score each memory by similarity to the text feature, keep the top $N_s$ ($N_s=32$) | `update_memory` in [`models/net_utils.py`](models/net_utils.py) |
| Sec. 3.4 | ***Temporal memory selection***: TextTiling over similarities of adjacent memories, keeping only the event nearest the current frame | `VideoTiling`, `largest_boundary_index` in [`models/net_utils.py`](models/net_utils.py) |
| Sec. 3.5 | Loss: KL divergence on start and end distributions, smooth L1 and IoU on boxes | [`models/criterion.py`](models/criterion.py) |

Memory selection is applied through the self-attention mask of each decoder block, so an unselected memory is masked out rather than dropped from the bank.

## Implementation

### Dataset Preparation

The used datasets are placed in a `data` folder beside the repository, with the following structure.

```
data
|_ hc-stvg2
|  |_ v2_video
|  |  |_ [video name 0].mp4
|  |  |_ ...
|  |_ annos
|  |  |_ train.json
|  |  |_ test.json
|  |_ data_cache
|  |  |_ ...
|_ lf-stvg-1min
|  |_ video
|  |  |_ [video name 0].mp4
|  |  |_ ...
|  |_ annos
|  |  |_ test.json
|  |_ data_cache
|  |  |_ ...
|_ lf-stvg-3min
|  |_ ...
|_ lf-stvg-5min
|  |_ ...
```

The download link for the above-mentioned document is as follows:

**lf-stvg-1min / 3min / 5min**: [video + annos](https://huggingface.co/datasets/Gstar666/LF-STVG-Test)

**hc-stvg2**: [v2_video, annos](https://github.com/tzhhhh123/HC-STVG)

The three LF-STVG benchmarks extend the HC-STVG2 **validation** clips with surrounding footage from the original YouTube videos, padding each clip on either side at random until it reaches the nominal length; the training set is unchanged. Each variant holds 1,616 videos and `annos/test.json`, about 91 GiB in total. To download them all:

```shell
hf download Gstar666/LF-STVG-Test --repo-type dataset --local-dir ../data
```

Add `--include 'lf-stvg-1min/**'` for a single variant. The `data_cache` folders are built automatically on the first run.

### Model Preparation

The used initialization weights are placed in a `weights` folder beside the repository.

[ResNet-101](https://zenodo.org/record/4721981/files/pretrained_resnet101_checkpoint.pth?download=1),
[VidSwin-T](https://github.com/SwinTransformer/storage/releases/download/v1.0.4/swin_tiny_patch244_window877_kinetics400_1k.pth),
[roberta-base](https://huggingface.co/FacebookAI/roberta-base)

Following CG-STVG, STCAT and STVGFormer, the ResNet-101 checkpoint carries the MDETR pre-training used to initialize the appearance and text backbones and the fusion module. Their paths can be overridden with `MODEL.WEIGHT`, `MODEL.TEXT_MODEL.PRETRAINED`, `MODEL.TEXT_MODEL.TOKENIZER` and `MODEL.VIDEO_BACKBONE.WEIGHT`.

### Requirements

The code has been tested and verified using PyTorch 2.4.0, torchvision 0.19.0 and CUDA 12.1 on Python 3.10. However, compatibility with other versions is also likely. To install the necessary requirements, please use the commands provided below:

```shell
pip3 install -r requirements.txt
apt install ffmpeg -y
```

### Training

ART-STVG is trained on the HC-STVG2 training set only. Please utilize the script provided below:

```shell
# run for HC-STVG2
python3 -m torch.distributed.launch \
    --nproc_per_node=8 \
    scripts/train_net.py \
    --config-file "experiments/train_hcstvg2.yaml" \
    OUTPUT_DIR output/hcstvg2 \
    TENSORBOARD_DIR output/hcstvg2
```

For additional training options, such as utilizing different hyper-parameters, please adjust the configuration as needed: `experiments/train_hcstvg2.yaml`.

### Evaluation

The same HC-STVG2 checkpoint is evaluated on all three long-form benchmarks. Please utilize the script provided below:

```shell
# run for LF-STVG-1min
python3 -m torch.distributed.launch \
 --nproc_per_node=8 \
 scripts/test_net.py \
 --config-file "experiments/test_1min.yaml" \
 MODEL.WEIGHT [Trained Model Weights] \
 OUTPUT_DIR output/lf_stvg_1min

# run for LF-STVG-3min
python3 -m torch.distributed.launch \
 --nproc_per_node=8 \
 scripts/test_net.py \
 --config-file "experiments/test_3min.yaml" \
 MODEL.WEIGHT [Trained Model Weights] \
 OUTPUT_DIR output/lf_stvg_3min

# run for LF-STVG-5min
python3 -m torch.distributed.launch \
 --nproc_per_node=8 \
 scripts/test_net.py \
 --config-file "experiments/test_5min.yaml" \
 MODEL.WEIGHT [Trained Model Weights] \
 OUTPUT_DIR output/lf_stvg_5min
```

Evaluation reports m_tIoU, m_vIoU, vIoU@0.3 and vIoU@0.5, and writes the predictions to `test_results.json` in the output directory.

## Experiments

🎏 ART-STVG largely outperforms current approaches on the long-form benchmarks **LF-STVG-1min**, **LF-STVG-3min** and **LF-STVG-5min**, while staying competitive on short-form [**HCSTVG-v2**](https://github.com/tzhhhh123/HC-STVG), as shown below. Note that all methods, including ours, are trained **exclusively** on the 20-second HC-STVG2 training set, and that the baseline is our ART-STVG without memory.

### Results on LF-STVG

<table>
  <tr>
    <td rowspan="2" align="right"><b>Methods</b></td>
    <td colspan="4" align="center"><b>LF-STVG-1min</b></td>
    <td colspan="4" align="center"><b>LF-STVG-3min</b></td>
    <td colspan="4" align="center"><b>LF-STVG-5min</b></td>
  </tr>
  <tr>
    <td align="center"><b>m_tIoU</b></td>
    <td align="center"><b>m_vIoU</b></td>
    <td align="center"><b>vIoU@0.3</b></td>
    <td align="center"><b>vIoU@0.5</b></td>
    <td align="center"><b>m_tIoU</b></td>
    <td align="center"><b>m_vIoU</b></td>
    <td align="center"><b>vIoU@0.3</b></td>
    <td align="center"><b>vIoU@0.5</b></td>
    <td align="center"><b>m_tIoU</b></td>
    <td align="center"><b>m_vIoU</b></td>
    <td align="center"><b>vIoU@0.3</b></td>
    <td align="center"><b>vIoU@0.5</b></td>
  </tr>
  <tr>
    <td align="right">TubeDETR<sub>[CVPR'2022]</sub></td>
    <td align="center">32.5</td><td align="center">20.8</td><td align="center">25.7</td><td align="center">8.7</td>
    <td align="center">13.6</td><td align="center">6.4</td><td align="center">7.2</td><td align="center">2.9</td>
    <td align="center">7.8</td><td align="center">3.9</td><td align="center">0.7</td><td align="center">0.1</td>
  </tr>
  <tr>
    <td align="right">STCAT<sub>[NeurIPS'2022]</sub></td>
    <td align="center">36.1</td><td align="center">23.2</td><td align="center">34.4</td><td align="center">10.4</td>
    <td align="center">14.2</td><td align="center">8.4</td><td align="center">3.0</td><td align="center">0.1</td>
    <td align="center">7.8</td><td align="center">4.4</td><td align="center">0.3</td><td align="center">0.0</td>
  </tr>
  <tr>
    <td align="right">CG-STVG<sub>[CVPR'2024]</sub></td>
    <td align="center">37.2</td><td align="center">24.3</td><td align="center">32.6</td><td align="center">10.9</td>
    <td align="center">14.2</td><td align="center">8.7</td><td align="center">3.2</td><td align="center">0.3</td>
    <td align="center">8.1</td><td align="center">4.7</td><td align="center">0.3</td><td align="center">0.0</td>
  </tr>
  <tr>
    <td align="right">TA-STVG<sub>[ICLR'2025]</sub></td>
    <td align="center">38.4</td><td align="center">25.2</td><td align="center">35.5</td><td align="center">12.1</td>
    <td align="center">13.9</td><td align="center">8.5</td><td align="center">3.3</td><td align="center">0.2</td>
    <td align="center">7.7</td><td align="center">4.5</td><td align="center">0.3</td><td align="center">0.0</td>
  </tr>
  <tr>
    <td align="right">Baseline (ours)</td>
    <td align="center">30.1</td><td align="center">19.7</td><td align="center">25.5</td><td align="center">8.3</td>
    <td align="center">16.2</td><td align="center">10.7</td><td align="center">10.5</td><td align="center">4.5</td>
    <td align="center">9.2</td><td align="center">5.3</td><td align="center">4.5</td><td align="center">1.1</td>
  </tr>
  <tr>
    <td align="right">ART-STVG (ours)</td>
    <td align="center"><b>39.1</b> <sub>(+9.0)</sub></td>
    <td align="center"><b>26.1</b> <sub>(+6.4)</sub></td>
    <td align="center"><b>36.8</b> <sub>(+11.3)</sub></td>
    <td align="center"><b>17.6</b> <sub>(+9.3)</sub></td>
    <td align="center"><b>23.0</b> <sub>(+6.8)</sub></td>
    <td align="center"><b>15.3</b> <sub>(+4.6)</sub></td>
    <td align="center"><b>20.1</b> <sub>(+9.6)</sub></td>
    <td align="center"><b>9.5</b> <sub>(+5.0)</sub></td>
    <td align="center"><b>15.0</b> <sub>(+5.8)</sub></td>
    <td align="center"><b>10.0</b> <sub>(+4.7)</sub></td>
    <td align="center"><b>11.4</b> <sub>(+6.9)</sub></td>
    <td align="center"><b>4.7</b> <sub>(+3.6)</sub></td>
  </tr>
</table>

Gains in parentheses are over our baseline.

### Results on HCSTVG-v2 (Short-Form STVG)

|  Methods   | m_tIoU | m_vIoU | vIoU@0.3 | vIoU@0.5  |
|  ----:  | :----:  | :----: | :----: | :----: |
|2D-Tan<sub>[arxiv'2021]</sub> | - | 30.4 | 50.4 | 18.8 |
|MMN<sub>[AAAI'2022]</sub> | - | 30.3 | 49.0 | 25.6 |
|TubeDETR<sub>[CVPR'2022]</sub> | 53.9 | 36.4 | 58.8 | 30.6 |
|STCAT<sub>[NeurIPS'2022]</sub> | 56.6 | 36.9 | 60.3 | 33.6 |
|STVGFormer<sub>[CVPR'2023]</sub> | 58.1 | 38.7 | 65.5 | 33.8 |
|CG-STVG<sub>[CVPR'2024]</sub> | 60.0 | 39.5 | 64.5 | 36.3 |
|TA-STVG<sub>[ICLR'2025]</sub> | **60.4** | **40.2** | **65.8** | **36.7** |
|Baseline (ours) | 46.2 | 29.9 | 45.0 | 21.1 |
|ART-STVG (ours) | 59.2<sub>(+13.0)</sub> | 39.2<sub>(+9.3)</sub> | 64.4<sub>(+19.4)</sub> | 33.2<sub>(+12.1)</sub> |

## Acknowledgement

This repo is partly based on the open-source release from [TA-STVG](https://github.com/HengLan/TA-STVG) and the evaluation metric implementation is borrowed from [TubeDETR](https://github.com/antoyang/TubeDETR) for a fair comparison.

## Citation

⭐ If you find this repository useful, please consider giving it a star and citing it:
```
@inproceedings{gu2026towards,
  title={Towards Long-Form Spatio-Temporal Video Grounding},
  author={Gu, Xin and Fan, Bing and Yao, Jiali and Zhang, Zhipeng and Huang, Yan and Han, Cheng and Fan, Heng and Zhang, Libo},
  booktitle={European Conference on Computer Vision},
  year={2026}
}
```
