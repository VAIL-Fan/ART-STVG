import torch

from models.pipeline import smooth_features
from utils.misc import NestedTensor


@torch.no_grad()
def forward_chunks(cfg, model, videos, texts, targets, device):
    if len(videos.durations) != 1 or videos.durations[0] <= 0:
        raise ValueError("Inference expects one nonempty video per GPU.")
    chunk_size = cfg.INPUT.CHUNK_SIZE
    if not 0 < chunk_size <= cfg.INPUT.MAX_VIDEO_LEN:
        raise ValueError("CHUNK_SIZE must be positive and at most MAX_VIDEO_LEN.")

    spatial = [[] for _ in range(cfg.MODEL.ARTSTVG.DEC_LAYERS)]
    temporal = [[] for _ in range(cfg.MODEL.ARTSTVG.DEC_LAYERS)]
    parts = []
    for start in range(0, videos.durations[0], chunk_size):
        end = min(start + chunk_size, videos.durations[0])
        mask = videos.mask[start:end] if videos.mask is not None else None
        chunk = NestedTensor(videos.tensors[start:end], mask, [end - start]).to(device)
        chunk_targets = [{**targets[0], "durations": [end - start],
                          "frame_ids": targets[0]["frame_ids"][start:end]}]
        outputs, spatial, temporal = model(
            chunk, texts, chunk_targets, spatial, temporal, smooth=False
        )

        parts.append({"pred_boxes": outputs["pred_boxes"], "pred_sted": outputs["pred_sted"]})
        del outputs, chunk

    boxes = torch.cat([part["pred_boxes"] for part in parts], dim=0)
    temporal_logits = torch.cat([part["pred_sted"] for part in parts], dim=1)

    temporal_logits = torch.stack([smooth_features(video, 3) for video in temporal_logits])
    return {"pred_boxes": boxes, "pred_sted": temporal_logits}
