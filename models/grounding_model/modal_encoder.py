import copy
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from typing import Optional, Tuple

from utils.misc import NestedTensor
from .position_encoding import SeqEmbeddingLearned, SeqEmbeddingSine


class CrossModalEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        d_model = cfg.MODEL.ARTSTVG.HIDDEN
        nhead = cfg.MODEL.ARTSTVG.HEADS
        dim_feedforward = cfg.MODEL.ARTSTVG.FFN_DIM
        dropout = cfg.MODEL.ARTSTVG.DROPOUT
        activation = "relu"
        num_layers = cfg.MODEL.ARTSTVG.ENC_LAYERS
        self.d_model = d_model

        encoder_layer = TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation
        )
        encoder_norm = None
        self.encoder = SpatialTemporalEncoder(cfg, encoder_layer, num_layers, encoder_norm)
        self.fusion = nn.Linear(d_model, d_model)


        self._reset_parameters()
        self.roi_size = 1

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, videos: NestedTensor = None, vis_pos=None, texts: Tuple = None, vid=None, aud=None):
        vis_features, vis_mask, vis_durations = videos.decompose()
        assert vis_pos.shape[0] == sum(vis_durations), "{} != {}".format(vis_pos.shape[0], sum(vis_durations))

        vis_mask[:, 0, 0] = False

        _, _, H, W = vis_features.shape

        vis_features = vis_features.flatten(2).permute(2, 0, 1)
        vid = vid.flatten(2).permute(2, 0, 1)
        vis_pos = vis_pos.flatten(2).permute(2, 0, 1)
        vis_mask = vis_mask.flatten(1)


        text_mask, text_features, _ = texts


        frame_length = vis_durations[0]
        text_mask = text_mask.expand(frame_length, text_mask.size(-1))
        text_features = text_features.expand(text_features.size(0), frame_length, text_features.size(-1))


        features = torch.cat([vis_features, aud, text_features, vid], dim=0)
        mask = torch.cat([vis_mask, vis_mask[:,:1], text_mask, vis_mask], dim=1)
        vis_pos = torch.cat([vis_pos, torch.zeros_like(aud), torch.zeros_like(text_features), vis_pos], dim=0)


        encoded_feature, frames_cls, videos_cls = self.encoder(
            features,
            src_key_padding_mask=mask,
            pos=vis_pos,
            durations=vis_durations
        )

        memory_cache = {
            "encoded_feature": encoded_feature[:-H*W],   
            "encoded_mask": mask[:, :-H*W],               
            "frames_cls" : frames_cls,                    
            "videos_cls" : videos_cls,              
            "durations": vis_durations,
            "fea_map_size": (H, W)
        }

        memory_cache2 = {
            "encoded_feature_vid": encoded_feature[-H*W:],   
            "encoded_feature_txt": encoded_feature[H*W:-H*W],
            "encoded_feature_aud": encoded_feature[H*W:H*W+1],
            "encoded_mask": mask[:, :self.roi_size*self.roi_size + encoded_feature[H*W:-H*W].size(0)],               
            "frames_cls" : frames_cls,                    
            "videos_cls" : videos_cls,              
            "durations": vis_durations,
            "fea_map_size": (self.roi_size, self.roi_size)
        }

        return memory_cache, memory_cache2


class SpatialTemporalEncoder(nn.Module):
    def __init__(self, cfg, encoder_layer, num_layers, norm=None, return_weights=False):
        super().__init__()
        self.spatial_layers = _get_clones(encoder_layer, num_layers)
        self.temporal_layers = _get_clones(encoder_layer, num_layers)
        video_max_len = cfg.INPUT.MAX_VIDEO_LEN
        d_model = cfg.MODEL.ARTSTVG.HIDDEN
        self.d_model = d_model


        if cfg.MODEL.ARTSTVG.USE_LEARN_TIME_EMBED:
            self.time_embed = SeqEmbeddingLearned(video_max_len + 1 , d_model)
        else:
            self.time_embed = SeqEmbeddingSine(video_max_len + 1, d_model)


        self.local_pos_embed = nn.Embedding(1, d_model)


        self.frame_cls = nn.Embedding(1, d_model)
        self.video_cls = nn.Embedding(1, d_model)

        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)
        self.return_weights = return_weights

    def forward(
        self,
        src,
        mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        durations=None
    ):
        output = src

        for i_layer, layer in enumerate(self.spatial_layers):
            output = layer(
                output,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                pos=pos,
            )


        if self.norm is not None:
            output = self.norm(output)

        frame_src = torch.mean(output, dim=0)
        video_src = torch.mean(frame_src, dim=0)
        return output, frame_src, video_src


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")
