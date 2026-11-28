from typing import List, Optional
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from models.net_utils import MLP, gen_sineembed_for_position, update_memory, VideoTiling, largest_boundary_index
from .position_encoding import SeqEmbeddingLearned, SeqEmbeddingSine
from .attention import MultiheadAttention
from ..bert_model.bert_module import BertLayerNorm, BertLayerNoMemory_Cross
from types import SimpleNamespace

class QueryDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d_model = cfg.MODEL.ARTSTVG.HIDDEN
        nhead = cfg.MODEL.ARTSTVG.HEADS
        num_layers = cfg.MODEL.ARTSTVG.DEC_LAYERS

        self.d_model = d_model
        self.query_pos_dim = cfg.MODEL.ARTSTVG.QUERY_DIM
        self.nhead = nhead
        self.video_max_len = cfg.INPUT.MAX_VIDEO_LEN
        self.return_weights = cfg.SOLVER.USE_ATTN
        return_intermediate_dec = True

        self.decoder = PosDecoder(
            cfg,
            num_layers,
            return_intermediate=return_intermediate_dec,
            return_weights=self.return_weights,
            d_model=d_model,
            query_dim=self.query_pos_dim
        )


        if cfg.MODEL.ARTSTVG.USE_LEARN_TIME_EMBED:
            self.time_embed = SeqEmbeddingLearned(self.video_max_len + 1, d_model)
        else:
            self.time_embed = SeqEmbeddingSine(self.video_max_len + 1, d_model)

        self.pos_fc = nn.Sequential(
            BertLayerNorm(256, eps=1e-12),
            nn.Dropout(0.1),
            nn.Linear(256, 4),
            nn.ReLU(True),
            BertLayerNorm(4, eps=1e-12),
        )

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, encoded_info, slink_save, vis_pos=None):
        encoded_feature = encoded_info["encoded_feature"]                         
        encoded_mask = encoded_info["encoded_mask"]                
        n_vis_tokens = encoded_info["fea_map_size"][0] * encoded_info["fea_map_size"][1]
        encoded_pos = vis_pos.flatten(2).permute(2, 0, 1)
        encoded_pos_s = torch.cat([encoded_pos, torch.zeros_like(encoded_feature[n_vis_tokens:])], dim=0)

        frames_cls = encoded_info["frames_cls"]                       

        b = len(encoded_info["durations"])
        t = max(encoded_info["durations"])
        device = encoded_feature.device

        pos_query = self.pos_fc(frames_cls)

        pos_query = pos_query.sigmoid().unsqueeze(1)
        query_mask = torch.zeros(b, t).bool().to(device)
        query_time_embed = self.time_embed(t).repeat(1, b, 1)

        tgt_s = torch.zeros(t, b, self.d_model).to(device)

        outputs_pos, slink_save = self.decoder(
            query_tgt=tgt_s,
            pred_boxes=pos_query,
            query_time=query_time_embed,
            query_mask=query_mask,
            encoded_feature=encoded_feature,
            encoded_pos=encoded_pos_s,
            encoded_mask=encoded_mask,
            n_vis_tokens=n_vis_tokens,
            slink_save=slink_save
        )

        return outputs_pos, slink_save

class QueryDecoder2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d_model = cfg.MODEL.ARTSTVG.HIDDEN
        nhead = cfg.MODEL.ARTSTVG.HEADS
        num_layers = cfg.MODEL.ARTSTVG.DEC_LAYERS

        self.d_model = d_model
        self.query_pos_dim = cfg.MODEL.ARTSTVG.QUERY_DIM
        self.nhead = nhead
        self.video_max_len = cfg.INPUT.MAX_VIDEO_LEN
        self.return_weights = cfg.SOLVER.USE_ATTN
        return_intermediate_dec = True

        self.time_decoder = TimeDecoder(
            cfg,
            num_layers,
            return_intermediate=return_intermediate_dec,
            return_weights=True,
            d_model=d_model
        )


        if cfg.MODEL.ARTSTVG.USE_LEARN_TIME_EMBED:
            self.time_embed = SeqEmbeddingLearned(self.video_max_len + 1, d_model)
        else:
            self.time_embed = SeqEmbeddingSine(self.video_max_len + 1, d_model)

        self.time_fc = nn.Sequential(
            BertLayerNorm(256, eps=1e-12),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.ReLU(True),
            BertLayerNorm(256, eps=1e-12),
        )
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, encoded_info, tlink_save, vis_pos=None, tgt=None):
        encoded_feature = encoded_info["encoded_feature"]                         
        encoded_mask = encoded_info["encoded_mask"]                
        n_vis_tokens = encoded_info["fea_map_size"][0] * encoded_info["fea_map_size"][1]
        encoded_pos = vis_pos.flatten(2).permute(2, 0, 1)
        encoded_pos_t = torch.cat([encoded_pos, torch.zeros_like(encoded_feature[n_vis_tokens:])], dim=0)

        videos_cls = encoded_info["videos_cls"]                                                        
        b = len(encoded_info["durations"])
        t = max(encoded_info["durations"])
        device = encoded_feature.device

        content_query = self.time_fc(videos_cls)

        content_query = content_query.expand(t, content_query.size(-1)).unsqueeze(1)

        query_mask = torch.zeros(b, t).bool().to(device)
        query_time_embed = self.time_embed(t).repeat(1, b, 1)

        tgt_t = torch.zeros(t, 1, self.d_model).to(device)

        outputs_time, tlink_save = self.time_decoder(
            query_tgt=tgt_t,
            query_content=content_query.repeat(1, 1, 1),
            query_time=query_time_embed.repeat(1, 1, 1),
            query_mask=query_mask.repeat(1, 1),
            encoded_feature=encoded_feature,
            encoded_pos=encoded_pos_t,
            encoded_mask=encoded_mask,
            encoded_audio=tgt,
            tlink_save=tlink_save
        )
        return  outputs_time, tlink_save

class PosDecoder(nn.Module):
    def __init__(self, cfg, num_layers, return_intermediate=False, return_weights=False, d_model=256, query_dim=4):
        super().__init__()
        self.layers = nn.ModuleList([PosDecoderLayer(cfg) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)
        self.return_intermediate = return_intermediate
        self.return_weights = False
        self.query_dim = query_dim
        self.d_model = d_model

        self.query_scale = MLP(d_model, d_model, d_model, 2)
        self.ref_point_head = MLP(query_dim // 2 * d_model, d_model, d_model, 2)
        self.bbox_embed = None

        self.gf_mlp = MLP(d_model, d_model, d_model, 2)
        self.gf_mlp2 = MLP(d_model, d_model, d_model, 2)
        self.fuse_linear = nn.Linear(d_model*2, d_model)
        for layer_id in range(num_layers - 1):
            self.layers[layer_id + 1].ca_qpos_proj = None
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
            self,
            query_tgt: Optional[Tensor] = None,
            pred_boxes: Optional[Tensor] = None,
            query_time=None,
            query_mask: Optional[Tensor] = None,
            encoded_feature: Optional[Tensor] = None,
            encoded_pos: Optional[Tensor] = None,
            encoded_mask: Optional[Tensor] = None,
            n_vis_tokens: Optional[Tensor] = None,
            slink_save: Optional[List] = None,
    ):
        intermediate = []
        intermediate_weights = []
        ref_anchors = []
        good_rf = None
        aug_encoded_feature = None

        for layer_id, layer in enumerate(self.layers):
            query_sine_embed = gen_sineembed_for_position(pred_boxes)
            query_pos = self.ref_point_head(query_sine_embed)


            if layer_id == 0:
                pos_transformation = 1
            else:
                pos_transformation = self.query_scale(query_tgt)


            query_sine_embed = query_sine_embed[..., :self.d_model] * pos_transformation
            slink_save_i = slink_save[layer_id]
            query_tgt, temp_weights, slink_save_i = layer(
                query_tgt=query_tgt, query_pos=query_pos,
                query_time_embed=query_time, query_sine_embed=query_sine_embed, query_mask=query_mask,
                encoded_feature=aug_encoded_feature if aug_encoded_feature is not None else encoded_feature, encoded_pos=encoded_pos, encoded_mask=encoded_mask,
                good_rf=good_rf, is_first=(layer_id == 0), n_vis_tokens=n_vis_tokens, slink_save=slink_save_i)
            slink_save[layer_id] = slink_save_i

            if self.bbox_embed is not None:
                tmp = self.bbox_embed(query_tgt)
                new_pred_boxes = tmp.sigmoid()
                ref_anchors.append(new_pred_boxes)
                pred_boxes = new_pred_boxes.detach()

            if self.return_intermediate:
                intermediate.append(self.norm(query_tgt))
                if self.return_weights:
                    intermediate_weights.append(temp_weights)

        if self.norm is not None:
            query_tgt = self.norm(query_tgt)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(query_tgt)

        if self.bbox_embed is not None:
            outputs = torch.stack(ref_anchors).transpose(1, 2)
        else:
            outputs = [
                torch.stack(intermediate).transpose(1, 2),
                pred_boxes.unsqueeze(0).transpose(1, 2)
            ]

        if self.return_weights:
            return outputs, torch.stack(intermediate_weights)
        else:
            return outputs, slink_save


class PosDecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        d_model = cfg.MODEL.ARTSTVG.HIDDEN
        nhead = cfg.MODEL.ARTSTVG.HEADS
        dim_feedforward = cfg.MODEL.ARTSTVG.FFN_DIM
        dropout = cfg.MODEL.ARTSTVG.DROPOUT
        activation = "relu"
        self.sa_qcontent_proj = nn.Linear(d_model, d_model)
        self.sa_qpos_proj = nn.Linear(d_model, d_model)
        self.sa_qtime_proj = nn.Linear(d_model, d_model)
        self.sa_kcontent_proj = nn.Linear(d_model, d_model)
        self.sa_kpos_proj = nn.Linear(d_model, d_model)
        self.sa_ktime_proj = nn.Linear(d_model, d_model)
        self.sa_v_proj = nn.Linear(d_model, d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, vdim=d_model)


        self.ca_qcontent_proj = nn.Linear(d_model, d_model)
        self.ca_qpos_proj = nn.Linear(d_model, d_model)
        self.ca_kcontent_proj = nn.Linear(d_model, d_model)
        self.ca_kpos_proj = nn.Linear(d_model, d_model)
        self.ca_qtime_proj = nn.Linear(d_model, d_model)
        self.ca_v_proj = nn.Linear(d_model, d_model)
        self.ca_qpos_sine_proj = nn.Linear(d_model, d_model)

        self.from_scratch_cross_attn = cfg.MODEL.ARTSTVG.FROM_SCRATCH
        self.cross_attn_image = None
        self.cross_attn = None
        self.tgt_proj = None

        if self.from_scratch_cross_attn:
            self.cross_attn = MultiheadAttention(d_model * 2, nhead, dropout=dropout, vdim=d_model)
        else:
            self.cross_attn_image = nn.MultiheadAttention(d_model, nhead, dropout=dropout, vdim=d_model)

        self.nhead = nhead

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)


    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward(
            self,
            query_tgt: Optional[Tensor] = None,
            query_pos: Optional[Tensor] = None,
            query_time_embed=None,
            query_sine_embed=None,
            query_mask: Optional[Tensor] = None,
            encoded_feature: Optional[Tensor] = None,
            encoded_pos: Optional[Tensor] = None,
            encoded_mask: Optional[Tensor] = None,
            good_rf=None,
            is_first=False,
            n_vis_tokens: Optional[Tensor] = None,
            slink_save: Optional[List] = None
    ):
        q_content = self.sa_qcontent_proj(query_tgt)
        q_time = self.sa_qtime_proj(query_time_embed)
        q_pos = self.sa_qpos_proj(query_pos)
        k_content = self.sa_kcontent_proj(query_tgt)
        k_time = self.sa_ktime_proj(query_time_embed)
        k_pos = self.sa_kpos_proj(query_pos)
        v = self.sa_v_proj(query_tgt)

        q = q_content + q_time + q_pos
        k = k_content + k_time + k_pos
        length = q.size(0)

        if len(slink_save)>0:
            q = torch.cat((slink_save[0], q), dim=0)
            k = torch.cat((slink_save[1], k), dim=0)
            v = torch.cat((slink_save[2], v), dim=0)

        attn_mask = ~torch.tril(torch.ones(q.size(0), q.size(0))).bool().to(q.device)
        history_length = q.size(0) - length

        if len(slink_save)==0:
            mb_length = min(32, q.size(0))
            memory_bank = [i for i in range(mb_length)]
            start = mb_length
        else:
            memory_bank = slink_save[3]
            mb_length = len(memory_bank)
            start = q.size(0) - length
        for i in range(start, q.size(0)):
            memory_bank = update_memory(q.squeeze(1), memory_bank + [i], mb_length, encoded_feature[n_vis_tokens:, i-history_length])
            attn_mask[i][:i] = True
            attn_mask[i][memory_bank] = False
        slink_save = [q,k,v,memory_bank]


        tgt2, weights = self.self_attn(q, k, value=v, attn_mask=attn_mask)
        tgt2 = tgt2[-length:]
        tgt = query_tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)


        t, b, c = tgt.shape
        n_tokens, bs, f = encoded_feature.shape
        assert f == c

        q_content = self.ca_qcontent_proj(tgt)
        k_content = self.ca_kcontent_proj(encoded_feature)
        v = self.ca_v_proj(encoded_feature)

        k_pos = self.ca_kpos_proj(encoded_pos)

        if is_first:
            q_pos = self.ca_qpos_proj(query_pos)
            q = q_content + q_pos
            k = k_content + k_pos
        else:
            q = q_content
            k = k_content

        q = q.view(t, b, self.nhead, c // self.nhead)
        query_sine_embed = self.ca_qpos_sine_proj(query_sine_embed)
        query_sine_embed = query_sine_embed.view(t, b, self.nhead, c // self.nhead)

        if self.from_scratch_cross_attn:
            q = torch.cat([q, query_sine_embed], dim=3).view(t, b, c * 2)
        else:
            q = (q + query_sine_embed).view(t, b, c)
            q = q + self.ca_qtime_proj(query_time_embed)

        k = k.view(n_tokens, bs, self.nhead, f//self.nhead)
        k_pos = k_pos.view(n_tokens, bs, self.nhead, f//self.nhead)

        if self.from_scratch_cross_attn:
            k = torch.cat([k, k_pos], dim=3).view(n_tokens, bs, f * 2)
        else:
            k = (k + k_pos).view(n_tokens, bs, f)


        device = tgt.device
        if self.from_scratch_cross_attn:
            q_cross = torch.zeros(1,bs,2 * c).to(device)
        else:
            q_cross = torch.zeros(1,bs,c).to(device)

        q_clip = q[:,0,:]
        q_cross[0,:] = q_clip[:]

        if self.from_scratch_cross_attn:
            tgt2, _ = self.cross_attn(
                query=q_cross,
                key=k,
                value=v
            )
        else:
            tgt2, _ = self.cross_attn_image(
                query=q_cross,
                key=k,
                value=v
            )


        tgt2_pad = torch.zeros(1,t*b,c).to(device)

        tgt2_pad[0, :] = tgt2[0, :]

        tgt2 = tgt2_pad
        tgt2 = tgt2.view(b, t, f).transpose(0, 1)

        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)


        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm4(tgt)
        return tgt, weights, slink_save


class TimeDecoder(nn.Module):
    def __init__(self, cfg, num_layers, return_intermediate=False, return_weights=False, d_model=256):
        super().__init__()
        self.layers = nn.ModuleList([TimeDecoderLayer(cfg) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)
        self.return_intermediate = return_intermediate
        self.return_weights = return_weights

    def forward(
            self,
            query_tgt: Optional[Tensor] = None,
            query_content: Optional[Tensor] = None,
            query_time: Optional[Tensor] = None,
            query_mask: Optional[Tensor] = None,
            encoded_feature: Optional[Tensor] = None,
            encoded_pos: Optional[Tensor] = None,
            encoded_mask: Optional[Tensor] = None,
            encoded_audio: Optional[Tensor] = None,
            tlink_save: Optional[List] = None,
    ):
        intermediate = []
        intermediate_weights = []

        for layer_id, layer in enumerate(self.layers):
            tlink_save_i = tlink_save[layer_id]
            query_tgt, weights, tlink_save_i = layer(
                query_tgt=query_tgt,
                query_content=query_content,
                query_time=query_time,
                query_mask=query_mask,
                encoded_feature=encoded_feature,
                encoded_pos=encoded_pos,
                encoded_mask=encoded_mask,
                encoded_audio=encoded_audio,
                tlink_save=tlink_save_i
            )
            tlink_save[layer_id] = tlink_save_i
            if self.return_intermediate:
                intermediate.append(self.norm(query_tgt))
                if self.return_weights:
                    intermediate_weights.append(weights)

        if self.norm is not None:
            query_tgt = self.norm(query_tgt)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(query_tgt)

        if self.return_intermediate:
            return torch.stack(intermediate).transpose(1, 2), tlink_save

class TimeDecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d_model = cfg.MODEL.ARTSTVG.HIDDEN
        nhead = cfg.MODEL.ARTSTVG.HEADS
        dim_feedforward = cfg.MODEL.ARTSTVG.FFN_DIM
        dropout = cfg.MODEL.ARTSTVG.DROPOUT
        activation = "relu"

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.cross_attn_image = nn.MultiheadAttention(d_model, nhead, dropout=dropout)


        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        bert_config = SimpleNamespace(
            num_attention_heads=8,
            hidden_size=256,
            attention_head_size=256,
            attention_probs_dropout_prob=0.1,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.1,
            intermediate_size=256
        )
        self.ca = BertLayerNoMemory_Cross(bert_config)
        self.video_tiling = VideoTiling(window_size=5)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward(
            self,
            query_tgt: Optional[Tensor] = None,
            query_content: Optional[Tensor] = None,
            query_time: Optional[Tensor] = None,
            query_mask: Optional[Tensor] = None,
            encoded_feature: Optional[Tensor] = None,
            encoded_pos: Optional[Tensor] = None,
            encoded_mask: Optional[Tensor] = None,
            encoded_audio: Optional[Tensor] = None,
            tlink_save: Optional[List] = None

    ):
        q = k = self.with_pos_embed(query_tgt, query_time)

        length = q.size(0)

        if len(tlink_save)>0:
            q = torch.cat((tlink_save[0], q), dim=0)
            k = torch.cat((tlink_save[1], k), dim=0)
            query_tgt = torch.cat((tlink_save[2], query_tgt), dim=0)

        attn_mask = ~torch.tril(torch.ones(q.size(0), q.size(0))).bool().to(q.device)

        boundaries, similarities = self.video_tiling.tile(q.squeeze(1))
        boundaries = [0] + boundaries
        for i in range(1, q.size(0)):
            attn_mask[i][:i] = True
            start_i = largest_boundary_index(boundaries, i)
            attn_mask[i][start_i:i] = False

        tlink_save = [q,k,query_tgt]

        query_tgt2, weights = self.self_attn(q, k, value=query_tgt, attn_mask=attn_mask)
        query_tgt2 = query_tgt2[-length:]
        query_tgt = self.norm1(query_tgt[-length:] + self.dropout1(query_tgt2))

        query_tgt, _ = self.ca(query_tgt, encoded_audio.permute(1, 0, 2))

        query_tgt2, _ = self.cross_attn_image(
            query=query_tgt.permute(1, 0, 2),
            key=self.with_pos_embed(encoded_feature, encoded_pos),
            value=encoded_feature,
            key_padding_mask=encoded_mask,
        )

        query_tgt2 = query_tgt2.transpose(0, 1)
        query_tgt = self.norm3(query_tgt + self.dropout3(query_tgt2))


        query_tgt2 = self.linear2(self.dropout(self.activation(self.linear1(query_tgt))))
        query_tgt = query_tgt + self.dropout4(query_tgt2)
        query_tgt = self.norm4(query_tgt)
        return query_tgt, weights, tlink_save


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")
