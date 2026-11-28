import torch
from torch import nn
from .net_utils import MLP
from .vision_model import build_vis_encoder
from .language_model import build_text_encoder
from .grounding_model import build_encoder, build_decoder, build_decoder2
from utils.misc import NestedTensor
from .vidswin.video_swin_transformer import vidswin_model
from models.vision_model.position_encoding import PositionEmbeddingSine
from utils.box_utils import box_cxcywh_to_xyxy
from torchvision.ops import RoIAlign

def smooth_features(features, M):
    N, C = features.shape
    smoothed_features = torch.zeros_like(features)

    for i in range(N):
        start = max(0, i - (M // 2))
        end = min(N, i + (M // 2) + 1)


        smoothed_features[i] = torch.mean(features[start:end], dim=0)

    return smoothed_features


class ARTSTVG(nn.Module):
    def __init__(self, cfg):
        super(ARTSTVG, self).__init__()
        self.cfg = cfg.clone()
        self.max_video_len = cfg.INPUT.MAX_VIDEO_LEN
        self.use_attn = cfg.SOLVER.USE_ATTN

        self.use_aux_loss = cfg.SOLVER.USE_AUX_LOSS
        self.use_actioness = cfg.MODEL.ARTSTVG.USE_ACTION
        self.query_dim = cfg.MODEL.ARTSTVG.QUERY_DIM

        self.vis_encoder = build_vis_encoder(cfg)
        vis_fea_dim = self.vis_encoder.num_channels


        self.text_encoder = build_text_encoder(cfg)
        self.ground_encoder = build_encoder(cfg)
        self.ground_decoder = build_decoder(cfg)
        self.ground_time_decoder = build_decoder2(cfg)

        hidden_dim = cfg.MODEL.ARTSTVG.HIDDEN
        self.input_proj = nn.Conv2d(vis_fea_dim, hidden_dim, kernel_size=1)
        self.temp_embed = MLP(hidden_dim, hidden_dim, 2, 2, dropout=0.3)

        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

        self.vid = vidswin_model(cfg.MODEL.VIDEO_BACKBONE.NAME, cfg.MODEL.VIDEO_BACKBONE.WEIGHT)
        self.input_proj2 = nn.Conv2d(768, hidden_dim, kernel_size=1)
        for param in self.vid.parameters():
            param.requires_grad = False

        self.action_embed = None
        if self.use_actioness:
            self.action_embed = MLP(hidden_dim, hidden_dim, 1, 2, dropout=0.3)


        self.ground_decoder.decoder.bbox_embed = self.bbox_embed

        self.pe = PositionEmbeddingSine(256 // 2, normalize=True)
        self.roi_size = 1
        self.roi_align = RoIAlign(output_size=self.roi_size, spatial_scale=1, sampling_ratio=-1)


        self.linear = nn.Linear(2048, hidden_dim)

    def forward(self, videos, texts, targets, slink_save, tlink_save, smooth=True):
        outputs_coord_list = []
        time_hiden_state_list = []


        vis_outputs, vis_pos_embed = self.vis_encoder(videos)
        vis_res_features, vis_mask, vis_durations = vis_outputs.decompose()
        vis_features = self.input_proj(vis_res_features)
        vis_outputs = NestedTensor(vis_features, vis_mask, vis_durations)

        with torch.no_grad():
            vid_features_all = self.vid(videos.tensors, len(videos.tensors))
        vid_features = self.input_proj2(vid_features_all['3'])


        device = vis_features.device
        text_outputs, text_cls = self.text_encoder(texts, device)


        audio_feature = torch.zeros(1, vis_features.size(0), 256).to(device)


        encoded_pos, encoded_time = self.ground_encoder(videos=vis_outputs, vis_pos=vis_pos_embed, texts=text_outputs, vid=vid_features, aud=audio_feature)


        outputs_pos, slink_save = self.ground_decoder(encoded_info=encoded_pos, vis_pos=vis_pos_embed, slink_save=slink_save)
        outputs_coord = outputs_pos.flatten(1, 2)

        h, w = vid_features.size(-2), vid_features.size(-1)
        pred_bbox = box_cxcywh_to_xyxy(outputs_coord[-1]) * torch.Tensor([w, h, w, h]).to(device)
        image_indices = torch.arange(pred_bbox.size(0)).view(-1, 1).to(device)
        pred_bbox = torch.cat([image_indices, pred_bbox], dim=1)
        region_features = self.roi_align(encoded_time["encoded_feature_vid"].permute(1,2,0).reshape(vid_features.size()), pred_bbox)

        vid_mask = torch.zeros_like(region_features.mean(1)).bool()
        vid_outputs = NestedTensor(region_features, vid_mask, vis_durations)
        vid_pos_embed = self.pe(vid_outputs)

        encoded_time["encoded_feature"] = torch.cat((region_features.flatten(2).permute(2,0,1), encoded_time["encoded_feature_txt"]), dim=0)
        time_hiden_state, tlink_save = self.ground_time_decoder(encoded_info=encoded_time, vis_pos=vid_pos_embed, tgt=encoded_time["encoded_feature_aud"], tlink_save=tlink_save)
        time_hiden_state_list.append(time_hiden_state)
        outputs_coord_list.append(outputs_coord)
        outputs_coord = torch.cat(outputs_coord_list, dim=1)
        time_hiden_state = torch.cat(time_hiden_state_list, dim=2)

        out = {}
        out.update({"pred_boxes": outputs_coord[-1]})
        outputs_time = self.temp_embed(time_hiden_state)

        pred_time = outputs_time[-1]
        if smooth:
            pred_time = torch.stack([smooth_features(video, 3) for video in pred_time])
        out.update({"pred_sted": pred_time})

        if self.use_actioness:
            outputs_actioness = self.action_embed(time_hiden_state)
            out.update({"pred_actioness": outputs_actioness[-1]})

        if self.use_aux_loss:
            out["aux_outputs"] = [
                {
                    "pred_sted": a,
                    "pred_boxes": b
                }
                for a, b in zip(outputs_time[:-1], outputs_coord[:-1])
            ]
            for i_aux in range(len(out["aux_outputs"])):
                if self.use_actioness:
                    out["aux_outputs"][i_aux]["pred_actioness"] = outputs_actioness[i_aux]

        return out, slink_save, tlink_save
