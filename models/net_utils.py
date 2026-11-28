import torch
from torch import nn
import math
import torch.nn.functional as F


def largest_boundary_index(boundary_list, i):
    smaller_boundaries = [boundary for boundary in boundary_list if boundary < i]

    if not smaller_boundaries:
        return None
    smaller_boundaries.sort()

    return smaller_boundaries[-1] if len(smaller_boundaries)>1 else smaller_boundaries[-1]

class VideoTiling:
    def __init__(self, window_size=3):
        self.window_size = window_size

    def compute_cosine_similarity(self, features):
        similarities = []
        for i in range(len(features) - 1):
            similarity = F.cosine_similarity(features[i].unsqueeze(0), features[i+1].unsqueeze(0))
            similarities.append(similarity.item())
        return similarities

    def compute_gap_scores(self, similarities):
        gap_scores = []
        for i in range(len(similarities) - 1):
            gap_score = similarities[i] - similarities[i + 1]
            gap_scores.append(gap_score)
        return gap_scores

    def smooth_scores(self, scores):
        if not scores:
            return []
        scores_tensor = torch.tensor(scores).unsqueeze(0).unsqueeze(0)
        kernel = torch.ones(1, 1, self.window_size) / self.window_size
        smoothed_scores = F.conv1d(scores_tensor, kernel, padding=self.window_size//2).flatten().tolist()
        return smoothed_scores

    def find_boundaries(self, smoothed_scores):
        boundaries = []
        for i in range(1, len(smoothed_scores) - 1):
            if smoothed_scores[i] < smoothed_scores[i - 1] and smoothed_scores[i] < smoothed_scores[i + 1]:
                boundaries.append(i)
        return boundaries


    def tile(self, features):
        similarities = self.compute_cosine_similarity(features)


        gap_scores = self.compute_gap_scores(similarities)


        smoothed_scores = self.smooth_scores(gap_scores)


        boundaries = self.find_boundaries(smoothed_scores)


        return boundaries, torch.tensor([0] + similarities)


def update_memory(features, choose_index, mb_length, text_feature):
    choose_feature = features[choose_index]
    normalized_features = F.normalize(choose_feature, p=2, dim=1)
    normalized_text = F.normalize(text_feature, p=2, dim=1)
    similarity_matrix = torch.mm(normalized_features, normalized_text.T)

    row_sums = similarity_matrix.sum(dim=1)
    top_m_indices = torch.topk(row_sums, mb_length, largest=True).indices

    return [choose_index[i] for i in top_m_indices]


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, dropout=0):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.dropout = dropout
        if dropout:
            self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
            if self.dropout and i < self.num_layers:
                x = self.dropout(x)
        return x


def gen_sineembed_for_position(pos_tensor):
    scale = 2 * math.pi
    dim_t = torch.arange(128, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / 128)
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        h_embed = pos_tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError("Unknown pos_tensor shape(-1):{}".format(pos_tensor.size(-1)))
    return pos
