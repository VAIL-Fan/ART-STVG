import os
import random
import numpy as np
from copy import copy


def make_hcstvg_input_clip(cfg, split, video_data):
    input_fps = cfg.INPUT.SAMPLE_FPS
    if split == 'test':
        input_fps = input_fps * 2
    crop = True
    if split == "train":
        p = random.random()
        if p < 1 - cfg.INPUT.TEMP_CROP_PROB:
            crop = False
    else:
        crop = False

    data_item = {
        'item_id' : video_data['item_id'],
        'vid' : video_data['vid'],
        'width' : video_data['width'],
        'height' : video_data['height'],
        'description' : video_data['description'],
        'bboxs' :  video_data['bboxs'],
        'gt_temp_bound' : video_data['gt_temp_bound'],
    }

    video_frames = copy(video_data['frame_ids'])
    gt_mask = video_data['actioness'].copy()
    start_heatmap = video_data['start_heatmap'].copy()
    end_heatmap = video_data['end_heatmap'].copy()
    frame_count = video_data['frame_count']

    if 'fps' in video_data:
        video_fps = video_data['fps']
    else:
        duration = cfg.INPUT.VIDEO_DURATION
        if duration <= 0:
            raise ValueError("INPUT.VIDEO_DURATION must be positive")
        video_fps = frame_count / duration
    sampling_rate = input_fps / video_fps
    sample_slice = [0]


    for idx in range(0, len(video_frames)):
        frame_id = video_frames[idx]
        if int(video_frames[sample_slice[-1]] * sampling_rate) < int(frame_id * sampling_rate):
            sample_slice.append(idx)
    if sample_slice[-1] != len(video_frames) - 1:
        sample_slice.append(len(video_frames) - 1)

    video_frames = [video_frames[idx] for idx in sample_slice]
    gt_mask = gt_mask[sample_slice]
    start_heatmap = start_heatmap[sample_slice]
    end_heatmap = end_heatmap[sample_slice]

    if crop and gt_mask.any():
        action_span = np.where(gt_mask)[0]
        starts_list = [i for i in range(len(video_frames)) if i < action_span[0]]
        ends_list = [i for i in range(len(video_frames)) if i > action_span[-1]]

        if starts_list:
            start_idx = random.choice(starts_list)
        else:
            start_idx = 0
        if ends_list:
            end_idx = random.choice(ends_list)
        else:
            end_idx = len(video_frames) - 1

        sample_slice = slice(start_idx,end_idx+1)
        video_frames = video_frames[sample_slice]
        gt_mask = gt_mask[sample_slice]
        start_heatmap = start_heatmap[sample_slice]
        end_heatmap = end_heatmap[sample_slice]

    data_item.update({
        'frame_ids' : video_frames,
        'actioness' : gt_mask,
        'start_heatmap' : start_heatmap,
        'end_heatmap' : end_heatmap}
    )

    return data_item
