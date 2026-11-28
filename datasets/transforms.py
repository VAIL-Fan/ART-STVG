import random

import torch
from torchvision.transforms import functional as F


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, input_dict):
        for t in self.transforms:
            input_dict = t(input_dict)
        return input_dict

    def __repr__(self):
        format_string = self.__class__.__name__ + "("
        for t in self.transforms:
            format_string += "\n"
            format_string += "    {0}".format(t)
        format_string += "\n)"
        return format_string


class RandomHorizontalFlip(object):
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, input_dict):
        if random.random() < self.prob:
            frames = input_dict['frames']
            boxs = input_dict['boxs']
            text = input_dict['text']

            frames = F.hflip(frames)
            boxs = boxs.transpose(0)
            text = text.replace('right','*&^special^&*').replace('left','right').replace('*&^special^&*','left')

            input_dict['frames'] = frames
            input_dict['boxs'] = boxs
            input_dict['text'] = text

        return input_dict


class RandomResize(object):
    def __init__(self, min_size, max_size=None):
        if not isinstance(min_size, (list, tuple)):
            min_size = (min_size,)
        self.min_size = min_size
        self.max_size = max_size


    def __call__(self, input_dict):
        frames = input_dict['frames']
        boxs = input_dict['boxs']
        h, w = frames.shape[-2:]
        short = random.choice(self.min_size)
        scale = short / min(h, w)
        if self.max_size is not None:
            scale = min(scale, self.max_size / max(h, w))
        size = (max(1, round(h * scale)), max(1, round(w * scale)))
        frames = F.resize(frames, size, antialias=True)
        boxs = boxs.resize((size[1],size[0]))
        input_dict['frames'] = frames
        input_dict['boxs'] = boxs

        return input_dict


class Normalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, input_dict):
        frames = input_dict['frames']
        boxs = input_dict['boxs']
        if frames.dtype == torch.uint8:
            frames = frames.float().div_(255)
        frames = F.normalize(frames, mean=self.mean, std=self.std)
        assert boxs.size == (frames.shape[3],frames.shape[2])
        boxs = boxs.normalize()
        input_dict['frames'] = frames
        input_dict['boxs'] = boxs
        return input_dict
