import torch


def update_ema(model, model_ema, decay):
    with torch.no_grad():
        if hasattr(model, "module"):
            model = model.module
        msd = model.state_dict()
        for k, ema_v in model_ema.state_dict().items():
            model_v = msd[k].detach()
            ema_v.copy_(ema_v * decay + (1.0 - decay) * model_v)


def make_optimizer(cfg, model, logger):
    vis_enc_param = [p for n, p in model.named_parameters() \
                            if (("vis_encoder" in n) and p.requires_grad)]
    text_enc_param = [p for n, p in model.named_parameters() \
                            if (("text_encoder" in n) and p.requires_grad)]
    temp_dec_param = [p for n, p in model.named_parameters() \
                            if (("ground_time_decoder" in n) and p.requires_grad)]
    rest_param = [p for n, p in model.named_parameters() if (('vis_encoder' not in n) and \
                ('text_encoder' not in n) and ("ground_time_decoder" not in n) and p.requires_grad)]

    base_lr = cfg.SOLVER.BASE_LR
    optim_type = cfg.SOLVER.OPTIMIZER
    weight_decay = cfg.SOLVER.WEIGHT_DECAY

    param_list = [
        {"params" : rest_param},
        {"params" : vis_enc_param, "lr" : cfg.SOLVER.VIS_BACKBONE_LR},
        {"params" : text_enc_param, "lr" : cfg.SOLVER.TEXT_LR},
        {"params" : temp_dec_param, "lr" : cfg.SOLVER.TEMP_LR},
    ]


    if optim_type == 'rmsprop':
        optimizer = torch.optim.RMSprop(param_list, lr=base_lr, weight_decay=weight_decay)
    elif optim_type == 'adamw':
        optimizer = torch.optim.AdamW(param_list, lr=base_lr, weight_decay=weight_decay)
    elif optim_type == 'adam':
        optimizer = torch.optim.Adam(param_list, lr=base_lr, weight_decay=weight_decay)
    elif optim_type== 'sgd':
        optimizer = torch.optim.SGD(param_list, lr=base_lr, weight_decay=weight_decay, momentum=cfg.SOLVER.MOMENTUM)
    else:
        raise ValueError('Lr scheduler type not supportted ')

    return optimizer
