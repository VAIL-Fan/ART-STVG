from bisect import bisect_right


def adjust_learning_rate(
    cfg,
    optimizer,
    curr_step: int,
    num_training_steps: int
):
    num_warmup_steps = round(cfg.SOLVER.WARMUP_PROP * num_training_steps)
    iter_per_epoch = round(num_training_steps / cfg.SOLVER.MAX_EPOCH)
    now_epoch = curr_step // iter_per_epoch

    drop_step = cfg.SOLVER.SCHEDULE.DROP_STEP

    if cfg.SOLVER.SCHEDULE.TYPE == "multistep_with_warmup":
        gamma = 0.1 ** bisect_right(drop_step, now_epoch)
        if curr_step < num_warmup_steps:
            text_encoder_gamma = float(curr_step) / float(max(1, num_warmup_steps))
        else:
            text_encoder_gamma = max(
                0.0,
                float(num_training_steps - curr_step)
                / float(max(1, num_training_steps - num_warmup_steps)),
            )
        temp_decoder_gamma = text_encoder_gamma
    elif cfg.SOLVER.SCHEDULE.TYPE == "multistep_with_warmup_all":
        if curr_step < num_warmup_steps:
            gamma = float(curr_step) / float(max(1, num_warmup_steps))
        else:
            gamma = 0.1 ** bisect_right(drop_step, now_epoch)
        text_encoder_gamma = gamma
        temp_decoder_gamma = text_encoder_gamma
    else:
        raise ValueError(f"Unsupported Schedule Type : {cfg.SOLVER.SCHEDULE.TYPE}")

    base_lrs = [cfg.SOLVER.BASE_LR, cfg.SOLVER.VIS_BACKBONE_LR, cfg.SOLVER.TEXT_LR, cfg.SOLVER.TEMP_LR]
    gammas = [gamma, gamma, text_encoder_gamma, temp_decoder_gamma]
    assert len(optimizer.param_groups) == len(base_lrs)
    for param_group, lr, gamma_group in zip(optimizer.param_groups, base_lrs, gammas):
        param_group["lr"] = lr * gamma_group
