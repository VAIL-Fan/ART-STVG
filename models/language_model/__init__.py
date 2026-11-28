from .bert import Roberta


def build_text_encoder(cfg):
    return Roberta(
        cfg.MODEL.TEXT_MODEL.NAME,
        cfg.MODEL.ARTSTVG.HIDDEN,
        cfg.MODEL.TEXT_MODEL.FREEZE,
        pretrained=cfg.MODEL.TEXT_MODEL.PRETRAINED,
        tokenizer=cfg.MODEL.TEXT_MODEL.TOKENIZER,
    )
