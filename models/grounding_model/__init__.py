from .modal_encoder import CrossModalEncoder
from .query_decoder import QueryDecoder, QueryDecoder2


def build_encoder(cfg):
    return CrossModalEncoder(cfg)


def build_decoder(cfg):
    return QueryDecoder(cfg)


def build_decoder2(cfg):
    return QueryDecoder2(cfg)
