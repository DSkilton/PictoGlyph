"""Export the compact residual reader for offline inference from its saved weights."""
from pathlib import Path

import torch
from torch import nn

from . import model, residual


def _fused(path, index=0):
    return model._dense(nn.utils.fusion.fuse_conv_bn_eval(path[index], path[index+1]))


def export(stage):
    state = torch.load(Path(stage) / "residual.pt", map_location="cpu", weights_only=True)
    order, tokens = state["order"], state["tokens"]
    if state["reserved_test_evaluated"] or set(order) != set(tokens) or len(order) != len(tokens):
        raise ValueError("Expected a development residual model and its original vocabulary")
    net = residual.ResidualReader(sum(len(tokens[key]) for key in order), len(order))
    net.load_state_dict(state["model"])
    net.eval()
    blocks = []
    for block in net.encoder[3:6]:
        shortcut = None if isinstance(block.shortcut, nn.Identity) else _fused(block.shortcut)
        blocks.append(dict(first=_fused(block.path), second=_fused(block.path, 3), shortcut=shortcut))
    return dict(order=order, tokens=tokens, stem=_fused(net.encoder), blocks=blocks,
                dense=model._dense(net.encoder[7]), sign=model._dense(net.sign))
