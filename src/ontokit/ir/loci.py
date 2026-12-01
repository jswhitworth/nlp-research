"""Parsing locus specs from the command line."""

from __future__ import annotations

from .schema import Locus


def parse_loci(spec: str) -> list[Locus]:
    """`site[:layer[:head]][@position]` -> loci. A layer range `lo-hi` expands to one
    locus per layer.

        resid_post:12        last token, layer 12
        resid_post:0-25@all  every position, layers 0..25 (26 loci)
        attn_z:10:3          head 3 of layer 10
        logits@-1            logits at position -1 ... use `last` instead; ints index tokens
    """
    body, _, position = spec.partition("@")
    parts = body.split(":")
    if len(parts) > 3 or not parts[0]:
        raise ValueError(f"bad locus spec {spec!r}; expected site[:layer[:head]][@position]")
    pos: int | str = "last"
    if position:
        pos = int(position) if position.lstrip("-").isdigit() else position
    head = int(parts[2]) if len(parts) == 3 else None
    if len(parts) == 1:
        layers: list[int | None] = [None]
    elif "-" in parts[1]:
        lo, hi = (int(x) for x in parts[1].split("-", 1))
        if hi < lo:
            raise ValueError(f"bad layer range in {spec!r}")
        layers = list(range(lo, hi + 1))
    else:
        layers = [int(parts[1])]
    return [Locus(site=parts[0], layer=layer, head=head, token_position=pos) for layer in layers]
