"""Public argument order for the dense rotary operator."""

from ..ops.triton.rotary import apply_rotary


def apply_rotary_emb(
    x, cos, sin, interleaved=False, inplace=False,
    seqlen_offsets=0, cu_seqlens=None, max_seqlen=None,
):
    """Rotate the leading head channels of a dense [B, S, H, D] input."""
    return apply_rotary(
        x, cos, sin,
        interleaved=interleaved,
        inplace=inplace,
        seqlen_offsets=seqlen_offsets,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
    )
