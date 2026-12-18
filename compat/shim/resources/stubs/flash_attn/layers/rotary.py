"""FlashAttention's layer API uses a different argument order from the kernel."""
from ..ops.triton.rotary import apply_rotary


def apply_rotary_emb(x, cos, sin, interleaved=False, inplace=False,
                     seqlen_offsets=0, cu_seqlens=None, max_seqlen=None):
    if isinstance(seqlen_offsets, int) and seqlen_offsets >= 0 and cu_seqlens is None:
        end = seqlen_offsets + x.shape[1]
        if end > cos.shape[0] or end > sin.shape[0]:
            raise ValueError("Rotary tables do not cover the requested sequence")
        cos, sin = cos[seqlen_offsets:end], sin[seqlen_offsets:end]
        seqlen_offsets = 0
    return apply_rotary(x, cos, sin, seqlen_offsets=seqlen_offsets,
                        cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                        interleaved=interleaved, inplace=inplace)
