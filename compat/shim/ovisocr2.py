"""Opt-in inference arithmetic for the ATH-MaaS OvisOCR2 text decoder."""
import os
from functools import wraps

import jittor as jt
from jittor.compat.torch.installers.tensor.scans import _ovisocr2_scan


def _active(x):
    return (os.environ.get("JITTOR_OVISOCR2_LANGUAGE") == "1"
            and jt.flags.no_grad and jt.flags.use_cuda and x.is_cuda
            and str(x.dtype) in ("torch.bfloat16", "bfloat16"))


def _norm(module):
    original = module.forward

    @wraps(original)
    def forward(x):
        if module.training or not _active(x) or x.shape[-1] not in (256, 1024):
            return original(x)
        from jittor.backends.cuda.kernels.nn.rms_norm_training_cuda import (
            _DirectBf16Rsqrt, _OrderedBf16Mean)
        with jt.flag_scope(amp_reg=0):
            value = x.float()
            mean = _OrderedBf16Mean.apply(value * value)
            inv = _DirectBf16Rsqrt.apply(mean + module.eps)
            return (value * inv * (1.0 + module.weight.float())).to(x.dtype)

    module.forward = forward


def _delta(original):
    @wraps(original)
    def run(query, key, value, *args, **kwargs):
        if not _active(query) or not kwargs.get("use_qk_l2norm_in_kernel"):
            return original(query, key, value, *args, **kwargs)
        import torch

        def normalize(x):
            square_sum = (x * x).sum(-1, keepdim=True)
            return x * torch.rsqrt((square_sum + 1e-6).float()).to(x.dtype)

        kwargs["use_qk_l2norm_in_kernel"] = False
        token = _ovisocr2_scan.set(True)
        try:
            return original(normalize(query), normalize(key), value, *args, **kwargs)
        finally:
            _ovisocr2_scan.reset(token)

    return run


def _linear_attention(att):
    conv = att.conv1d
    original = conv.forward
    update = att.causal_conv1d_update

    @wraps(original)
    def prefill(x):
        if conv.training or not _active(x):
            return original(x)
        from torch.nn import functional as F
        return F.conv1d(x.float(), conv.weight.float(), padding=3, groups=6144).to(x.dtype)

    @wraps(update)
    def decode(hidden_states, conv_state, weight, bias=None, activation=None):
        if att.training or not _active(hidden_states) or bias is not None:
            return update(hidden_states, conv_state, weight, bias, activation)
        import torch
        from torch.nn import functional as F
        joined = torch.cat((conv_state, hidden_states), dim=-1)
        conv_state.copy_(joined[:, :, -conv_state.shape[-1]:])
        y = F.conv1d(joined.float(), weight.float().unsqueeze(1), groups=6144)
        return F.silu(y[:, :, -hidden_states.shape[-1]:].to(hidden_states.dtype))

    gated_norm = att.norm
    gate_forward = gated_norm.forward

    @wraps(gate_forward)
    def gated(x, gate=None):
        if gated_norm.training or not _active(x) or gate is None or x.shape[-1] != 128:
            return gate_forward(x, gate)
        import torch
        from jittor.backends.cuda.kernels.nn.rms_norm_training_cuda import (
            _DirectBf16Rsqrt, _OrderedBf16Mean)
        with jt.flag_scope(amp_reg=0):
            value = x.float()
            mean = _OrderedBf16Mean.apply(value * value)
            inv = _DirectBf16Rsqrt.apply(mean + gated_norm.variance_epsilon)
            weighted = gated_norm.weight * (value * inv).to(x.dtype)
            # Native FP32 SiLU divides once, without rounding a reciprocal.
            z = gate.float()
            return (weighted * (z / (1.0 + torch.exp(-z)))).to(x.dtype)

    gated_norm.forward = gated
    conv.forward = prefill
    att.causal_conv1d_update = decode
    att.chunk_gated_delta_rule = _delta(att.chunk_gated_delta_rule)
    att.recurrent_gated_delta_rule = _delta(att.recurrent_gated_delta_rule)


def _attention(att):
    from jittor.compat.shim.backends.flash_attention.adapter import _ovisocr2_prefill
    original = att.forward

    @wraps(original)
    def dispatch(hidden_states, *args, **kwargs):
        use_dense = (not att.training and _active(hidden_states)
                     and hidden_states.shape[-2] > 1)
        token = _ovisocr2_prefill.set(use_dense)
        try:
            return original(hidden_states, *args, **kwargs)
        finally:
            _ovisocr2_prefill.reset(token)

    att.forward = dispatch


def configure(module, model_id):
    """Bind only to an explicitly selected OvisOCR2 model or its isolated layer."""
    if (model_id != "ATH-MaaS/OvisOCR2"
            or os.environ.get("JITTOR_OVISOCR2_LANGUAGE") != "1"):
        return
    for layer in module.modules():
        if getattr(layer, "_ovisocr2_configured", False):
            continue
        cls = type(layer)
        if cls.__module__ != "transformers.models.qwen3_5.modeling_qwen3_5":
            continue
        if cls.__name__ == "Qwen3_5RMSNorm" and tuple(layer.weight.shape) in ((256,), (1024,)):
            _norm(layer)
        elif cls.__name__ == "Qwen3_5Attention" and layer.head_dim == 256:
            _attention(layer)
        elif (cls.__name__ == "Qwen3_5GatedDeltaNet"
              and tuple(layer.conv1d.weight.shape) == (6144, 1, 4)
              and layer.conv1d.bias is None and layer.conv1d.groups == 6144
              and layer.activation == "silu"):
            _linear_attention(layer)
        else:
            continue
        layer._ovisocr2_configured = True
