# Masked attention CUDA replay

This opt-in single-GPU experiment uses Jittor with its Torch compatibility layer enabled.
Build the shared library in this directory before running the CUDA check.

```sh
nvcc -arch=sm_89 -std=c++17 -shared -O3 -Xcompiler -fPIC padded.cu -lcublas -o padded.so
JITTOR_TORCH_SHIM=1 python check_backward.py inputs.npz expected.npz
```

Each input key starts with a decimal layer index followed by q, k, v, y or mask.
The input arrays have shape [batch, 14, sequence, 64]. The boolean mask has one
or fourteen heads. Supply ydy for a measured upstream gradient. The four-layer
controlled fixture uses a one-column circular shift of q when ydy is absent.
Expected keys end in dq, dk and dv. Keep the fixtures local.

The query gradient consumes the last 64-key tile first. Both operands use the
same permutation and zero padding. The key and value gradients retain their
original reduction order. This directory does not enable global dispatch.
