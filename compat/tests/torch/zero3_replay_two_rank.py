"""Run with two CUDA ranks under jittor.distributed.launch and jittor_deepspeed."""
import os
import jittor as jt, torch
from torch.utils.checkpoint import checkpoint
import jittor_deepspeed
assert jittor_deepspeed.arm()
import deepspeed
from deepspeed.utils import safe_get_full_grad
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
import numpy as np
assert issubclass(torch.Tensor, jt.Var)

class Net(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.block = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 2, bias=False))
        self.block[0].weight.requires_grad_(False)
        with torch.no_grad():
            self.block[0].weight.fill_(0.25)
            self.block[1].weight.fill_(0.5)

    def forward(self, x):
        return checkpoint(self.block, x, use_reentrant=True).sum()
cfg = dict(train_micro_batch_size_per_gpu=1, gradient_accumulation_steps=1, zero_allow_untested_optimizer=True, zero_optimization=dict(stage=3, stage3_param_persistence_threshold=0, stage3_prefetch_bucket_size=0, stage3_max_reuse_distance=0, reduce_bucket_size=64, overlap_comm=False))
rank = int(os.environ['LOCAL_RANK'])
assert os.environ['CUDA_VISIBLE_DEVICES'] == '0,1' and rank == int(os.environ['RANK']) in (0, 1)
jt.flags.use_cuda = 1
torch.cuda.set_device(rank)
assert torch.cuda.device_count() == 2 and torch.cuda.current_device() == rank
deepspeed.init_distributed(dist_backend='nccl', auto_mpi_discovery=False)
net = Net().cuda()
params = [m.weight for m in net.block]
opt = torch.optim.AdamW([params[1]], lr=0.001)
(engine, _, _, _) = deepspeed.initialize(model=net, optimizer=opt, config=cfg, dist_init_required=False)
seen = []

def record(m, args):
    p = m.weight
    i = 0 if m is net.block[0] else 1
    assert p is params[i] and p.ds_status == ZeroParamStatus.AVAILABLE
    seen.append((i, int(p.ds_id), list(p.shape)))
    print('FETCH', seen[-1], flush=True)
for m in net.block:
    m.register_forward_pre_hook(record)
x = torch.ones((1, 4), device='cuda', requires_grad=True)
loss = engine(x)
assert float(loss.item()) == 4
engine.backward(loss)
print('HOOKS', seen, 'status', [str(p.ds_status) for p in params], flush=True)
assert len(seen) == 4 and seen[:2] == seen[2:]
assert all((p.ds_status == ZeroParamStatus.NOT_AVAILABLE for p in params))
assert params[0].grad is None and x.grad is not None
np.testing.assert_allclose(x.grad.detach().cpu().numpy(), np.ones((1, 4)), rtol=0, atol=0)
grad = safe_get_full_grad(params[1])
np.testing.assert_allclose(grad.detach().cpu().numpy(), np.ones((2, 4)), rtol=0, atol=0)
assert jt.core.backend_fallback_count() == 0
