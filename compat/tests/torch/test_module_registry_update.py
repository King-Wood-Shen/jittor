"""Bulk registration writes through to Module attributes and state ownership."""
import torch
import pytest
from _helpers.device_types import instantiate_device_type_tests


class TestModuleRegistryUpdate:
    def test_meta_move_keeps_metadata_and_refuses_value_reads(self, device):
        model = torch.nn.Linear(2, 2).to(device).to('meta')
        assert tuple(model.weight.shape) == (2, 2)
        assert model.weight.requires_grad
        assert model.weight.data_ptr() == 0
        with pytest.raises((RuntimeError, NotImplementedError)):
            model.to(device)
        with pytest.raises((RuntimeError, NotImplementedError, TypeError)):
            model.weight.detach().cpu().numpy()

    def test_parameter_update_replaces_forward_weight(self, device):
        model = torch.nn.Linear(2, 2, bias=False).to(device)
        old = model.weight
        weight = torch.nn.Parameter(torch.full((2, 2), 3., device=device))
        model._parameters.update(weight=weight)
        assert model.weight is weight and model.weight is not old
        value = torch.ones((1, 2), device=device)
        assert torch.allclose(model(value), torch.full((1, 2), 6., device=device))
        assert dict(model.named_parameters())['weight'] is weight

    def test_buffer_update_preserves_buffer_role(self, device):
        model = torch.nn.Module()
        model.register_buffer('persistent', torch.zeros(2, device=device))
        model.register_buffer('temporary', torch.zeros(2, device=device), persistent=False)
        persistent = torch.ones(2, device=device)
        temporary = torch.full((2,), 2., device=device)
        model._buffers.update([('persistent', persistent), ('temporary', temporary)])
        assert model.persistent is persistent and model.temporary is temporary
        assert not dict(model.named_parameters())
        assert set(model.state_dict()) == {'persistent'}
        assert set(dict(model.named_buffers())) == {'persistent', 'temporary'}

    def test_meta_parameters_materialize_by_registry_update(self, device):
        model = torch.nn.Linear(2, 2).to(device).to('meta')
        assert all(p.device.type == 'meta' for p in model.parameters())
        weight = torch.nn.Parameter(torch.full((2, 2), 3., device=device))
        bias = torch.nn.Parameter(torch.full((2,), 1., device=device))
        model._parameters.update({'weight': weight, 'bias': bias})
        assert model.weight is weight and model.bias is bias
        assert model.weight.device.type == torch.device(device).type
        assert torch.allclose(model(torch.ones((1, 2), device=device)),
                              torch.full((1, 2), 7., device=device))


instantiate_device_type_tests(TestModuleRegistryUpdate, globals(), only_for=('cpu', 'cuda'))
