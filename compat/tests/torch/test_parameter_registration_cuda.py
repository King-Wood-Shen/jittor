"""Parameter assignment must go through registration before checkpoint loading."""
import torch
from _helpers.device_types import instantiate_device_type_tests


class TestParameterRegistration:
    def test_assignment_uses_registration_override(self, device):
        class Block(torch.nn.Module):
            def register_parameter(self, name, param):
                self.events.append(name)
                super().register_parameter(name, param)

        block = Block()
        block.events = []
        block.gate = None
        block.raw = torch.zeros(2, device=device)
        block.up = torch.nn.Parameter(torch.ones(2, device=device))
        block.gate = torch.nn.Parameter(torch.ones(2, device=device))
        block.register_parameter("down", torch.nn.Parameter(torch.ones(2, device=device)))
        assert block.events == ["up", "gate", "down"]
        assert list(dict(block.named_parameters())) == block.events
        value = torch.nn.Parameter(torch.zeros(2, device=device))
        block._parameters["gate"] = value
        assert block.gate is value
        assert block.events == ["up", "gate", "down"]


instantiate_device_type_tests(TestParameterRegistration, globals(), only_for=("cuda",))
