"""Compiler log levels are available before explicitly importing the submodule."""
import logging

import pytest
import torch


def test_compiler_logger_levels(monkeypatch):
    monkeypatch.delenv("TORCH_LOGS", raising=False)
    names = ["torch", "torch._dynamo", "torch._inductor", "torch.__graph_breaks"]
    saved = {logging.getLogger(k): logging.getLogger(k).level for k in names}
    try:
        setter = torch._logging.set_logs
        from torch._logging import set_logs
        assert setter is set_logs
        setter(dynamo=logging.WARNING, inductor=logging.INFO, graph_breaks=True)
        assert logging.getLogger("torch._dynamo").level == logging.WARNING
        assert logging.getLogger("torch.__graph_breaks").level == logging.DEBUG
        setter(all=logging.CRITICAL)
        assert logging.getLogger("torch._inductor").getEffectiveLevel() == logging.CRITICAL
        with pytest.raises(ValueError):
            setter(all=13)
        monkeypatch.setenv("TORCH_LOGS", "dynamo")
        setter(all=logging.INFO)
        assert logging.getLogger("torch").level == logging.CRITICAL
    finally:
        for logger, level in saved.items():
            logger.setLevel(level)
