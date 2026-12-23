# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the COREAI_PALETTIZE_WORKERS override of the palettization worker count."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from coreai_models.export.compression import (
    DEFAULT_PALETTIZE_WORKERS,
    PALETTIZE_WORKERS_ENV,
    palettize_num_workers,
)


def test_default_when_unset(monkeypatch):
    monkeypatch.delenv(PALETTIZE_WORKERS_ENV, raising=False)
    assert palettize_num_workers() == DEFAULT_PALETTIZE_WORKERS == 32


@pytest.mark.parametrize("raw, expected", [("1", 1), ("4", 4), (" 2 ", 2)])
def test_override(monkeypatch, raw, expected):
    monkeypatch.setenv(PALETTIZE_WORKERS_ENV, raw)
    assert palettize_num_workers() == expected


@pytest.mark.parametrize("raw", ["", "  "])
def test_empty_means_default(monkeypatch, raw):
    monkeypatch.setenv(PALETTIZE_WORKERS_ENV, raw)
    assert palettize_num_workers() == DEFAULT_PALETTIZE_WORKERS


@pytest.mark.parametrize("raw", ["0", "-3", "abc", "1.5"])
def test_invalid_value_is_refused(monkeypatch, raw):
    monkeypatch.setenv(PALETTIZE_WORKERS_ENV, raw)
    with pytest.raises(ValueError, match=PALETTIZE_WORKERS_ENV):
        palettize_num_workers()


def test_palettize_pytorch_model_passes_the_worker_count(monkeypatch):
    """`palettize_pytorch_model` hands the variable's value to coreai-opt's `prepare`."""
    pytest.importorskip("coreai_opt")
    from coreai_models.export import compression

    calls = []

    class FakeConfig:
        pass

    class FakePalettizer:
        def __init__(self, model, config):
            self.model = model

        def prepare(self, example_inputs, num_workers):
            calls.append(num_workers)
            return self.model

        def finalize(self, model, backend):
            return model

    monkeypatch.setattr(compression, "KMeansPalettizerConfig", FakeConfig)
    monkeypatch.setattr(compression, "KMeansPalettizer", FakePalettizer)
    monkeypatch.setenv(PALETTIZE_WORKERS_ENV, "1")
    model = nn.Linear(4, 4)
    assert compression.palettize_pytorch_model(model, (torch.zeros(1, 4),), FakeConfig()) is model
    assert calls == [1]
