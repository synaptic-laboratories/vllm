# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm.utils.math_utils import round_up
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    init_workspace_manager,
    lock_workspace,
    reserve_simultaneous_workspace_all_ubatches,
    reset_workspace_manager,
)


@pytest.fixture(autouse=True)
def reset_workspace():
    reset_workspace_manager()
    yield
    reset_workspace_manager()


def test_reserve_simultaneous_workspace_all_ubatches_sizes_every_slot():
    init_workspace_manager(torch.device("cpu"), num_ubatches=3)

    reserve_simultaneous_workspace_all_ubatches(
        ((3,), torch.float16),
        ((5,), torch.float32),
    )

    manager = current_workspace_manager()
    expected_bytes = round_up(3 * torch.float16.itemsize, 256) + round_up(
        5 * torch.float32.itemsize, 256
    )

    assert [
        manager._workspace_size_bytes(workspace)
        for workspace in manager._current_workspaces
    ] == [expected_bytes, expected_bytes, expected_bytes]


def test_reserved_workspace_can_be_used_after_lock_without_growth():
    init_workspace_manager(torch.device("cpu"), num_ubatches=2)
    reserve_simultaneous_workspace_all_ubatches(
        ((3,), torch.float16),
        ((5,), torch.float32),
    )
    lock_workspace()

    fp16_view, fp32_view = current_workspace_manager().get_simultaneous(
        ((3,), torch.float16),
        ((5,), torch.float32),
    )

    assert fp16_view.shape == (3,)
    assert fp16_view.dtype == torch.float16
    assert fp32_view.shape == (5,)
    assert fp32_view.dtype == torch.float32


def test_reservation_after_lock_is_rejected():
    init_workspace_manager(torch.device("cpu"), num_ubatches=1)
    lock_workspace()

    with pytest.raises(AssertionError, match="reserve workspace before lock"):
        reserve_simultaneous_workspace_all_ubatches(((3,), torch.float16))
