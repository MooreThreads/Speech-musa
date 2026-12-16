# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

from nemo.collections.asr.losses.rnnt_pytorch import TDTLossPytorch
from nemo.utils.device import resolve_device


def _musa_available() -> bool:
    """Return whether the torch_musa backend can execute tensors in this process."""
    try:
        import torch_musa  # noqa: F401

        return torch.musa.is_available()
    except (ImportError, AttributeError, RuntimeError):
        return False


def _run_tdt(device: str, acts_cpu: torch.Tensor):
    acts = acts_cpu.detach().clone().to(device).requires_grad_()
    labels = torch.tensor([[1, 0], [0, 1]], dtype=torch.long, device=device)
    act_lens = torch.tensor([3, 2], dtype=torch.long, device=device)
    label_lens = torch.tensor([2, 1], dtype=torch.long, device=device)

    loss = TDTLossPytorch(blank=2, durations=[1, 2], reduction='mean_batch')
    output = loss(acts, labels, act_lens, label_lens)
    output.backward()

    normalized = torch.log_softmax(acts.detach(), -1)
    _, alpha = loss.compute_forward_prob(
        normalized[:, :, :, :-2], normalized[:, :, :, -2:], labels, act_lens, label_lens
    )
    return output.detach().cpu(), alpha.detach().cpu(), acts.grad.detach().cpu(), output.device, alpha.device


@pytest.mark.unit
def test_tdt_loss_cpu_musa_parity_and_residency():
    """TDT loss keeps its dynamic-programming state on the input accelerator."""
    torch.manual_seed(7)
    acts_cpu = torch.randn(2, 3, 3, 5, dtype=torch.float32)
    cpu_output, cpu_alpha, cpu_grad, cpu_output_device, cpu_alpha_device = _run_tdt('cpu', acts_cpu)

    if not _musa_available():
        pytest.skip('torch_musa is unavailable')

    musa_output, musa_alpha, musa_grad, musa_output_device, musa_alpha_device = _run_tdt('musa:0', acts_cpu)
    assert cpu_output_device.type == 'cpu'
    assert cpu_alpha_device.type == 'cpu'
    assert musa_output_device.type == 'musa'
    assert musa_alpha_device.type == 'musa'
    assert torch.allclose(cpu_output, musa_output, atol=1e-5, rtol=1e-5)
    assert torch.allclose(cpu_alpha, musa_alpha, atol=1e-5, rtol=1e-5)
    assert torch.allclose(cpu_grad, musa_grad, atol=1e-5, rtol=1e-5)


@pytest.mark.unit
def test_tdt_loss_boundary_and_failure_paths():
    """The one-frame/zero-label boundary is finite and invalid labels fail loudly."""
    for device in ('cpu', 'musa:0'):
        if device.startswith('musa') and not _musa_available():
            continue

        acts = torch.tensor([[[[0.2, -0.1, 0.5, 0.0, 0.3]]]], device=device)
        labels = torch.zeros((1, 1), dtype=torch.long, device=device)
        act_lens = torch.ones(1, dtype=torch.long, device=device)
        label_lens = torch.zeros(1, dtype=torch.long, device=device)
        output = TDTLossPytorch(blank=2, durations=[1, 2], reduction='sum')(acts, labels, act_lens, label_lens)
        assert output.device.type == torch.device(device).type
        assert torch.isfinite(output)

        invalid_acts = torch.zeros((1, 3, 3, 5), device=device)
        invalid_labels = torch.tensor([[9, 0]], dtype=torch.long, device=device)
        invalid_act_lens = torch.tensor([3], dtype=torch.long, device=device)
        invalid_label_lens = torch.tensor([2], dtype=torch.long, device=device)
        with pytest.raises((IndexError, RuntimeError)):
            TDTLossPytorch(blank=2, durations=[1, 2])(
                invalid_acts, invalid_labels, invalid_act_lens, invalid_label_lens
            )


@pytest.mark.unit
def test_resolve_device_preserves_reference_and_rejects_ambiguous_requests():
    """The shared helper does not allow a second device to override a tensor reference."""
    reference = torch.zeros(1)
    assert resolve_device(reference=reference) == reference.device
    with pytest.raises(ValueError, match='either `device` or `reference`'):
        resolve_device('cpu', reference=reference)

    if _musa_available():
        assert resolve_device('cuda').type == 'musa'
