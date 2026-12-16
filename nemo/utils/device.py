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

from typing import Optional, Union

import torch


def resolve_device(
    device: Optional[Union[str, torch.device]] = None, *, reference: Optional[torch.Tensor] = None
) -> torch.device:
    """Resolve a requested accelerator while preserving the caller's tensor device.

    ``torch_musa`` registers MUSA as a PyTorch device backend.  Existing NeMo call
    sites that request ``cuda`` should therefore use the active MUSA device when
    CUDA is unavailable but MUSA is present.  A tensor reference always wins so
    newly allocated intermediates stay alongside the component inputs.

    Args:
        device: Requested device. ``None`` selects MUSA, CUDA, or CPU in that order.
        reference: Optional tensor whose device should be used for allocations.

    Returns:
        A concrete :class:`torch.device` suitable for tensor allocation.

    Raises:
        ValueError: If both ``device`` and ``reference`` are provided.
    """
    if reference is not None:
        if device is not None:
            raise ValueError("Specify either `device` or `reference`, not both.")
        return reference.device

    musa = getattr(torch, "musa", None)
    try:
        musa_available = musa is not None and musa.is_available()
    except (AttributeError, RuntimeError):
        musa_available = False

    if device is None:
        if musa_available:
            device = torch.device("musa", musa.current_device())
        elif torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    if device.type == "cuda" and musa_available:
        index = device.index if device.index is not None else musa.current_device()
        return torch.device("musa", index)

    return device
