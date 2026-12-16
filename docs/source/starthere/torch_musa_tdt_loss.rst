Torch-MUSA component slice
==========================

Component and import path
-------------------------

The adapted production component is ``TDTLossPytorch`` from
``nemo.collections.asr.losses.rnnt_pytorch``.  It computes the pure-Python
time-duration transducer dynamic program and accepts synthetic logits, labels,
and lengths; it does not load data, checkpoints, Triton kernels, or services.

Device policy
-------------

``nemo.utils.device.resolve_device`` is the shared device helper.  A tensor
reference takes precedence so intermediate allocations follow the input device.
When ``torch_musa`` is registered and MUSA is available, a legacy ``cuda``
request resolves to the active logical MUSA device (``musa:0`` here).  CPU and
CUDA behavior remains unchanged when MUSA is unavailable.  TDT's dynamic
program state and terminal sentinel are allocated directly on that resolved
device, without a CPU staging allocation.

Synthetic verification
----------------------

The focused regression is
``tests/collections/asr/test_tdt_loss_pytorch_musa.py``.  It runs a fixed-seed
``(B,T,U,D)=(2,3,3,5)`` nominal case, compares CPU and MUSA loss/state/gradient
values, asserts output and intermediate residency, checks the one-frame/
zero-label boundary, and verifies an out-of-range label raises.  It also checks
the helper's reference and ambiguous-argument behavior.  The S5000 evidence run
used the same tensors on inherited logical ``musa:0`` and the wheelhouse's
Torch 2.9.1 / torch_musa 2.9.1 build; the nominal loss matched CPU exactly,
with maximum state and gradient differences below ``5e-7`` and ``1e-7``.

Bounded v6 validation receipt
----------------------------

On 2026-09-03, parent ``8b80e4b319f54532bd110df2922eb4308ad1dfbc`` passed the
single focused public harness on the mounted S5000 Torch 2.9.1 / torch_musa
2.9.1 artifact (logical ``musa:0``, ``OMP_NUM_THREADS=2``): production resolver
reachability, CPU parity (max loss/state/gradient differences ``0``,
``4.7683716e-07``, ``5.9604645e-08``), backward, residency, synchronization,
boundary/invalid paths, and ``cpu_fallback=0`` all passed; focused tests were
``3/3``.  Evidence is in ``/outputs/0528-v6-runtime.log`` (516 bytes, 8 lines,
SHA-256 ``45d7979598c5cf2674cd89cdbfa89cb3dac7cc0b4ab87fe3289d7676f058f708``).

Remaining CUDA-only surfaces
----------------------------

This slice does not claim to port NeMo's CUDA graph callback, CUDA-Python graph
conditionals, fused CUDA/RNNT extensions, or other call sites that still use
CUDA-specific streams/kernels.  Those remain CUDA-only until separately
adapted and validated.
