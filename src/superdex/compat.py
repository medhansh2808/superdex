"""CPU-only numerical patch for the official SuperMimic optimizers.

torch's Muon runs its Newton-Schulz orthogonalisation in bfloat16, which is two
orders of magnitude slower than float32 on CPU. On CPU tensors we run the same
iteration in float32; CUDA keeps the original bfloat16 path.
"""

import torch
import torch.optim._muon as _muon

_original = _muon._zeropower_via_newtonschulz


def _zeropower(grad, ns_coefficients, ns_steps, eps):
    if grad.is_cuda:
        return _original(grad, ns_coefficients, ns_steps, eps)
    a, b, c = ns_coefficients
    x = grad.to(dtype=torch.float32, copy=True)
    tall = grad.size(0) > grad.size(1)
    if tall:
        x = x.T
    x.div_(x.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = x @ x.T
        x = torch.addmm(x, torch.addmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.T if tall else x


_muon._zeropower_via_newtonschulz = _zeropower


# SUPERDEX_EAGER=1 disables CUDA-graph capture of the official learner updates
# (same math, slower); a fallback if capture fails on a new setup.
import os  # noqa: E402

if os.environ.get("SUPERDEX_EAGER") == "1":
    from supermimic.learners import learner_utils as _lu

    _lu.CapturedUpdate.__call__ = lambda self, inputs: self._fn(inputs)
