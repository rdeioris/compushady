"""A compute shader hides a formula that turns a colour into the next one; PyTorch discovers it.

The shader and PyTorch work on the same GPU memory (shared buffers mapped into CUDA, or into
HIP on AMD): every step PyTorch writes random colours into one buffer, the shader writes their
successors into another, and PyTorch reads them as a tensor, with no copy and no trip through
the CPU.

PyTorch is not told the formula. It is given a library of candidate terms (1, r, g, b and their
products) and learns one coefficient per term and output channel; a small L1 penalty pushes the
coefficients of the terms the formula does not use to zero. What survives is printed as a
formula, next to the one in the shader.

Needs an NVIDIA GPU (D3D12 or Vulkan) and a CUDA build of PyTorch, or an AMD GPU on Linux
(Vulkan) and a ROCm build of PyTorch.
"""

import torch
from compushady import Buffer, Compute, HEAP_DEFAULT
from compushady.formats import R32_FLOAT
from compushady.shaders import hlsl

COLOURS = 4096  # colours per step
STEPS = 3000

# The secret. Each channel of the next colour, from the current one.
SHADER = """
Buffer<float> current;
RWBuffer<float> next;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x * 3;
    float r = current[i], g = current[i + 1], b = current[i + 2];
    next[i] = 3.7 * r * (1 - r);
    next[i + 1] = 0.5 * g + 0.5 * r * b;
    next[i + 2] = 1 - 0.8 * b * b;
}
"""

# two shared buffers, and the same memory as CUDA tensors of shape (COLOURS, 3)
current = Buffer(COLOURS * 12, HEAP_DEFAULT, format=R32_FLOAT, shared=True)
following = Buffer(COLOURS * 12, HEAP_DEFAULT, format=R32_FLOAT, shared=True)
x = torch.from_dlpack(current.dlpack("float32", (COLOURS, 3)))
y = torch.from_dlpack(following.dlpack("float32", (COLOURS, 3)))
compute = Compute(hlsl.compile(SHADER), srv=[current], uav=[following])

TERMS = ["1", "r", "g", "b", "r*r", "r*g", "r*b", "g*g", "g*b", "b*b"]


def library(colours):
    """Every candidate term, evaluated for each colour: (COLOURS, 10)."""
    r, g, b = colours[:, 0], colours[:, 1], colours[:, 2]
    return torch.stack([torch.ones_like(r), r, g, b, r * r, r * g, r * b, g * g, g * b, b * b], dim=1)


def formula(row):
    parts = ["{0:+.2f}*{1}".format(c, t) if t != "1" else "{0:+.2f}".format(c) for c, t in zip(row.tolist(), TERMS) if c != 0]
    return " ".join(parts) or "0"


# one coefficient per term and channel, all starting at zero
weights = torch.zeros(len(TERMS), 3, device=x.device, requires_grad=True)
mask = torch.ones_like(weights)
optimizer = torch.optim.Adam([weights], lr=0.02)

for step in range(STEPS + 1):
    x.uniform_()  # PyTorch picks random colours, straight into the shader's input
    torch.cuda.synchronize()
    compute.dispatch(COLOURS // 64, 1, 1)  # the shader answers into `y`

    error = ((library(x) @ (weights * mask) - y) ** 2).mean()
    # the L1 penalty prefers few terms; after the pruning, only the error is left to minimize
    penalty = 0.002 * weights.abs().sum() if step < STEPS // 2 else 0
    optimizer.zero_grad()
    (error + penalty).backward()
    optimizer.step()

    if step == STEPS // 2:
        # drop the terms the penalty left near zero, then refine what is left
        mask = (weights.abs() > 0.05).float()
        print("step {0}: keeping {1} of {2} terms".format(step, int(mask.sum().item()), mask.numel()))
    if step % 500 == 0:
        print("step {0:4d}  error {1:.6f}".format(step, error.item()))

found = (weights * mask).detach().t()
found[found.abs() < 0.005] = 0
print()
print("discovered:")
for name, row in zip("rgb", found):
    print("  next {0} = {1}".format(name, formula(row)))
print("in the shader:")
print("  next r = 3.7*r*(1 - r)        = +3.70*r -3.70*r*r")
print("  next g = 0.5*g + 0.5*r*b      = +0.50*g +0.50*r*b")
print("  next b = 1 - 0.8*b*b          = +1.00 -0.80*b*b")
