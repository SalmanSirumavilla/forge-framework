#!/bin/bash
cd "$(dirname "$0")"
source .venv/bin/activate
python -c "
import torch
import custom_ops_lib
a=torch.randn(8)
b=torch.randn(8)
c=torch.ops.custom_ops.vector_add(a, b)
assert torch.allclose(c, a+b), 'Custom op output does not match expected result'
print('Custom op test passed successfully!')
from forge import forge
print(f'Forge: {forge!r}')
print('All systems operational!')
"