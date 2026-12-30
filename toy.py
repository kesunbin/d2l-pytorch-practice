import inspect
from importlib.metadata import version
from d2l import torch as d2l

print(version("d2l"))
print(inspect.signature(d2l.MultiHeadAttention))