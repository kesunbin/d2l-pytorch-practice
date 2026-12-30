import torch
from d2l import torch as d2l

x = torch.arange(-8, 8, 0.1, requires_grad=True)                     # requires_grad=True 告诉 PyTorch，后续需要计算某个结果关于 x 的导数。
y = torch.relu(x)
d2l.plot(x.detach(), y.detach(), 'x', 'relu(x)', figsize=(5, 3.5))   # x.detach()	提供横坐标数据，脱离计算图
d2l.plt.show()

y.backward(torch.ones_like(x), retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of relu', figsize=(5, 3.5))
d2l.plt.show()

y = torch.sigmoid(x)
d2l.plot(x.detach(), y.detach(), 'x', 'sigmoid(x)', figsize=(5, 3.5))
d2l.plt.show()

x.grad.data.zero()
y.backward(torch.ones_like(x), retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of simoid', figsize=(5, 3.5))
d2l.plt.show()

y = torch.tanh(x)
d2l.plot(x.detach(), y.detach(), 'x', 'tanh', figsize=(5, 3.5))
d2l.plt.show()

x.grad.data.zero_()
y.backward(torch.ones_like(x), retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of tanh', figsize=(5, 3.5))
d2l.plt.show()


'''
torch.arange() 是 PyTorch 中用来生成等差数列一维张量（Tensor）的函数，区间遵循左闭右开 [start, end)（包含起始值，不包含结束值）。你可以把它看作 PyTorch 版的 range()
'''