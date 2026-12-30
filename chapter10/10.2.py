import torch
from torch import nn
from d2l import torch as d2l

n_train = 50
x_train, _ = torch.sort(torch.rand(n_train) * 5) # 这里的 , 把左边的两个变量分开，表示要分别接收 torch.sort() 返回的两个结果。`_` 是一个普通变量名，按 Python 的习惯，它表示**“这个结果我接收了，但后面用不到”**。
print(x_train)

def f(x):
    return 2 * torch.sin(x) + x**0.8

y_train = f(x_train) + torch.normal(0.0, 0.5, (n_train,))
x_test = torch.arange(0, 5, 0.1)
y_truth = f(x_test)
n_test = len(x_test)
print(n_test)

def plot_kernel_reg(y_hat):
    d2l.plot(x_test, [y_truth, y_hat], 'x', 'y', legend=['Truth', 'Pred'], xlim = [0, 5], ylim = [-1, 5])
    d2l.plt.plot(x_train, y_train, 'o', alpha = 0.5)

y_hat = torch.repeat_interleave(y_train.mean(), n_test)
plot_kernel_reg(y_hat)
d2l.plt.show()
