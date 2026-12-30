import torch
from torch import nn
from torch.nn import functional as F

x = torch.arange(4)
print(f'x: {x}')
torch.save(x, 'chapter05/x-file')

x2 = torch.arange(4)
print(f'x2: {x2}')

y = torch.zeros(4)
print(f'y: {y}')
torch.save([x, y], 'chapter05/x-files')

x2, y2 =torch.load('chapter05/x-files')
print(f'x2, y2: {(x2, y2)}')
print(x2, y2)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        return self.output(F.relu(self.hidden(x)))

net = MLP()
X = torch.randn(size=(2, 20))  # 给模型的输入数据
Y = net(X)                     # 模型算出来的输出
print(X)     
print(Y)     

torch.save(net.state_dict(), 'chapter05/mlp.params')

clone = MLP()                  # 新建一个结构相同的 MLP。它一开始有自己刚初始化的权重和偏置。
clone.load_state_dict(torch.load('chapter05/mlp.params')) # 从文件读取保存的参数，加载到新模型里
clone.eval()                   # 将模型切换到评估模式。

Y_clone = clone(X)
print(Y_clone == Y)