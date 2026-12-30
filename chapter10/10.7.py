import math
import pandas as pd
import torch
from torch import nn
from d2l import torch as d2l

torch.manual_seed(9)
class PositionWiseFFN(nn.Module):
    def __init__(self, ffn_num_input, ffn_num_hiddens, ffn_num_outputs, **kwargs):
        super(PositionWiseFFN, self).__init__(**kwargs)                      # 创建第一个线性层，并把它保存为 self.dense1。对于 PositionWiseFFN(4, 4, 8)，这一层读入 4 个数，通过权重和偏置算出 4 个新数。
        self.dense1 = nn.Linear(ffn_num_input, ffn_num_hiddens)
        self.relu = nn.ReLU()                                                # 创建一个 ReLU 激活层。它逐个处理数值，负数变成 0，正数保留。例如 [-2, 3, 0, 1] 会变成 [0, 3, 0, 1]
        self.dense2 = nn.Linear(ffn_num_hiddens, ffn_num_outputs)

    def forward(self, X):
        return self.dense2(self.relu(self.dense1(X)))

ffn = PositionWiseFFN(4, 4, 8)
ffn.eval()                                  # 将名为 ffn 的前馈神经网络（Feed-Forward Network）模块切换为“评估/推理模式”（Evaluation Mode）
print(ffn(torch.ones((2, 3, 4)))[0])
# ffn(torch.ones((2, 3, 4)))[0]
# tensor([[-0.7519, 0.0982, -0.2694, 0.9169, 0.6863, -0.9169, -1.2102, -0.9625],
#         [-0.7519, 0.0982, -0.2694, 0.9169, 0.6863, -0.9169, -1.2102, -0.9625],
#         [-0.7519, 0.0982, -0.2694, 0.9169, 0.6863, -0.9169, -1.2102, -0.9625]],
#         grad_fn=SelectBackward)

ln = nn.LayerNorm(2)
bn = nn.BatchNorm1d(2)
X = torch.tensor([[1, 2], [2, 3]], dtype=torch.float32)
print('layer norm:', ln(X), '\nbatch norm:', bn(X))

class AddNorm(nn.Module):
    def __init__(self, normalized_shape, dropout, **kwargs):
        super(AddNorm, self).__init__(**kwargs)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, X, Y):
        return self.ln(self.dropout(Y) + X)

add_norm = AddNorm([3, 4], 0.5)
add_norm.eval()
print(add_norm(torch.ones((2, 3, 4)), torch.ones((2, 3, 4))).shape)

class EncoderBlock(nn.Module):
    def __init__(self, key_size, query_size, value_size, num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens, num_heads, dropout, use_bias=True, **kwargs):
        super(EncoderBlock, self).__init__(**kwargs)
        # self.attention = d2l.MultiHeadAttention(key_size, query_size, value_size, num_hiddens, num_heads, dropout, use_bias)
        self.attention = d2l.MultiHeadAttention(num_hiddens, num_heads, dropout, use_bias)
        self.attention = d2l.MultiHeadAttention(num_hiddens, num_heads, dropout, use_bias, **kwargs)

        self.addnorm1 = AddNorm(norm_shape, dropout)
        self.ffn = PositionWiseFFN(ffn_num_input, ffn_num_hiddens, num_hiddens)
        self.addnorm2 = AddNorm(norm_shape, dropout)

    def forward(self, X, valid_lens):
        Y = self.addnorm1(X, self.attention(X, X, X, valid_lens))
        return self.addnorm2(Y, self.ffn(Y))

X = torch.ones((2, 100, 24))
valid_lens = torch.tensor([3, 2])
encoder_blk = EncoderBlock(24, 24, 24, 24, [100, 24], 24, 48, 8, 0.5)
encoder_blk.eval()
print(encoder_blk(X, valid_lens).shape)
