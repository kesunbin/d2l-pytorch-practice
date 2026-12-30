import torch
from d2l import torch as d2l # 因为《动手学深度学习》的 d2l 包里有一个叫 torch 的子模块，专门放教材 PyTorch 版的辅助函数。

def show_heatmaps(matrices, xlabel, ylabel, titles=None, figsize=(2.5, 2.5), cmap='Reds'):  # 画热力图
    d2l.use_svg_display()                                                                   #让 Jupyter Notebook 用 SVG（矢量图）格式显示接下来画出的图。 这样放大时，坐标轴文字和线条仍然清晰。
    num_rows, num_cols = matrices.shape[0], matrices.shape[1]                               # 取形状里的第一个数字，# 取形状里的第二个数字
    fig, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize, sharex=True, sharey=True, squeeze=False) #创建一张画布，按 num_rows 行、`num_cols` 列划出绘图区，每个区域用来画一张热力图。
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):           # 取出一整行子图，以及这一行要画的数据。
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):           # 从刚才那一行里，取出一个绘图区和一个矩阵。
            pcm = ax.imshow(matrix.detach().numpy(), cmap=cmap)                  # 把矩阵画成热力图。
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)                               # 给最下面一行子图加横轴标签。
            if j == 0:
                ax.set_ylabel(ylabel)                               # 给最左边一列子图加纵轴标签。
            if titles:
                ax.set_title(titles[j])                             # 如果提供了标题，就给子图加标题。
    fig.colorbar(pcm, ax=axes, shrink=0.6)                          # 给热力图旁边加上一条颜色刻度条，让你知道每种颜色代表多大的数值。

attention_weights = torch.randn(10, 10).reshape((1, 2, 5, 10)) 
# attention_weights = torch.eye(10,10).reshape((1, 1, 10, 10)) 
print(attention_weights)
show_heatmaps(attention_weights, xlabel='key', ylabel='Queries') # 最后实际调用的这一行，就能把参数对上
d2l.plt.show()
'''
torch.eye(10) 创建的单位矩阵，左上到右下的对角线都是 1.
| 子图排几行 | 子图排几列 | 每张图有几行 | 每张图有几列 |
|---|---|---|---|
| 1 | 1 | 10 | 10 |
'''
