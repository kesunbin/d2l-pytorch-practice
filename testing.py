import numpy as np
from matplotlib_inline import backend_inline
from d2l import torch as d2l


def f(x):
    return 3 * x ** 2 - 4 * x
print(f(9)) 

def numerical_lim(f,x,h):
    return (f(x + h) - f(x))/h
h = 0.1
for i in range(10):
    print (f'h = {h:5f},numerical limit = {numerical_lim(f,1,h):5f}')
    h *= 0.1

def use_svg_display():
    backend_inline.set_matplotlib_formats('svg')

def set_figsize(figsize=(3.5, 2.5)):
    use_svg_display()
    d2l.plt.rcParams ['figure.figsize'] = figsize 

