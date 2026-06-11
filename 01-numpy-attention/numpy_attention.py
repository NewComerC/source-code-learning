"""Attention Score 前向传播 — NumPy 手动实现"""
import numpy as np

np.random.seed(42)

# 1. 创建 Q(4x8) 和 K(4x8) — seq_len=4, d_k=8
Q = np.random.randn(4, 8)
K = np.random.randn(4, 8)
print(f"Q shape: {Q.shape}\n{Q}\n")
print(f"K shape: {K.shape}\n{K}\n")

# 2. score = Q @ K^T — (4x8) @ (8x4) = (4x4)
score = Q @ K.T
print(f"score = Q @ K^T  shape: {score.shape}\n{score}\n")

# 3. Softmax 归一化（沿行方向）
def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)

attn = softmax(score)
print(f"softmax(score) shape: {attn.shape}\n{attn}\n")

# 4. 与 V(4x4) 相乘 — seq_len=4, d_v=4
V = np.random.randn(4, 4)
output = attn @ V
print(f"V shape: {V.shape}\n{V}\n")
print(f"output = attn @ V  shape: {output.shape}\n{output}")
