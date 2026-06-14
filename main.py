import numpy as np
 
def self_attention_numpy(Q, K, V, mask=None):
    """
    自注意力前向计算
    Args:
        Q: Query矩阵, shape (batch_size, seq_len, d_k)
        K: Key矩阵, shape (batch_size, seq_len, d_k)
        V: Value矩阵, shape (batch_size, seq_len, d_v)
        mask: 可选掩码, shape (batch_size, seq_len, seq_len)
    Returns:
        output: 注意力输出, shape (batch_size, seq_len, d_v)
        attention_weights: 注意力权重, shape (batch_size, seq_len, seq_len)
    """
    # 1. 计算Q和K的点积
    scores = np.matmul(Q, K.transpose(0, 2, 1))  # (batch, seq_len, seq_len)
 
    # 2. 缩放：除以sqrt(d_k)
    d_k = Q.shape[-1]
    scores = scores / np.sqrt(d_k)
 
    # 3. 可选：应用掩码 (mask)
    if mask is not None:
        scores = scores + mask  # 通常mask中无效位置为负无穷
 
    # 4. Softmax得到注意力权重
    attention_weights = softmax(scores, axis=-1)  # (batch, seq_len, seq_len)
 
    # 5. 注意力权重与V加权求和
    output = np.matmul(attention_weights, V)  # (batch, seq_len, d_v)
 
    return output, attention_weights
 
def softmax(x, axis=-1):
    """稳定的softmax实现"""
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
