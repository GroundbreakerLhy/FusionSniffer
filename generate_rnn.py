import torch
import torch.nn as nn
import random

# 设置随机种子
random.seed(42)
torch.manual_seed(42)

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 配置参数
DIM_CHOICES = [4, 8, 16, 32, 64, 128, 256]
LAYER_TYPES = ["rnn", "gru", "lstm", "fcn"]
ACTIVATION_CHOICES = ["sigmoid", "tanh"]

# 为了让 nn.Sequential 能处理 RNN 层的多返回值（output, hidden），
class RNNWrapper(nn.Module):
    def __init__(self, input_size, hidden_size, **kwargs):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, **kwargs)

    def forward(self, x):
        out, _ = self.rnn(x)
        return out


class GRUWrapper(nn.Module):
    def __init__(self, input_size, hidden_size, **kwargs):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, **kwargs)

    def forward(self, x):
        out, _ = self.gru(x)
        return out


class LSTMWrapper(nn.Module):
    def __init__(self, input_size, hidden_size, **kwargs):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, **kwargs)

    def forward(self, x):
        out, _ = self.lstm(x)
        return out

def generate_random_rnn(seq_len=10, device=None):
    """
    生成符合 Sun et al., 2024 论文描述的随机 RNN 模型
    返回:
        model: PyTorch nn.Module
        layer_seq: List[str], 真实层序列
        input_shape: Tuple, 输入形状 (1, seq_len, input_dim)
    """
    layers = []
    layer_seq = []
    device = device or DEFAULT_DEVICE
    
    # 1. 随机层数 depth ∈ [5, 50]
    depth = random.randint(5, 50)
    
    # 2. 初始输入维度
    input_dim = random.choice(DIM_CHOICES)
    original_input_dim = input_dim
    
    for i in range(depth):
        is_last = (i == depth - 1)
        is_second_last = (i == depth - 2)
        
        # --- 确定层类型 ---
        if is_last:
            layer_type = "fcn"
        elif is_second_last:
            layer_type = "fcn"
        else:
            layer_type = random.choice(LAYER_TYPES)
            
        # --- 确定输出维度 ---
        if is_last:
            output_dim = 1 # 回归任务，最后一层输出维度为 1
        else:
            output_dim = random.choice(DIM_CHOICES)
            
        # --- 构建层 ---
        if layer_type == "rnn":
            layers.append(RNNWrapper(input_dim, output_dim, batch_first=True))
            layer_seq.append("rnn")
        elif layer_type == "gru":
            layers.append(GRUWrapper(input_dim, output_dim, batch_first=True))
            layer_seq.append("gru")
        elif layer_type == "lstm":
            layers.append(LSTMWrapper(input_dim, output_dim, batch_first=True))
            layer_seq.append("lstm")
        elif layer_type == "fcn":
            layers.append(nn.Linear(input_dim, output_dim))
            layer_seq.append("fcn")
            
        # 更新下一层的输入维度
        input_dim = output_dim
        
        # --- 激活函数处理 ---
        if is_last:
            # 最后一层强制 Sigmoid
            layers.append(nn.Sigmoid())
            layer_seq.append("sigmoid")
        else:
            # 其他层（包括倒数第二层 FCN）50% 概率附加激活函数
            if random.random() < 0.5:
                act_name = random.choice(ACTIVATION_CHOICES)
                if act_name == "sigmoid":
                    layers.append(nn.Sigmoid())
                    layer_seq.append("sigmoid")
                else:
                    layers.append(nn.Tanh())
                    layer_seq.append("tanh")
    
    model = nn.Sequential(*layers)
    # 可选地执行一次 GPU 前向，通过 cuda device 加速校验，再迁回 CPU
    if device.type == "cuda":
        try:
            model = model.to(device)
            with torch.no_grad():
                dummy_input = torch.zeros((1, seq_len, original_input_dim), device=device)
                model(dummy_input)
        finally:
            model = model.cpu()
    else:
        model = model.cpu()
    input_shape = (1, seq_len, original_input_dim)
    
    return model, layer_seq, input_shape

if __name__ == "__main__":
    # 测试生成
    print("Generating a random RNN...")
    model, seq, shape = generate_random_rnn()
    
    if model:
        print(f"Input Shape: {shape}")
        print(f"Layer Sequence: {seq}")
        print(f"Total Layers (Depth): {len([x for x in seq if x in LAYER_TYPES])}")
        print(f"Total Sequence Length: {len(seq)}")
        # print(model)
        
        # 验证前向传播
        try:
            x = torch.randn(shape)
            y = model(x)
            print(f"Forward pass successful. Output shape: {y.shape}")
            # 预期输出形状: (1, seq_len, 1) 因为我们保留了序列维度
        except Exception as e:
            print(f"Forward pass failed: {e}")
