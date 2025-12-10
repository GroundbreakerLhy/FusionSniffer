import torch
import torch.nn as nn
import random

# 设置随机种子
random.seed(42)
torch.manual_seed(42)

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 配置参数
CHANNEL_CHOICES = [32, 64, 128, 256, 512]
KERNEL_CHOICES = [3, 5]
ACTIVATION_CHOICES = ["relu", "tanh", "sigmoid"]
BLOCK_TYPES = ["conv2d", "resconv", "depthconv"]
BLOCK_PROBS = [0.6, 0.2, 0.2]

class ResNetBlock(nn.Module):
    """
    ResNet Block 实现
    Structure: Conv -> BN -> ReLU -> Conv -> BN -> (+Input) -> ReLU
    支持动态 kernel_size
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(ResNetBlock, self).__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class MobileNetBlock(nn.Module):
    """
    MobileNet V1 风格的深度可分离卷积 (Depthwise Separable Convolution)
    Structure: Depthwise Conv -> BN -> ReLU -> Pointwise Conv -> BN -> ReLU
    支持动态 kernel_size
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(MobileNetBlock, self).__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.relu(self.bn1(self.depthwise(x)))
        out = self.relu(self.bn2(self.pointwise(out)))
        return out

def get_random_activation():
    """随机选择激活函数"""
    name = random.choice(ACTIVATION_CHOICES)
    if name == "relu":
        return nn.ReLU(), "relu"
    elif name == "tanh":
        return nn.Tanh(), "tanh"
    elif name == "sigmoid":
        return nn.Sigmoid(), "sigmoid"
    return nn.ReLU(), "relu"

def generate_random_cnn(input_shape=(1, 3, 32, 32), num_classes=10, device=None):
    """
    生成符合 Sun et al., 2024 论文描述的随机 CNN 模型
    返回:
        model: PyTorch nn.Module
        layer_seq: List[str], 真实层序列
        input_shape: Tuple, 输入形状
    """
    layers = []
    layer_seq = []
    device = device or DEFAULT_DEVICE
    
    current_channels = input_shape[1]
    
    # 1. 卷积主体 (5-20 层)
    num_conv_blocks = random.randint(5, 20)
    
    for _ in range(num_conv_blocks):
        # 随机选择 Block 类型
        block_type = random.choices(BLOCK_TYPES, weights=BLOCK_PROBS, k=1)[0]
        
        # 随机参数
        out_channels = random.choice(CHANNEL_CHOICES)
        kernel_size = random.choice(KERNEL_CHOICES)
        stride = 1 # 默认 stride=1，依靠 pooling 降维
        padding = kernel_size // 2
        
        # 构建核心卷积部分
        if block_type == "conv2d":
            layers.append(nn.Conv2d(current_channels, out_channels, kernel_size, stride, padding))
            layer_seq.append("conv2d")
        elif block_type == "resconv":
            layers.append(ResNetBlock(current_channels, out_channels, kernel_size, stride))
            layer_seq.append("resconv")
        elif block_type == "depthconv":
            layers.append(MobileNetBlock(current_channels, out_channels, kernel_size, stride))
            layer_seq.append("depthconv")
            
        current_channels = out_channels
        
        # 辅助操作 (独立随机添加)
        # 1. Pooling
        if random.choice([True, False]):
            pool_type = random.choice(["max", "avg"])
            if pool_type == "max":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2, padding=0))
            else:
                layers.append(nn.AvgPool2d(kernel_size=2, stride=2, padding=0))
            layer_seq.append("pooling")
            
        # 2. Batch Normalization
        if random.choice([True, False]):
            layers.append(nn.BatchNorm2d(current_channels))
            layer_seq.append("bn")
            
        # 3. Activation
        if random.choice([True, False]):
            act_layer, act_name = get_random_activation()
            layers.append(act_layer)
            layer_seq.append(act_name)

    # 构建卷积部分模型用于计算 Flatten 形状
    conv_part = nn.Sequential(*layers).to(device)
    
    # 计算 Flatten 后的大小
    with torch.no_grad():
        dummy_input = torch.zeros(input_shape, device=device)
        try:
            dummy_out = conv_part(dummy_input)
            flatten_dim = dummy_out.view(1, -1).size(1)
        except Exception as e:
            # 如果因为 Pooling 导致尺寸太小报错，返回 None
            # print(f"Generation failed: {e}")
            return None, None, None
            
    if flatten_dim == 0:
        return None, None, None
    
    conv_part.to("cpu")

    layers.append(nn.Flatten())
    
    # 2. FCN 头 (1-5 层)
    num_fcn = random.randint(1, 5)
    current_dim = flatten_dim
    
    for i in range(num_fcn):
        is_last = (i == num_fcn - 1)
        is_second_last = (i == num_fcn - 2)
        
        if is_last:
            # 最后一层: FCN + Softmax
            layers.append(nn.Linear(current_dim, num_classes))
            layers.append(nn.Softmax(dim=1))
            layer_seq.extend(["fcn", "softmax"])
        elif is_second_last:
            # 倒数第二层: FCN + ReLU (作为中间层处理)
            out_dim = random.choice([64, 128, 256, 512])
            layers.append(nn.Linear(current_dim, out_dim))
            layers.append(nn.ReLU()) 
            layer_seq.extend(["fcn", "relu"])
            current_dim = out_dim
        else:
            # 中间层: FCN + ReLU
            out_dim = random.choice([64, 128, 256, 512])
            layers.append(nn.Linear(current_dim, out_dim))
            layers.append(nn.ReLU())
            layer_seq.extend(["fcn", "relu"])
            current_dim = out_dim

    model = nn.Sequential(*layers).cpu()
    return model, layer_seq, input_shape

if __name__ == "__main__":
    # 简单的测试代码，用于验证生成逻辑
    print("Generating a random CNN...")
    model, seq, shape = generate_random_cnn()
    
    if model:
        print(f"Input Shape: {shape}")
        print(f"Layer Sequence: {seq}")
        print(f"Total Sequence Length: {len(seq)}")
        # print(model) # 取消注释以查看详细结构
    else:
        print("Generation failed (likely due to invalid shape).")
