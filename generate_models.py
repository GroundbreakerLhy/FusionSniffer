import os
import json
import torch
import random
import datetime
import argparse
import numpy as np
import h5py
import shutil
from pathlib import Path
from generate_cnn import generate_random_cnn
from generate_rnn import generate_random_rnn

# 设置随机种子
random.seed(42)
torch.manual_seed(42)
np.random.seed(42)

# 配置
DATA_ROOT = Path("data")
CONFIG_FILE = "dataset_config.json"
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clean_model_dirs(model_type):
    """Delete existing data/{model_type} directory before regeneration."""
    target_dir = DATA_ROOT / model_type
    if target_dir.exists():
        shutil.rmtree(target_dir)
        print(f"Removed existing data for {model_type} at {target_dir}")


def resolve_device(device_arg) -> torch.device:
    if device_arg is None:
        return DEFAULT_DEVICE
    requested = torch.device(device_arg)
    if requested.type == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        return torch.device("cpu")
    return requested


def load_config():
    with open(CONFIG_FILE, "r") as f:
        return json.load(f)

def save_labels_to_h5(h5_path, layer_seq, op_list):
    """
    保存 Phase I 的 ground-truth 标签到 HDF5
    """
    # 初始化计数
    op_counts = {op: 0 for op in op_list}
    for layer in layer_seq:
        if layer in op_counts:
            op_counts[layer] += 1
        else:
            # 如果遇到不在 op_list 中的层，可以选择忽略或报错
            # 这里假设 op_list 覆盖了所有生成的层类型
            pass
            
    # 转换为数组
    # shape: (1, O) - 这里我们只保存一个样本的标签，但在 HDF5 中通常是 (K, O)
    # 但因为我们是每个模型一个文件，所以这里保存 (O,) 或 (1, O) 都可以
    # 按照用户描述: /labels/ops_exist (K, O), /labels/ops_count (K, O)
    # 这里的 K 指的是 kernel 数量？还是样本数量？
    # 用户说 "sidechannel.h5 (每个模型一个)"
    # 如果是每个模型一个文件，那么 K 可能是 1 (整个模型的标签) 
    # 或者 K 是该模型执行时的 kernel 数量 (用于 kernel 级分类)
    # 但 Phase I 任务通常是预测整个模型包含哪些操作 (Model-level classification) 
    # 或者预测每个 kernel 是什么操作 (Kernel-level classification)
    # 既然是 "Ground-truth Labels (Phase I)"，且对应 "操作存在性"，通常指 Model-level。
    # 但如果是 Kernel-level，我们需要知道每个 kernel 对应哪个 op。
    # 目前我们只有 layer_sequence，不知道编译后的 kernel 对应关系。
    # 所以这里我们保存 Model-level 的统计信息。
    # 为了兼容性，我们保存为 (1, O) 的数组。
    
    counts_arr = np.array([op_counts[op] for op in op_list], dtype=np.int32).reshape(1, -1)
    exist_arr = (counts_arr > 0).astype(bool)
    
    with h5py.File(h5_path, 'w') as f:
        # 创建 labels 组
        g_labels = f.create_group('labels')
        g_labels.create_dataset('ops_count', data=counts_arr)
        g_labels.create_dataset('ops_exist', data=exist_arr)
        
        # 保存 op_list 作为属性
        # HDF5 属性不支持直接保存 list of strings，需要转换
        # 使用 numpy string 类型
        f.attrs['op_list'] = np.array(op_list, dtype='S')
        
        # 预留 features 组
        g_features = f.create_group('features')
        # 这里不写入数据，等待后续采集填入

def save_model_data(model, layer_seq, input_shape, model_id, model_type, split, op_list):
    """
    保存单个模型的数据
    """
    # 创建目录: data/{type}/{split}/model_{id}
    model_dir_name = f"model_{model_id:04d}"
    save_dir = DATA_ROOT / model_type / split / model_dir_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. 保存 model.pt (TorchScript)
    try:
        scripted_model = torch.jit.script(model)
        scripted_model.save(save_dir / "model.pt")
    except Exception as e:
        print(f"Warning: Failed to script model {model_type}_{model_id}: {e}")
        try:
            torch.save(model, save_dir / "model_raw.pth")
        except:
            return False

    # 2. 保存 meta.json
    meta = {
        "model_id": f"{model_type}_{model_id:04d}",
        "type": model_type,
        "task": "classification" if model_type == "cnn" else "regression",
        "input_shape": input_shape,
        "num_layers": len(layer_seq),
        "layer_sequence": layer_seq,
        "tvm_optimized": False,
        "generated_at": datetime.datetime.now().isoformat()
    }
    
    with open(save_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
        
    # 3. 保存 sidechannel.h5 (Labels only)
    save_labels_to_h5(save_dir / "sidechannel.h5", layer_seq, op_list)
        
    return True

def generate_split(model_type, target_count, split, op_list, device):
    """Generate a split (train/test) ensuring exact target_count valid models."""
    saved = 0
    attempts = 0

    while saved < target_count:
        attempts += 1
        if model_type == "cnn":
            model, seq, shape = generate_random_cnn(device=device)
        else:
            model, seq, shape = generate_random_rnn(device=device)

        if model is None:
            continue

        if save_model_data(model, seq, shape, saved, model_type, split, op_list):
            saved += 1
            if saved % 100 == 0 or saved == target_count:
                print(f"Generated {model_type} {split}: {saved}/{target_count} (attempts: {attempts})")

    if attempts > target_count:
        print(f"Finished {model_type} {split}: {saved} models after {attempts} attempts")


def generate_dataset(model_type, total_count, train_ratio=0.8, op_list=None, device=DEFAULT_DEVICE):
    print(f"Starting generation for {model_type} (Total: {total_count})...")

    num_train = int(total_count * train_ratio)
    num_test = total_count - num_train

    generate_split(model_type, num_train, "train", op_list, device)
    generate_split(model_type, num_test, "test", op_list, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate CNN/RNN dataset for FusionSniffer")
    parser.add_argument("--type", type=str, choices=["cnn", "rnn", "all"], default="all", help="Model type to generate")
    parser.add_argument("--device", type=str, default=None, help="Torch device to run generation on (e.g., cuda, cuda:0, cpu)")
    args = parser.parse_args()
    
    config = load_config()
    op_list = config["op_list"]
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    
    if args.type in ["cnn", "all"]:
        clean_model_dirs("cnn")
        generate_dataset("cnn", config["total_samples"]["cnn"], config["split"]["train"], op_list, device)
        
    if args.type in ["rnn", "all"]:
        clean_model_dirs("rnn")
        generate_dataset("rnn", config["total_samples"]["rnn"], config["split"]["train"], op_list, device)
