import os
import json
import torch
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
import tvm
from tvm import relay
from tvm.contrib import graph_executor
import tvm.auto_scheduler as auto_scheduler
from tvm.autotvm.tuner import XGBTuner
from tvm import autotvm

# 配置
DATA_ROOT = Path("data")
DEFAULT_TARGET = "cuda"
DEFAULT_TARGET_HOST = "llvm"


def load_config():
    """加载数据集配置"""
    with open("dataset_config.json", "r") as f:
        return json.load(f)


def load_model_meta(model_dir):
    """加载模型元数据"""
    meta_path = model_dir / "meta.json"
    with open(meta_path, "r") as f:
        return json.load(f)


def compile_model_with_tvm(
    model_path,
    input_shape,
    model_type,
    target="cuda",
    use_autotuning=False,
    tuning_records=None,
):
    """
    使用 TVM 编译 PyTorch 模型

    Args:
        model_path: TorchScript 模型路径
        input_shape: 输入形状 (tuple)
        model_type: "cnn" 或 "rnn"
        target: 目标设备，如 "cuda", "cuda -arch=sm_86"
        use_autotuning: 是否使用 AutoTVM 调优
        tuning_records: AutoTVM 调优记录路径

    Returns:
        lib: 编译后的 TVM 模块
        params: 模型参数
    """
    # 1. 加载 TorchScript 模型
    scripted_model = torch.jit.load(model_path)
    scripted_model.eval()

    # 2. 准备输入样例（用于 tracing）
    if model_type == "cnn":
        # CNN: (B, C, H, W)
        input_data = torch.randn(input_shape)
        input_name = "input0"
        shape_list = [(input_name, input_shape)]
    else:
        # RNN: (B, seq_len, input_dim)
        input_data = torch.randn(input_shape)
        input_name = "input0"
        shape_list = [(input_name, input_shape)]

    # 3. 转换为 Relay IR
    mod, params = relay.frontend.from_pytorch(scripted_model, shape_list)

    # 4. 设置目标和优化配置
    if target.startswith("cuda"):
        tvm_target = tvm.target.Target(target, host=DEFAULT_TARGET_HOST)
    else:
        tvm_target = tvm.target.Target(target)

    # 5. 应用优化 Pass（包含算子融合）
    # TVM 默认优化流程已包含 FuseOps pass
    with tvm.transform.PassContext(opt_level=3):
        # opt_level=3 启用最激进的优化，包括：
        # - FoldConstant
        # - FuseOps (Conv+BN+ReLU 等)
        # - CombineParallelConv2D
        # - AlterOpLayout (针对 GPU)
        # - etc.

        if use_autotuning and tuning_records and os.path.exists(tuning_records):
            # 使用已有的调优记录
            with autotvm.apply_history_best(tuning_records):
                with tvm.transform.PassContext(
                    opt_level=3, config={"relay.backend.use_auto_scheduler": False}
                ):
                    lib = relay.build(mod, target=tvm_target, params=params)
        else:
            # 不使用 AutoTVM，直接编译
            lib = relay.build(mod, target=tvm_target, params=params)

    return lib, params


def autotune_model(mod, params, target, log_file, n_trial=1000):
    """
    使用 AutoTVM 对模型进行调优

    Args:
        mod: Relay IR 模块
        params: 模型参数
        target: TVM 目标
        log_file: 调优日志路径
        n_trial: 调优迭代次数
    """
    print(f"Starting AutoTVM tuning (n_trial={n_trial})...")

    # 提取可调优的任务
    tasks = autotvm.task.extract_from_program(mod["main"], target=target, params=params)

    if len(tasks) == 0:
        print("No tunable tasks found.")
        return

    print(f"Found {len(tasks)} tunable tasks")

    # 为每个任务运行调优
    for i, task in enumerate(tasks):
        print(f"Tuning task {i+1}/{len(tasks)}: {task.name}")

        # 配置调优器
        tuner = XGBTuner(task, loss_type="rank")

        # 运行调优
        tuner.tune(
            n_trial=min(n_trial, len(task.config_space)),
            measure_option=autotvm.measure_option(
                builder=autotvm.LocalBuilder(timeout=10),
                runner=autotvm.LocalRunner(
                    number=20, repeat=3, timeout=4, min_repeat_ms=150
                ),
            ),
            callbacks=[autotvm.callback.log_to_file(log_file)],
        )

    print(f"AutoTVM tuning completed. Results saved to {log_file}")


def save_tvm_module(lib, save_dir):
    """
    保存 TVM 编译后的模块为 .tar 格式

    Args:
        lib: TVM 编译后的模块
        save_dir: 保存目录
    """
    tar_path = save_dir / "tvm_module.tar"
    lib.export_library(str(tar_path))
    print(f"Saved TVM module to {tar_path}")


def update_meta_tvm_status(model_dir):
    """更新 meta.json 中的 tvm_optimized 状态"""
    meta_path = model_dir / "meta.json"
    with open(meta_path, "r") as f:
        meta = json.load(f)

    meta["tvm_optimized"] = True

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)


def compile_dataset(
    model_type,
    split,
    target="cuda",
    use_autotuning=False,
    n_trial=1000,
    start_idx=0,
    end_idx=None,
):
    """
    编译指定类型和 split 的所有模型

    Args:
        model_type: "cnn" 或 "rnn"
        split: "train" 或 "test"
        target: TVM 目标设备
        use_autotuning: 是否使用 AutoTVM
        n_trial: AutoTVM 调优次数
        start_idx: 起始模型索引
        end_idx: 结束模型索引（None 表示全部）
    """
    split_dir = DATA_ROOT / model_type / split

    if not split_dir.exists():
        print(f"Error: {split_dir} does not exist")
        return

    # 获取所有模型目录
    model_dirs = sorted(
        [d for d in split_dir.iterdir() if d.is_dir() and d.name.startswith("model_")]
    )

    if end_idx is not None:
        model_dirs = model_dirs[start_idx:end_idx]
    else:
        model_dirs = model_dirs[start_idx:]

    print(
        f"Compiling {len(model_dirs)} models in {model_type}/{split} (target: {target})"
    )

    for model_dir in tqdm(model_dirs, desc=f"Compiling {model_type}/{split}"):
        # 检查是否已编译
        if (model_dir / "tvm_module.tar").exists():
            continue

        # 加载元数据
        meta = load_model_meta(model_dir)
        input_shape = tuple(meta["input_shape"])

        # 查找模型文件
        model_path = model_dir / "model.pt"
        if not model_path.exists():
            model_path = model_dir / "model_raw.pth"
            if not model_path.exists():
                print(f"Warning: No model file found in {model_dir}")
                continue

        # AutoTVM 调优记录路径
        tuning_log = None
        if use_autotuning:
            tuning_log = model_dir / "autotvm_tuning.log"

            # 如果调优记录不存在，先进行调优
            if not tuning_log.exists():
                scripted_model = torch.jit.load(model_path)
                scripted_model.eval()

                if model_type == "cnn":
                    input_data = torch.randn(input_shape)
                    shape_list = [("input0", input_shape)]
                else:
                    input_data = torch.randn(input_shape)
                    shape_list = [("input0", input_shape)]

                mod, params = relay.frontend.from_pytorch(scripted_model, shape_list)

                if target.startswith("cuda"):
                    tvm_target = tvm.target.Target(target, host=DEFAULT_TARGET_HOST)
                else:
                    tvm_target = tvm.target.Target(target)

                autotune_model(mod, params, tvm_target, str(tuning_log), n_trial)

        # 编译模型
        lib, params = compile_model_with_tvm(
            model_path,
            input_shape,
            model_type,
            target=target,
            use_autotuning=use_autotuning,
            tuning_records=str(tuning_log) if tuning_log else None,
        )

        # 保存编译后的模块
        save_tvm_module(lib, model_dir)

        # 更新 meta.json
        update_meta_tvm_status(model_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compile PyTorch models with TVM optimization"
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["cnn", "rnn", "all"],
        default="all",
        help="Model type to compile",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "test", "all"],
        default="all",
        help="Dataset split to compile",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=DEFAULT_TARGET,
        help="TVM target (e.g., 'cuda', 'cuda -arch=sm_86', 'llvm')",
    )
    parser.add_argument("--autotune", action="store_true", help="Enable AutoTVM tuning")
    parser.add_argument(
        "--n-trial", type=int, default=1000, help="Number of AutoTVM trials per task"
    )
    parser.add_argument("--start-idx", type=int, default=0, help="Start model index")
    parser.add_argument(
        "--end-idx", type=int, default=None, help="End model index (exclusive)"
    )
    args = parser.parse_args()

    model_types = ["cnn", "rnn"] if args.type == "all" else [args.type]
    splits = ["train", "test"] if args.split == "all" else [args.split]

    for model_type in model_types:
        for split in splits:
            compile_dataset(
                model_type,
                split,
                target=args.target,
                use_autotuning=args.autotune,
                n_trial=args.n_trial,
                start_idx=args.start_idx,
                end_idx=args.end_idx,
            )

    print("TVM compilation completed!")
