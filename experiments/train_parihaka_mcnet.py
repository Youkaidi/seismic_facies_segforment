"""Legacy Parihaka ELL/VTPM experiments. For manuscript MC-Net, use experiments.train_mcnet_revision."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

# 允许使用“python experiments/train_parihaka_mcnet.py”直接运行。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ablation.run_ablation import (
    F3SectionDataset,
    MetricAccumulator,
    PALETTE,
    add_pair_loss_arguments,
    load_checkpoint,
    make_loader,
    train_variant,
)
from ablation.model import UNet


class ParihakaSectionDataset(F3SectionDataset):
    """读取 crossline 剖面，并使用训练集统计量标准化振幅。"""

    def __init__(
        self,
        seismic_path: str,
        label_path: str,
        mean: float,
        std: float,
        indices: Optional[Sequence[int]] = None,
        output_size: Optional[Tuple[int, int]] = None,
        preload: bool = False,
    ) -> None:
        super().__init__(
            seismic_path,
            label_path,
            orientation="crossline",
            indices=indices,
            output_size=output_size,
        )
        if preload:
            # Crossline slices are highly non-contiguous in the on-disk
            # [inline, crossline, sample] layout. Sequentially preloading the
            # arrays avoids thousands of random disk reads during each epoch.
            self.seismic = np.load(seismic_path)
            self.labels = np.load(label_path)
        if std <= 0:
            raise ValueError("训练集标准差必须大于0")
        self.mean = float(mean)
        self.std = float(std)

    def __getitem__(self, item: int):
        seismic, labels, section_index = super().__getitem__(item)
        seismic = (seismic - self.mean) / self.std
        return seismic, labels, section_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="./data/Parihaka/splits")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--preload-data",
        action="store_true",
        help="将npy数组预加载到内存，避免crossline随机磁盘读取",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--train-height", type=int, default=256)
    parser.add_argument("--train-width", type=int, default=192)
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lambda-vtpm", type=float, default=0.1)
    parser.add_argument("--variant", choices=("full", "boundary_continuity"), default="full")
    add_pair_loss_arguments(parser)
    parser.add_argument("--vtpm-smoothing", type=float, default=1e-6)
    parser.add_argument("--ell-dice-weight", type=float, default=0.8)
    parser.add_argument("--ell-ce-weight", type=float, default=0.2)
    parser.add_argument("--ell-dice-gamma", type=float, default=0.3)
    parser.add_argument("--ell-ce-gamma", type=float, default=0.3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="跳过训练，读取最佳检查点并重新评价",
    )
    parser.add_argument("--max-train-sections", type=int)
    parser.add_argument("--max-validation-sections", type=int)
    parser.add_argument("--max-test-sections", type=int)
    parser.set_defaults(amp=True)
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用CUDA，但当前PyTorch无法访问GPU")
    return device


def read_metadata(data_root: Path) -> dict:
    metadata_path = data_root / "split_metadata.json"
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("layout") != "[inline, crossline, sample]":
        raise ValueError("不支持的数据排列方式")
    return metadata


def split_paths(data_root: Path, split_name: str) -> Tuple[str, str]:
    seismic = data_root / f"{split_name}_seismic.npy"
    labels = data_root / f"{split_name}_labels.npy"
    if not seismic.is_file() or not labels.is_file():
        raise FileNotFoundError(f"缺少{split_name}数据：{seismic} 或 {labels}")
    return str(seismic), str(labels)


def class_weights_from_metadata(metadata: dict, num_classes: int) -> np.ndarray:
    counts = np.asarray(metadata["splits"]["train"]["class_counts"], dtype=np.int64)
    if counts.shape != (num_classes,) or np.any(counts <= 0):
        raise ValueError(f"训练集类别计数无效：{counts.tolist()}")
    return np.sqrt(counts.sum() / counts.astype(np.float64)).astype(np.float32)


def limited_indices(count: int, maximum: Optional[int]) -> list[int]:
    if maximum is None:
        return list(range(count))
    if maximum <= 0:
        raise ValueError("剖面数量上限必须大于0")
    return list(range(min(count, maximum)))


def build_datasets(args: argparse.Namespace, metadata: dict) -> Dict[str, F3SectionDataset]:
    data_root = Path(args.data_root)
    mean = float(metadata["normalization_from_train"]["mean"])
    std = float(metadata["normalization_from_train"]["std"])
    datasets: Dict[str, F3SectionDataset] = {}
    for split_name, maximum in (
        ("train", args.max_train_sections),
        ("validation", args.max_validation_sections),
        ("test", args.max_test_sections),
    ):
        seismic_path, label_path = split_paths(data_root, split_name)
        shape = np.load(label_path, mmap_mode="r").shape
        indices = limited_indices(shape[1], maximum)
        # 训练和推理必须保持相同尺度；最终再把logits恢复到原始网格。
        output_size = (args.train_height, args.train_width)
        datasets[split_name] = ParihakaSectionDataset(
            seismic_path,
            label_path,
            mean,
            std,
            indices=indices,
            output_size=output_size,
            preload=args.preload_data,
        )
    return datasets


@torch.no_grad()
def evaluate_resized_and_native(
    model: torch.nn.Module,
    loader: DataLoader,
    native_label_path: Path,
    num_classes: int,
    device: torch.device,
    amp_enabled: bool,
    output_dir: Optional[Path],
    dataset_name: str,
    original_crossline_start: int,
    save_prediction_volume: bool,
) -> Tuple[MetricAccumulator, MetricAccumulator]:
    """同时计算模型尺度指标和恢复到原始网格后的指标。"""
    model.eval()
    resized_accumulator = MetricAccumulator(num_classes)
    native_accumulator = MetricAccumulator(num_classes)
    native_labels = np.load(native_label_path, mmap_mode="r")
    native_height = native_labels.shape[2]
    native_width = native_labels.shape[0]
    prediction_volume = None
    temporary_path = None
    final_path = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    if save_prediction_volume:
        if output_dir is None:
            raise ValueError("保存预测体时必须提供输出目录")
        temporary_path = output_dir / f".{dataset_name}_predictions.tmp.npy"
        final_path = output_dir / f"{dataset_name}_predictions.npy"
        prediction_volume = np.lib.format.open_memmap(
            temporary_path,
            mode="w+",
            dtype=np.uint8,
            shape=native_labels.shape,
        )
    section_count = len(loader.dataset)
    saved_indices = {0, section_count // 2, section_count - 1}
    try:
        for inputs, targets, section_indices in loader:
            inputs = inputs.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(inputs)
            resized_predictions = torch.argmax(logits, dim=1).cpu().numpy()
            native_predictions = torch.argmax(
                F.interpolate(
                    logits.float(),
                    size=(native_height, native_width),
                    mode="bilinear",
                    align_corners=False,
                ),
                dim=1,
            ).cpu().numpy().astype(np.uint8)
            resized_targets = targets.numpy()
            for resized_prediction, resized_target, native_prediction, section_index in zip(
                resized_predictions,
                resized_targets,
                native_predictions,
                section_indices.tolist(),
            ):
                native_target = np.asarray(native_labels[:, section_index, :]).T
                resized_accumulator.update(resized_prediction, resized_target)
                native_accumulator.update(native_prediction, native_target)
                if prediction_volume is not None:
                    prediction_volume[:, section_index, :] = native_prediction.T
                if output_dir is not None and section_index in saved_indices:
                    crossline = original_crossline_start + section_index
                    Image.fromarray(PALETTE[native_prediction], mode="RGB").save(
                        output_dir / f"{dataset_name}_crossline_{crossline}.png"
                    )
        if prediction_volume is not None:
            prediction_volume.flush()
            del prediction_volume
            prediction_volume = None
            os.replace(temporary_path, final_path)
    except Exception:
        if prediction_volume is not None:
            del prediction_volume
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
        raise
    return resized_accumulator, native_accumulator


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def per_class_metrics(accumulator: MetricAccumulator) -> list[dict]:
    """由混淆矩阵计算逐类别精确率、召回率和IoU。"""
    confusion = accumulator.confusion.astype(np.float64)
    true_positive = np.diag(confusion)
    target_total = confusion.sum(axis=1)
    prediction_total = confusion.sum(axis=0)
    union = target_total + prediction_total - true_positive

    def divide(numerator: float, denominator: float) -> float:
        return float(numerator / denominator) if denominator > 0 else float("nan")

    return [
        {
            "class_id": class_id,
            "precision": divide(true_positive[class_id], prediction_total[class_id]),
            "recall": divide(true_positive[class_id], target_total[class_id]),
            "iou": divide(true_positive[class_id], union[class_id]),
            "support": int(target_total[class_id]),
            "predicted_pixels": int(prediction_total[class_id]),
        }
        for class_id in range(accumulator.num_classes)
    ]


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).resolve()
    default_output = (
        "./result/parihaka_mcnet_boundary_continuity"
        if args.variant == "boundary_continuity"
        else "./result/parihaka_mcnet"
    )
    output_dir = Path(args.output_dir or default_output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)
    configuration_path = output_dir / "configuration.json"
    previous_configuration = None
    if configuration_path.is_file():
        with configuration_path.open("r", encoding="utf-8") as handle:
            previous_configuration = json.load(handle)
        if previous_configuration.get("variant", "full") != args.variant:
            raise ValueError("Use the original --variant or choose a different --output-dir")
    metadata = read_metadata(data_root)
    device = resolve_device(args.device)
    datasets = build_datasets(args, metadata)
    class_weights = class_weights_from_metadata(metadata, args.num_classes)

    configuration = vars(args).copy()
    configuration.update(
        {
            "model": (
                "MC-Net (U-Net + ELL + boundary and continuity losses)"
                if args.variant == "boundary_continuity"
                else "MC-Net (U-Net + ELL + differentiable VTPM)"
            ),
            "device_resolved": str(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "train_sections": len(datasets["train"]),
            "validation_sections": len(datasets["validation"]),
            "test_sections": len(datasets["test"]),
            "class_weights": class_weights.tolist(),
            "normalization": metadata["normalization_from_train"],
            "split_ranges": {
                name: values["crossline_range"]
                for name, values in metadata["splits"].items()
            },
        }
    )
    if args.evaluate_only and previous_configuration is not None:
        # 仅重算指标时保留原始训练配置，避免把评价命令误记成训练命令。
        configuration = previous_configuration
    else:
        with configuration_path.open("w", encoding="utf-8") as handle:
            json.dump(configuration, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(
        "设备=%s，训练/验证/测试剖面=%d/%d/%d，类别权重=%s"
        % (
            device,
            len(datasets["train"]),
            len(datasets["validation"]),
            len(datasets["test"]),
            np.round(class_weights, 4).tolist(),
        ),
        flush=True,
    )

    if args.evaluate_only:
        checkpoint_path = output_dir / args.variant / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"缺少最佳检查点：{checkpoint_path}")
        model = UNet(
            in_channels=1,
            num_classes=args.num_classes,
            base_channels=args.base_channels,
        ).to(device)
        model.load_state_dict(load_checkpoint(str(checkpoint_path), device)["model"])
        history_path = output_dir / args.variant / "history.csv"
        with history_path.open("r", encoding="utf-8-sig", newline="") as handle:
            history = list(csv.DictReader(handle))
        previous_summary_path = output_dir / "summary.json"
        training_seconds = 0.0
        if previous_summary_path.is_file():
            with previous_summary_path.open("r", encoding="utf-8") as handle:
                training_seconds = float(json.load(handle).get("training_seconds", 0.0))
    else:
        model, history, training_seconds = train_variant(
            args.variant, args, datasets, class_weights, device
        )
    amp_enabled = args.amp and device.type == "cuda"

    validation_loader = make_loader(
        datasets["validation"],
        args.eval_batch_size,
        False,
        args.num_workers,
        args.seed,
        device,
    )
    validation_seismic, validation_labels = split_paths(data_root, "validation")
    del validation_seismic
    validation_resized, validation_native = evaluate_resized_and_native(
        model,
        validation_loader,
        Path(validation_labels),
        args.num_classes,
        device,
        amp_enabled,
        output_dir / "validation_examples",
        "validation",
        int(metadata["splits"]["validation"]["crossline_range"][0]),
        False,
    )

    test_loader = make_loader(
        datasets["test"],
        args.eval_batch_size,
        False,
        args.num_workers,
        args.seed,
        device,
    )
    test_seismic, test_labels = split_paths(data_root, "test")
    del test_seismic
    test_start = int(metadata["splits"]["test"]["crossline_range"][0])
    test_resized, test_native = evaluate_resized_and_native(
        model,
        test_loader,
        Path(test_labels),
        args.num_classes,
        device,
        amp_enabled,
        output_dir / "test_predictions",
        "test",
        test_start,
        True,
    )

    rows = []
    summary = {
        "configuration": configuration,
        "best_validation_miou_resized": max(
            float(item["validation_miou"]) for item in history
        ),
        "training_seconds": training_seconds,
        "evaluation_protocol": {
            "model_input_size": [args.train_height, args.train_width],
            "resized": "在模型输入尺度上与最近邻缩放标签比较",
            "native": "将logits双线性恢复至1006×590后与原始标签比较",
        },
        "datasets": {},
    }
    for dataset_name, accumulator in (
        ("validation_resized", validation_resized),
        ("validation_native", validation_native),
        ("test_resized", test_resized),
        ("test_native", test_native),
    ):
        metrics = accumulator.metrics(args.vtpm_smoothing)
        summary["datasets"][dataset_name] = metrics
        row = {"dataset": dataset_name}
        row.update(metrics)
        rows.append(row)
    write_metrics_csv(output_dir / "metrics.csv", rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        summary["test_native_per_class"] = per_class_metrics(test_native)
        summary["test_native_confusion_matrix"] = test_native.confusion.tolist()
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    write_metrics_csv(
        output_dir / "test_native_per_class.csv",
        per_class_metrics(test_native),
    )
    print("Parihaka MC-Net实验完成：%s" % output_dir, flush=True)


if __name__ == "__main__":
    main()
