"""将 Parihaka SEG-Y 按连续 crossline 区域划分为训练、验证和测试集。"""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


TEXTUAL_HEADER_SIZE = 3200
BINARY_HEADER_SIZE = 400
FILE_HEADER_SIZE = TEXTUAL_HEADER_SIZE + BINARY_HEADER_SIZE
TRACE_HEADER_SIZE = 240
INLINE_OFFSET = 188
CROSSLINE_OFFSET = 192

# 空间连续划分；相邻集合之间的 crossline 作为隔离带，不参与实验。
SPLIT_RANGES: Dict[str, Tuple[int, int]] = {
    "train": (2, 534),
    "validation": (545, 622),
    "test": (633, 782),
}
BUFFER_RANGES = [(535, 544), (623, 632)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "Parihaka",
        help="包含 parihaka_seismic.sgy 和 parihaka_labels.sgy 的目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录，默认为 <data-dir>/splits",
    )
    return parser.parse_args()


def read_binary_header(path: Path) -> dict:
    """读取划分所需的 SEG-Y 二进制卷头字段。"""
    with path.open("rb") as handle:
        handle.seek(TEXTUAL_HEADER_SIZE)
        header = handle.read(BINARY_HEADER_SIZE)
    if len(header) != BINARY_HEADER_SIZE:
        raise ValueError(f"SEG-Y 二进制卷头不完整：{path}")
    return {
        "sample_interval_us": struct.unpack(">H", header[16:18])[0],
        "samples_per_trace": struct.unpack(">H", header[20:22])[0],
        "sample_format_code": struct.unpack(">H", header[24:26])[0],
        "extended_text_headers": struct.unpack(">h", header[304:306])[0],
    }


def bytes_per_sample(format_code: int) -> int:
    """返回本数据所用 SEG-Y 样点格式的字节数。"""
    mapping = {1: 4, 16: 1}
    if format_code not in mapping:
        raise ValueError(f"暂不支持 SEG-Y 样点格式代码：{format_code}")
    return mapping[format_code]


def inspect_geometry(path: Path, samples: int, format_code: int) -> dict:
    """读取标准道头，并验证数据是 inline 优先的完整规则网格。"""
    trace_size = TRACE_HEADER_SIZE + samples * bytes_per_sample(format_code)
    payload_size = path.stat().st_size - FILE_HEADER_SIZE
    if payload_size <= 0 or payload_size % trace_size != 0:
        raise ValueError(f"文件大小与 SEG-Y 道长不匹配：{path}")
    trace_count = payload_size // trace_size

    mapped = np.memmap(path, dtype=np.uint8, mode="r")
    inline_headers = np.ndarray(
        (trace_count,), dtype=">i4", buffer=mapped,
        offset=FILE_HEADER_SIZE + INLINE_OFFSET, strides=(trace_size,),
    )
    crossline_headers = np.ndarray(
        (trace_count,), dtype=">i4", buffer=mapped,
        offset=FILE_HEADER_SIZE + CROSSLINE_OFFSET, strides=(trace_size,),
    )
    inline_values = np.unique(inline_headers).astype(np.int64)
    crossline_values = np.unique(crossline_headers).astype(np.int64)
    if len(inline_values) * len(crossline_values) != trace_count:
        raise ValueError("SEG-Y 道头不是完整规则网格")
    if not np.array_equal(inline_headers, np.repeat(inline_values, len(crossline_values))):
        raise ValueError("SEG-Y 道顺序不是 inline 优先顺序")
    if not np.array_equal(crossline_headers, np.tile(crossline_values, len(inline_values))):
        raise ValueError("SEG-Y crossline 道头顺序异常")
    result = {
        "trace_size": int(trace_size),
        "trace_count": int(trace_count),
        "inline_values": inline_values,
        "crossline_values": crossline_values,
    }
    del mapped
    return result


def ibm32_to_float32(words: np.ndarray) -> np.ndarray:
    """将大端 IBM 32 位浮点数向量化转换为 IEEE float32。"""
    unsigned = words.astype(np.uint32, copy=False)
    fraction = unsigned & np.uint32(0x00FFFFFF)
    exponent = ((unsigned >> np.uint32(24)) & np.uint32(0x7F)).astype(np.int32)
    values = np.ldexp(
        fraction.astype(np.float64),
        4 * (exponent - 64) - 24,
    )
    values[(unsigned & np.uint32(0x80000000)) != 0] *= -1.0
    values[unsigned == 0] = 0.0
    return values.astype(np.float32)


def trace_matrix(
    raw: bytes, trace_count: int, samples: int, trace_size: int, dtype: str
) -> np.ndarray:
    """从一组含道头的字节中建立二维样点视图。"""
    return np.ndarray(
        (trace_count, samples), dtype=dtype, buffer=raw,
        offset=TRACE_HEADER_SIZE,
        strides=(trace_size, np.dtype(dtype).itemsize),
    )


def trace_coordinates(
    raw: bytes, trace_count: int, trace_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """读取一组道的 inline 和 crossline 编号。"""
    inline = np.ndarray(
        (trace_count,), dtype=">i4", buffer=raw,
        offset=INLINE_OFFSET, strides=(trace_size,),
    )
    crossline = np.ndarray(
        (trace_count,), dtype=">i4", buffer=raw,
        offset=CROSSLINE_OFFSET, strides=(trace_size,),
    )
    return inline, crossline


def create_outputs(
    output_dir: Path,
    inline_count: int,
    samples: int,
    crossline_values: np.ndarray,
) -> tuple[dict, dict]:
    """创建临时 NPY 文件，完成全部校验后再改为正式文件名。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict = {}
    paths: dict = {}
    for split_name, (start, end) in SPLIT_RANGES.items():
        crossline_count = int(
            np.count_nonzero((crossline_values >= start) & (crossline_values <= end))
        )
        for kind, dtype in (("seismic", np.float32), ("labels", np.uint8)):
            final_path = output_dir / f"{split_name}_{kind}.npy"
            temporary_path = output_dir / f".{split_name}_{kind}.tmp.npy"
            if final_path.exists():
                raise FileExistsError(
                    f"为避免覆盖已有结果，已停止：{final_path}\n"
                    "如需重新划分，请先手动移动或删除原 splits 目录。"
                )
            if temporary_path.exists():
                temporary_path.unlink()
            arrays[(split_name, kind)] = np.lib.format.open_memmap(
                temporary_path,
                mode="w+",
                dtype=dtype,
                shape=(inline_count, crossline_count, samples),
            )
            paths[(split_name, kind)] = (temporary_path, final_path)
    return arrays, paths


def split_dataset(data_dir: Path, output_dir: Path) -> None:
    seismic_path = data_dir / "parihaka_seismic.sgy"
    label_path = data_dir / "parihaka_labels.sgy"
    for path in (seismic_path, label_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少输入文件：{path}")

    seismic_header = read_binary_header(seismic_path)
    label_header = read_binary_header(label_path)
    if seismic_header["sample_format_code"] != 1:
        raise ValueError("地震数据应为 SEG-Y 格式代码 1（IBM float32）")
    if label_header["sample_format_code"] != 16:
        raise ValueError("标签应为 SEG-Y 格式代码 16（int8）")
    if seismic_header["samples_per_trace"] != label_header["samples_per_trace"]:
        raise ValueError("地震数据与标签的每道样点数不一致")
    if seismic_header["extended_text_headers"] != 0 or label_header["extended_text_headers"] != 0:
        raise ValueError("当前脚本要求输入文件不含扩展文本卷头")

    samples = seismic_header["samples_per_trace"]
    seismic_geometry = inspect_geometry(seismic_path, samples, 1)
    label_geometry = inspect_geometry(label_path, samples, 16)
    for key in ("trace_count", "inline_values", "crossline_values"):
        if not np.array_equal(seismic_geometry[key], label_geometry[key]):
            raise ValueError(f"地震数据和标签的 {key} 不一致")

    inline_values = seismic_geometry["inline_values"]
    crossline_values = seismic_geometry["crossline_values"]
    masks = {
        name: (crossline_values >= start) & (crossline_values <= end)
        for name, (start, end) in SPLIT_RANGES.items()
    }
    assigned = np.zeros(len(crossline_values), dtype=bool)
    for mask in masks.values():
        if np.any(assigned & mask):
            raise ValueError("划分范围发生重叠")
        assigned |= mask

    arrays, paths = create_outputs(
        output_dir, len(inline_values), samples, crossline_values
    )
    class_counts = {name: np.zeros(6, dtype=np.int64) for name in SPLIT_RANGES}
    train_sum = 0.0
    train_sum_square = 0.0
    train_count = 0
    train_min = np.inf
    train_max = -np.inf
    seismic_trace_size = seismic_geometry["trace_size"]
    label_trace_size = label_geometry["trace_size"]
    crossline_count = len(crossline_values)

    try:
        with seismic_path.open("rb") as seismic_file, label_path.open("rb") as label_file:
            seismic_file.seek(FILE_HEADER_SIZE)
            label_file.seek(FILE_HEADER_SIZE)
            for inline_index, inline_number in enumerate(inline_values):
                seismic_raw = seismic_file.read(crossline_count * seismic_trace_size)
                label_raw = label_file.read(crossline_count * label_trace_size)
                if len(seismic_raw) != crossline_count * seismic_trace_size:
                    raise EOFError("地震 SEG-Y 在预期位置前结束")
                if len(label_raw) != crossline_count * label_trace_size:
                    raise EOFError("标签 SEG-Y 在预期位置前结束")

                seismic_inline, seismic_crossline = trace_coordinates(
                    seismic_raw, crossline_count, seismic_trace_size
                )
                label_inline, label_crossline = trace_coordinates(
                    label_raw, crossline_count, label_trace_size
                )
                expected_inline = np.full(crossline_count, inline_number, dtype=np.int32)
                if not np.array_equal(seismic_inline, expected_inline):
                    raise ValueError(f"地震 inline 道头不一致：{inline_number}")
                if not np.array_equal(label_inline, expected_inline):
                    raise ValueError(f"标签 inline 道头不一致：{inline_number}")
                if not np.array_equal(seismic_crossline, crossline_values):
                    raise ValueError(f"地震 crossline 道头不一致：inline {inline_number}")
                if not np.array_equal(label_crossline, crossline_values):
                    raise ValueError(f"标签 crossline 道头不一致：inline {inline_number}")

                seismic_words = trace_matrix(
                    seismic_raw, crossline_count, samples, seismic_trace_size, ">u4"
                )
                seismic_values = ibm32_to_float32(seismic_words)
                label_values = trace_matrix(
                    label_raw, crossline_count, samples, label_trace_size, "i1"
                )
                if int(label_values.min()) < 0 or int(label_values.max()) > 5:
                    raise ValueError(f"inline {inline_number} 的标签超出 0–5")
                if not np.all(np.isfinite(seismic_values)):
                    raise ValueError(f"inline {inline_number} 的振幅包含 NaN 或 Inf")

                for split_name, mask in masks.items():
                    selected_seismic = seismic_values[mask]
                    selected_labels = label_values[mask]
                    arrays[(split_name, "seismic")][inline_index] = selected_seismic
                    arrays[(split_name, "labels")][inline_index] = selected_labels
                    class_counts[split_name] += np.bincount(
                        selected_labels.reshape(-1), minlength=6
                    )[:6]
                    if split_name == "train":
                        values64 = selected_seismic.astype(np.float64, copy=False)
                        train_sum += float(values64.sum())
                        train_sum_square += float(np.square(values64).sum())
                        train_count += values64.size
                        train_min = min(train_min, float(values64.min()))
                        train_max = max(train_max, float(values64.max()))

                if (inline_index + 1) % 25 == 0 or inline_index + 1 == len(inline_values):
                    print(
                        f"已处理 inline {inline_index + 1}/{len(inline_values)}"
                        f"（原始编号 {inline_number}）",
                        flush=True,
                    )

        for array in arrays.values():
            array.flush()
        # Windows 不允许在最后一个 memmap 仍被循环变量引用时重命名文件。
        del array
        arrays.clear()
        for temporary_path, final_path in paths.values():
            os.replace(temporary_path, final_path)

        train_mean = train_sum / train_count
        train_variance = max(train_sum_square / train_count - train_mean**2, 0.0)
        metadata = {
            "layout": "[inline, crossline, sample]",
            "source": {
                "seismic": seismic_path.name,
                "labels": label_path.name,
                "inline_range": [int(inline_values[0]), int(inline_values[-1])],
                "crossline_range": [int(crossline_values[0]), int(crossline_values[-1])],
                "samples_per_trace": int(samples),
                "sample_interval_us": int(seismic_header["sample_interval_us"]),
                "shape": [len(inline_values), len(crossline_values), int(samples)],
            },
            "splits": {},
            "excluded_buffer_ranges": [list(item) for item in BUFFER_RANGES],
            "normalization_from_train": {
                "mean": train_mean,
                "std": train_variance**0.5,
                "min": train_min,
                "max": train_max,
                "note": "输出保留原始振幅；训练时用本统计量标准化所有集合。",
            },
        }
        for split_name, (start, end) in SPLIT_RANGES.items():
            counts = class_counts[split_name]
            total = int(counts.sum())
            label_array = np.load(
                output_dir / f"{split_name}_labels.npy", mmap_mode="r"
            )
            metadata["splits"][split_name] = {
                "crossline_range": [start, end],
                "shape": list(label_array.shape),
                "class_counts": counts.tolist(),
                "class_percent": [float(value * 100.0 / total) for value in counts],
            }
            del label_array

        with (output_dir / "split_metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"划分完成，输出目录：{output_dir}", flush=True)
    except Exception:
        arrays.clear()
        for temporary_path, _ in paths.values():
            if temporary_path.exists():
                temporary_path.unlink()
        raise


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = (args.output_dir or data_dir / "splits").resolve()
    split_dataset(data_dir, output_dir)


if __name__ == "__main__":
    main()
