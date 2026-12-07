"""Phân tích dữ liệu khám phá (EDA) và sinh biểu đồ trực quan theo tông Xanh - Trắng."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import BLUE_PALETTE, CLASS_METADATA, REPORTS_DIR, ROOT_DIR
from src.dataset import read_bgr_image


def _apply_chart_theme() -> None:
    """Thiết lập phong cách biểu đồ nền trắng, chữ xanh đậm rõ nét."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FBFF",
            "axes.edgecolor": "#C9DFEF",
            "axes.labelcolor": "#12365A",
            "text.color": "#12365A",
            "xtick.color": "#284B6B",
            "ytick.color": "#284B6B",
            "grid.color": "#E2EFF8",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
        }
    )


def run_eda(df: pd.DataFrame, prep_summary: dict) -> dict:
    """Thực hiện EDA toàn diện, lưu biểu đồ và báo cáo JSON vào reports/."""
    _apply_chart_theme()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    class_order = sorted(df["label"].unique())
    class_counts = df["label"].value_counts().reindex(class_order)
    split_counts = (
        df.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(class_order)
    )

    max_count = int(class_counts.max())
    min_count = int(class_counts.min())
    imbalance_ratio = round(max_count / max(min_count, 1), 2)

    # 1. Biểu đồ phân bố số lượng ảnh theo lớp & theo tập Train/Val/Test
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    display_labels = [
        f"{'Bình minh' if c == 'sunrise' else CLASS_METADATA[c]['vi']}\n({c})"
        for c in class_order
    ]
    bars = axes[0].bar(display_labels, class_counts.values, color=BLUE_PALETTE[: len(class_order)], edgecolor="#0F4C81", linewidth=0.8)
    axes[0].set_title("Phân bố số lượng ảnh theo lớp thời tiết", fontsize=12.5, fontweight="bold", pad=12)
    axes[0].set_ylabel("Số lượng ảnh")
    axes[0].set_ylim(0, max_count * 1.18)
    axes[0].tick_params(axis="x", labelsize=9.2)
    for bar, count in zip(bars, class_counts.values):
        pct = count / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_count * 0.02,
            f"{int(count)}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F4C81",
        )

    split_cols = [c for c in ["train", "val", "test"] if c in split_counts.columns]
    split_colors = {"train": "#0F4C81", "val": "#2B8CBE", "test": "#7CC0E8"}
    bottom = np.zeros(len(class_order))
    x_pos = np.arange(len(class_order))
    for col in split_cols:
        vals = split_counts[col].values
        axes[1].bar(
            x_pos,
            vals,
            bottom=bottom,
            label=col.upper(),
            color=split_colors[col],
            edgecolor="white",
            linewidth=0.7,
        )
        bottom += vals
    axes[1].set_xticks(x_pos, display_labels, fontsize=9.2)
    axes[1].set_ylim(0, max_count * 1.22)
    axes[1].set_title("Phân chia Stratified Train / Val / Test", fontsize=12.5, fontweight="bold", pad=12)
    axes[1].set_ylabel("Số lượng ảnh")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#D4E6F5", ncol=3, loc="upper left")

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_class_distribution.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 2. Biểu đồ phân bố kích thước (Width / Height) và định dạng tệp
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for idx, label in enumerate(class_order):
        sub = df[df["label"] == label]
        axes[0].scatter(
            sub["width"],
            sub["height"],
            s=22,
            alpha=0.62,
            color=BLUE_PALETTE[idx % len(BLUE_PALETTE)],
            label=f"{CLASS_METADATA[label]['vi']} ({label})",
        )
    axes[0].set_title("Phân bố độ phân giải ảnh (Width x Height)", fontsize=12.5, fontweight="bold", pad=12)
    axes[0].set_xlabel("Chiều rộng (px)")
    axes[0].set_ylabel("Chiều cao (px)")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#D4E6F5", fontsize=8.5)

    ext_counts = df["extension"].value_counts()
    axes[1].barh(
        ext_counts.index.str.upper(),
        ext_counts.values,
        color="#1B6CA8",
        edgecolor="#0F4C81",
        height=0.52,
    )
    axes[1].set_title("Thống kê định dạng tệp ảnh", fontsize=12.5, fontweight="bold", pad=12)
    axes[1].set_xlabel("Số lượng tệp")
    for idx, val in enumerate(ext_counts.values):
        axes[1].text(val + max(ext_counts.values) * 0.02, idx, f"{int(val)}", va="center", fontweight="bold", color="#0F4C81")

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_image_dimensions.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 3. Lưới ảnh mẫu cho từng loại thời tiết (5 lớp x 4 ảnh)
    n_cols = 4
    n_rows = len(class_order)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12.5, 2.75 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, label in enumerate(class_order):
        sample_rows = df[df["label"] == label].sample(n=min(n_cols, int(class_counts[label])), random_state=42)
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#C9DFEF")
                spine.set_linewidth(1.0)
            if c_idx < len(sample_rows):
                row = sample_rows.iloc[c_idx]
                bgr = read_bgr_image(ROOT_DIR / row["filepath"])
                if bgr is not None:
                    rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB)
                    ax.imshow(rgb)
                if c_idx == 0:
                    ax.set_ylabel(
                        f"{CLASS_METADATA[label]['vi']}\n({label})",
                        fontsize=10.5,
                        fontweight="bold",
                        color="#0F4C81",
                        rotation=0,
                        labelpad=58,
                        va="center",
                    )
                ax.set_title(f"{row['width']}x{row['height']}px", fontsize=8.5, color="#466885")
            else:
                ax.axis("off")

    fig.suptitle("Lưới ảnh mẫu các lớp thời tiết trong bộ dữ liệu", fontsize=14, fontweight="bold", color="#0F4C81", y=1.01)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_sample_grid.png", dpi=165, bbox_inches="tight")
    plt.close(fig)

    eda_summary = {
        **prep_summary,
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "num_classes": int(len(class_order)),
        "classes": class_order,
        "class_counts": {k: int(v) for k, v in class_counts.items()},
        "split_by_class": split_counts.to_dict(orient="index"),
        "imbalance_ratio_max_min": imbalance_ratio,
        "extensions": {str(k): int(v) for k, v in ext_counts.items()},
        "color_modes": {str(k): int(v) for k, v in df["color_mode"].value_counts().items()},
        "width_stats": {
            "min": int(df["width"].min()),
            "median": float(df["width"].median()),
            "mean": round(float(df["width"].mean()), 1),
            "max": int(df["width"].max()),
        },
        "height_stats": {
            "min": int(df["height"].min()),
            "median": float(df["height"].median()),
            "mean": round(float(df["height"].mean()), 1),
            "max": int(df["height"].max()),
        },
    }

    (REPORTS_DIR / "eda_summary.json").write_text(
        json.dumps(eda_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return eda_summary
