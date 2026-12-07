"""Đánh giá mô hình, vẽ Confusion Matrix, Learning Curves và biểu đồ so sánh hiệu năng."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import CLASS_METADATA, MODEL_COLORS, REPORTS_DIR


def _apply_blue_theme() -> None:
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


def compute_classification_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    inference_ms_per_image: float,
    external_accuracy: float | None = None,
) -> dict:
    """Tính đầy đủ bộ chỉ số Accuracy, Precision, Recall, F1 (macro & weighted) và Confusion Matrix."""
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    return {
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "inference_ms_per_image": round(float(inference_ms_per_image), 3),
        "external_test_accuracy": round(float(external_accuracy), 4) if external_accuracy is not None else None,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def plot_cnn_learning_curves(
    mobilenet_history: dict,
    finetune_start_epoch: int,
    custom_history: dict,
) -> None:
    """Vẽ biểu đồ Loss và Accuracy qua từng epoch cho MobileNetV2 và Custom CNN."""
    _apply_blue_theme()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    panels = [
        (axes[0, 0], axes[0, 1], mobilenet_history, "CNN Transfer Learning (MobileNetV2)", finetune_start_epoch),
        (axes[1, 0], axes[1, 1], custom_history, "Custom CNN (Tự xây dựng)", None),
    ]

    for ax_acc, ax_loss, hist, title, split_ep in panels:
        epochs = list(range(1, len(hist.get("accuracy", [])) + 1))
        ax_acc.plot(epochs, hist.get("accuracy", []), label="Train Accuracy", color="#0F4C81", linewidth=2.2)
        ax_acc.plot(epochs, hist.get("val_accuracy", []), label="Val Accuracy", color="#2B8CBE", linewidth=2.2, linestyle="--")
        if split_ep and 1 <= split_ep < len(epochs):
            ax_acc.axvline(split_ep + 0.5, color="#5C7D99", linestyle=":", linewidth=1.4, label="Bắt đầu Fine-tune")
        ax_acc.set_title(f"{title} — Accuracy", fontsize=11.5, fontweight="bold")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0.0, 1.03)
        ax_acc.legend(frameon=True, facecolor="white", edgecolor="#D4E6F5")

        ax_loss.plot(epochs, hist.get("loss", []), label="Train Loss", color="#0F4C81", linewidth=2.2)
        ax_loss.plot(epochs, hist.get("val_loss", []), label="Val Loss", color="#2B8CBE", linewidth=2.2, linestyle="--")
        if split_ep and 1 <= split_ep < len(epochs):
            ax_loss.axvline(split_ep + 0.5, color="#5C7D99", linestyle=":", linewidth=1.4, label="Bắt đầu Fine-tune")
        ax_loss.set_title(f"{title} — Loss", fontsize=11.5, fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Cross-Entropy Loss")
        ax_loss.legend(frameon=True, facecolor="white", edgecolor="#D4E6F5")

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cnn_training_curves.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results: list[dict], class_names: list[str]) -> None:
    """Vẽ lưới Confusion Matrix cho tất cả mô hình trên tập Test."""
    _apply_blue_theme()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    short_labels = [f"{CLASS_METADATA[c]['vi']}\n({c})" for c in class_names]
    n_models = len(results)
    ncols = 2
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 5.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, res in enumerate(results):
        ax = axes_flat[idx]
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_labels,
            yticklabels=short_labels,
            linewidths=0.8,
            linecolor="#FFFFFF",
            ax=ax,
        )
        ax.set_title(
            f"{res['model_name']} | Accuracy: {res['accuracy']*100:.2f}% | F1-macro: {res['f1_macro']*100:.2f}%",
            fontsize=11.2,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thực tế")

    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Ma trận nhầm lẫn (Confusion Matrix) trên tập Test", fontsize=14, fontweight="bold", color="#0F4C81", y=1.01)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: list[dict]) -> None:
    """Vẽ biểu đồ cột so sánh hiệu năng và tốc độ suy luận giữa CNN, SVM, KNN."""
    _apply_blue_theme()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_names = [r["model_name"] for r in results]
    metrics_map = {
        "Accuracy": [r["accuracy"] * 100 for r in results],
        "Precision (Macro)": [r["precision_macro"] * 100 for r in results],
        "Recall (Macro)": [r["recall_macro"] * 100 for r in results],
        "F1-score (Macro)": [r["f1_macro"] * 100 for r in results],
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.65, 1.0]})

    x = np.arange(len(model_names))
    width = 0.19
    bar_colors = ["#0F4C81", "#1B6CA8", "#3891C8", "#74BCE5"]
    for idx, (metric_label, values) in enumerate(metrics_map.items()):
        offset = (idx - 1.5) * width
        bars = axes[0].bar(x + offset, values, width=width, label=metric_label, color=bar_colors[idx], edgecolor="white")
        for bar, val in zip(bars, values):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.4,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=7.8,
                fontweight="bold",
                color="#0F4C81",
            )

    axes[0].set_xticks(x, model_names, fontsize=9.5)
    axes[0].set_ylim(0, 120)
    axes[0].set_ylabel("Phần trăm (%)")
    axes[0].set_title("So sánh chỉ số phân loại trên tập Test", fontsize=12.5, fontweight="bold", pad=12)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#D4E6F5", ncol=2, fontsize=8.5)

    latencies = [r["inference_ms_per_image"] for r in results]
    lat_colors = [MODEL_COLORS.get(name, "#1B6CA8") for name in model_names]
    hbars = axes[1].barh(model_names[::-1], latencies[::-1], color=lat_colors[::-1], height=0.52, edgecolor="#0F4C81")
    axes[1].set_title("Thời gian suy luận trung bình (ms / ảnh)", fontsize=12.5, fontweight="bold", pad=12)
    axes[1].set_xlabel("Milliseconds (ms) - thấp hơn là nhanh hơn")
    max_lat = max(latencies) if latencies else 1.0
    axes[1].set_xlim(0, max_lat * 1.28)
    for bar, lat in zip(hbars, latencies[::-1]):
        axes[1].text(
            bar.get_width() + max_lat * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{lat:.2f} ms",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#0F4C81",
        )

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_evaluation_artifacts(
    results: list[dict],
    training_metadata: dict,
    class_names: list[str],
) -> dict:
    """Lưu bảng kết quả JSON và báo cáo văn bản cho thuyết trình / đồ án."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrices(results, class_names)
    plot_model_comparison(results)

    analysis_notes = {
        "CNN (MobileNetV2)": {
            "pros": "Học trực tiếp đặc trưng không gian sâu đa tầng nhờ pre-trained ImageNet và tinh chỉnh theo miền thời tiết; độ chính xác cao nhất và bền vững với thay đổi góc chụp, bố cục.",
            "cons": "Kích thước mô hình lớn hơn SVM/KNN và cần nhiều tài nguyên tính toán hơn khi huấn luyện.",
        },
        "Custom CNN": {
            "pros": "Kiến trúc tự xây dựng gọn nhẹ, dễ giải thích từng lớp Conv2D, BatchNorm, MaxPooling và GlobalAveragePooling; không phụ thuộc trọng số bên ngoài.",
            "cons": "Với bộ dữ liệu kích thước vừa (~1.500 ảnh), khó đạt độ khái quát cao bằng Transfer Learning do phải học mọi bộ lọc từ đầu.",
        },
        "SVM": {
            "pros": "Tìm siêu phẳng biên tối ưu rất hiệu quả trong không gian đặc trưng HSV + Texture + HOG sau chuẩn hóa StandardScaler và PCA; suy luận nhanh, ổn định.",
            "cons": "Phụ thuộc mạnh vào chất lượng đặc trưng thủ công (handcrafted features); dễ nhầm các cảnh có phân bố màu tương đồng như nhiều mây và sương mù.",
        },
        "KNN": {
            "pros": "Đơn giản, trực quan, không cần quá trình tối ưu tham số phức tạp; dễ giải thích dựa trên láng giềng gần nhất trong không gian PCA.",
            "cons": "Nhạy cảm với nhiễu và độ phân tán trong không gian đặc trưng; chi phí tính khoảng cách tăng theo số lượng mẫu huấn luyện.",
        },
    }

    payload = {
        "classes": class_names,
        "training_metadata": training_metadata,
        "models": results,
        "qualitative_analysis": analysis_notes,
    }
    (REPORTS_DIR / "evaluation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = ["=== BÁO CÁO ĐÁNH GIÁ MÔ HÌNH PHÂN LOẠI THỜI TIẾT ===\n"]
    for item in results:
        lines.append(f"--- {item['model_name']} ---")
        lines.append(
            f"Accuracy: {item['accuracy']*100:.2f}% | "
            f"Macro F1: {item['f1_macro']*100:.2f}% | "
            f"Weighted F1: {item['f1_weighted']*100:.2f}% | "
            f"Latency: {item['inference_ms_per_image']:.2f} ms/ảnh"
        )
        if item.get("external_test_accuracy") is not None:
            lines.append(f"External Unseen Test (alien_test): {item['external_test_accuracy']*100:.2f}%")
        lines.append(item["classification_report_text"])
        lines.append("")

    (REPORTS_DIR / "classification_reports.txt").write_text("\n".join(lines), encoding="utf-8")
    return payload
