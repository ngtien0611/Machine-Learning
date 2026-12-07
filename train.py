"""Script huấn luyện toàn diện cho đồ án Phân loại thời tiết đa lớp (CNN, Custom CNN, SVM, KNN)."""

from __future__ import annotations

import json
import os
import random
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from tensorflow import keras

from src.config import (
    CLASS_METADATA,
    CNN_CUSTOM_PATH,
    CNN_MOBILENET_PATH,
    EXTERNAL_TEST_CSV_PATH,
    FEATURE_PIPELINE_PATH,
    IMAGE_SIZE,
    KNN_MODEL_PATH,
    LABELS_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    ROOT_DIR,
    SVM_MODEL_PATH,
)
from src.dataset import prepare_dataset_manifest, read_bgr_image
from src.eda import run_eda
from src.evaluation import (
    compute_classification_metrics,
    plot_cnn_learning_curves,
    save_evaluation_artifacts,
)
from src.features import ClassicalFeaturePipeline, extract_feature_matrix, extract_handcrafted_features
from src.models_cnn import (
    build_custom_cnn,
    build_mobilenetv2_cnn,
    load_image_tensor_batch,
    make_tf_dataset,
    merge_histories,
)


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _measure_cnn_latency_ms(model: keras.Model, x_test: np.ndarray, n_samples: int = 15) -> float:
    """Đo thời gian suy luận trung bình cho 1 ảnh (ms) qua đồ thị tf.function đã làm nóng."""
    sample_count = min(n_samples, len(x_test))
    infer_fn = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    _ = infer_fn(tf.constant(x_test[:1]))
    t0 = time.perf_counter()
    for idx in range(sample_count):
        _ = infer_fn(tf.constant(x_test[idx : idx + 1]))
    return (time.perf_counter() - t0) * 1000.0 / max(sample_count, 1)


def _measure_classical_latency_ms(
    model,
    feature_pipeline: ClassicalFeaturePipeline,
    test_filepaths: list[str],
    n_samples: int = 30,
) -> float:
    """Đo thời gian suy luận đầy đủ cho 1 ảnh (trích xuất đặc trưng OpenCV + PCA + predict_proba)."""
    sample_count = min(n_samples, len(test_filepaths))
    images = [read_bgr_image(str(ROOT_DIR / p)) for p in test_filepaths[:sample_count]]
    t0 = time.perf_counter()
    for bgr in images:
        raw_feat = extract_handcrafted_features(bgr).reshape(1, -1)
        x_pca = feature_pipeline.transform(raw_feat)
        _ = model.predict_proba(x_pca)
    return (time.perf_counter() - t0) * 1000.0 / max(sample_count, 1)


def main() -> None:
    set_global_seeds(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("GIAI ĐOẠN 1: TẢI DỮ LIỆU, KIỂM TRA CHẤT LƯỢNG & EDA")
    print("=" * 72)
    df, prep_summary = prepare_dataset_manifest(force_rebuild=True)
    eda_summary = run_eda(df, prep_summary)
    print(f"Tổng ảnh hợp lệ sau lọc: {eda_summary['total_valid_images']} | Số lớp: {eda_summary['num_classes']}")
    print(f"Ảnh lỗi: {len(eda_summary['corrupted_images'])} | Ảnh trùng lặp loại bỏ: {eda_summary['duplicate_images_removed']}")
    print(f"Phân bố tập chia: {eda_summary['split_counts']}")

    print("\n" + "=" * 72)
    print("GIAI ĐOẠN 2: TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG")
    print("=" * 72)
    label_encoder = LabelEncoder()
    df["label_id"] = label_encoder.fit_transform(df["label"])
    class_names = label_encoder.classes_.tolist()

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    y_train = train_df["label_id"].to_numpy()
    y_val = val_df["label_id"].to_numpy()
    y_test = test_df["label_id"].to_numpy()

    # Tải ảnh tensor RGB (224x224) cho các mô hình CNN
    print("Đang nạp tensor ảnh RGB 224x224 cho CNN...")
    x_train_img = load_image_tensor_batch(train_df["filepath"].tolist())
    x_val_img = load_image_tensor_batch(val_df["filepath"].tolist())
    x_test_img = load_image_tensor_batch(test_df["filepath"].tolist())

    # Tải thêm tập External Test (alien_test) nếu có
    ext_df = pd.read_csv(EXTERNAL_TEST_CSV_PATH) if EXTERNAL_TEST_CSV_PATH.exists() else pd.DataFrame()
    has_ext = not ext_df.empty
    if has_ext:
        y_ext = label_encoder.transform(ext_df["label"])
        x_ext_img = load_image_tensor_batch(ext_df["filepath"].tolist())
    else:
        y_ext, x_ext_img = None, None

    # Trích xuất đặc trưng OpenCV + NumPy cho SVM và KNN
    print("Đang trích xuất đặc trưng OpenCV (HSV Hist + Moments + Texture/Blur + Spatial Grid + HOG)...")
    t_feat_start = time.perf_counter()
    x_train_raw = extract_feature_matrix([str(ROOT_DIR / p) for p in train_df["filepath"]], read_bgr_image)
    x_val_raw = extract_feature_matrix([str(ROOT_DIR / p) for p in val_df["filepath"]], read_bgr_image)
    x_test_raw = extract_feature_matrix([str(ROOT_DIR / p) for p in test_df["filepath"]], read_bgr_image)
    x_ext_raw = (
        extract_feature_matrix([str(ROOT_DIR / p) for p in ext_df["filepath"]], read_bgr_image)
        if has_ext
        else None
    )

    feature_pipeline, x_train_pca = ClassicalFeaturePipeline.fit_transform_train(
        x_train_raw,
        variance_threshold=0.95,
        random_state=RANDOM_SEED,
    )
    x_val_pca = feature_pipeline.transform(x_val_raw)
    x_test_pca = feature_pipeline.transform(x_test_raw)
    x_ext_pca = feature_pipeline.transform(x_ext_raw) if has_ext else None
    print(
        f"Đặc trưng thủ công: {feature_pipeline.raw_feature_dim} chiều -> PCA giữ "
        f"{feature_pipeline.explained_variance_ratio_sum*100:.2f}% phương sai còn "
        f"{feature_pipeline.pca_feature_dim} chiều ({time.perf_counter() - t_feat_start:.1f}s)"
    )

    train_ds = make_tf_dataset(x_train_img, y_train, training=True)
    val_ds = make_tf_dataset(x_val_img, y_val, training=False)

    print("\n" + "=" * 72)
    print("GIAI ĐOẠN 3A: HUẤN LUYỆN CNN TRANSFER LEARNING (MobileNetV2)")
    print("=" * 72)
    mobilenet_model, base_model = build_mobilenetv2_cnn(num_classes=len(class_names))
    phase1_callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        )
    ]
    hist_phase1 = mobilenet_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=12,
        callbacks=phase1_callbacks,
        verbose=1,
    )
    finetune_split_epoch = len(hist_phase1.history["accuracy"])

    # Giai đoạn 2: Fine-tune 35 lớp cuối (giữ nguyên BatchNormalization để tránh dao động thống kê batch)
    base_model.trainable = True
    for layer in base_model.layers[:-35]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

    mobilenet_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    phase2_callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    hist_phase2 = mobilenet_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=14,
        callbacks=phase2_callbacks,
        verbose=1,
    )
    mobilenet_history = merge_histories(hist_phase1.history, hist_phase2.history)
    mobilenet_model.save(CNN_MOBILENET_PATH)
    print(f"Đã lưu CNN MobileNetV2 tại: {CNN_MOBILENET_PATH}")

    print("\n" + "=" * 72)
    print("GIAI ĐOẠN 3B: HUẤN LUYỆN CUSTOM CNN (TỰ XÂY DỰNG)")
    print("=" * 72)
    custom_cnn = build_custom_cnn(num_classes=len(class_names))
    custom_callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
    ]
    hist_custom = custom_cnn.fit(
        train_ds,
        validation_data=val_ds,
        epochs=30,
        callbacks=custom_callbacks,
        verbose=1,
    )
    custom_cnn.save(CNN_CUSTOM_PATH)
    print(f"Đã lưu Custom CNN tại: {CNN_CUSTOM_PATH}")

    plot_cnn_learning_curves(
        mobilenet_history=mobilenet_history,
        finetune_start_epoch=finetune_split_epoch,
        custom_history=hist_custom.history,
    )

    print("\n" + "=" * 72)
    print("GIAI ĐOẠN 3C: HUẤN LUYỆN SVM & KNN (SCIKIT-LEARN)")
    print("=" * 72)
    # Tinh chỉnh SVM trên tập Validation
    svm_candidates = [
        {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        {"kernel": "rbf", "C": 3.0, "gamma": "scale"},
        {"kernel": "rbf", "C": 8.0, "gamma": "scale"},
        {"kernel": "rbf", "C": 3.0, "gamma": "auto"},
        {"kernel": "linear", "C": 1.0},
    ]
    best_svm, best_svm_cfg, best_svm_val = None, None, -1.0
    for cfg in svm_candidates:
        clf = SVC(probability=True, random_state=RANDOM_SEED, **cfg)
        clf.fit(x_train_pca, y_train)
        val_acc = float(clf.score(x_val_pca, y_val))
        print(f"SVM {cfg} -> Val Accuracy: {val_acc*100:.2f}%")
        if val_acc > best_svm_val:
            best_svm, best_svm_cfg, best_svm_val = clf, cfg, val_acc

    # Tinh chỉnh KNN trên tập Validation
    knn_candidates = [
        {"n_neighbors": k, "weights": w, "metric": m}
        for k in [3, 5, 7, 9, 11]
        for w in ["uniform", "distance"]
        for m in ["euclidean", "cosine"]
    ]
    best_knn, best_knn_cfg, best_knn_val = None, None, -1.0
    for cfg in knn_candidates:
        clf = KNeighborsClassifier(**cfg)
        clf.fit(x_train_pca, y_train)
        val_acc = float(clf.score(x_val_pca, y_val))
        if val_acc > best_knn_val:
            best_knn, best_knn_cfg, best_knn_val = clf, cfg, val_acc
    print(f"KNN tốt nhất: {best_knn_cfg} -> Val Accuracy: {best_knn_val*100:.2f}%")

    # Lưu mô hình cổ điển và metadata nhãn
    joblib.dump(best_svm, SVM_MODEL_PATH, compress=3)
    joblib.dump(best_knn, KNN_MODEL_PATH, compress=3)
    joblib.dump(feature_pipeline, FEATURE_PIPELINE_PATH, compress=3)

    labels_payload = {
        "classes": class_names,
        "class_metadata": {c: CLASS_METADATA[c] for c in class_names},
        "image_size": list(IMAGE_SIZE),
        "best_svm_config": best_svm_cfg,
        "best_knn_config": best_knn_cfg,
        "pca_components": feature_pipeline.pca_feature_dim,
        "raw_feature_dim": feature_pipeline.raw_feature_dim,
    }
    LABELS_PATH.write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("GIAI ĐOẠN 4: ĐÁNH GIÁ & SO SÁNH MÔ HÌNH TRÊN TẬP TEST")
    print("=" * 72)
    results = []

    # 1. CNN MobileNetV2
    y_pred_mob = np.argmax(mobilenet_model.predict(x_test_img, verbose=0), axis=1)
    ext_acc_mob = (
        float(np.mean(np.argmax(mobilenet_model.predict(x_ext_img, verbose=0), axis=1) == y_ext))
        if has_ext
        else None
    )
    lat_mob = _measure_cnn_latency_ms(mobilenet_model, x_test_img)
    results.append(
        compute_classification_metrics(
            "CNN (MobileNetV2)", y_test, y_pred_mob, class_names, lat_mob, ext_acc_mob
        )
    )

    # 2. Custom CNN
    y_pred_custom = np.argmax(custom_cnn.predict(x_test_img, verbose=0), axis=1)
    ext_acc_custom = (
        float(np.mean(np.argmax(custom_cnn.predict(x_ext_img, verbose=0), axis=1) == y_ext))
        if has_ext
        else None
    )
    lat_custom = _measure_cnn_latency_ms(custom_cnn, x_test_img)
    results.append(
        compute_classification_metrics(
            "Custom CNN", y_test, y_pred_custom, class_names, lat_custom, ext_acc_custom
        )
    )

    # 3. SVM
    y_pred_svm = best_svm.predict(x_test_pca)
    ext_acc_svm = float(np.mean(best_svm.predict(x_ext_pca) == y_ext)) if has_ext else None
    lat_svm = _measure_classical_latency_ms(best_svm, feature_pipeline, test_df["filepath"].tolist())
    results.append(
        compute_classification_metrics(
            "SVM", y_test, y_pred_svm, class_names, lat_svm, ext_acc_svm
        )
    )

    # 4. KNN
    y_pred_knn = best_knn.predict(x_test_pca)
    ext_acc_knn = float(np.mean(best_knn.predict(x_ext_pca) == y_ext)) if has_ext else None
    lat_knn = _measure_classical_latency_ms(best_knn, feature_pipeline, test_df["filepath"].tolist())
    results.append(
        compute_classification_metrics(
            "KNN", y_test, y_pred_knn, class_names, lat_knn, ext_acc_knn
        )
    )

    training_metadata = {
        "image_size": list(IMAGE_SIZE),
        "random_seed": RANDOM_SEED,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "external_test_samples": int(len(ext_df)) if has_ext else 0,
        "mobilenet_epochs_total": len(mobilenet_history["accuracy"]),
        "mobilenet_finetune_start_epoch": int(finetune_split_epoch),
        "custom_cnn_epochs": len(hist_custom.history["accuracy"]),
        "best_svm_config": best_svm_cfg,
        "best_svm_val_accuracy": round(best_svm_val, 4),
        "best_knn_config": best_knn_cfg,
        "best_knn_val_accuracy": round(best_knn_val, 4),
        "classical_raw_features": feature_pipeline.raw_feature_dim,
        "classical_pca_components": feature_pipeline.pca_feature_dim,
        "classical_pca_variance_retained": round(feature_pipeline.explained_variance_ratio_sum, 4),
    }

    save_evaluation_artifacts(results, training_metadata, class_names)

    print("\nTỔNG KẾT HIỆU NĂNG TRÊN TẬP TEST:")
    for item in results:
        ext_str = (
            f" | External ({len(ext_df)} ảnh): {item['external_test_accuracy']*100:.2f}%"
            if item.get("external_test_accuracy") is not None
            else ""
        )
        print(
            f"- {item['model_name']:<18} | Acc: {item['accuracy']*100:6.2f}% "
            f"| Macro-F1: {item['f1_macro']*100:6.2f}% "
            f"| Weighted-F1: {item['f1_weighted']*100:6.2f}% "
            f"| {item['inference_ms_per_image']:6.2f} ms/ảnh{ext_str}"
        )


if __name__ == "__main__":
    main()
