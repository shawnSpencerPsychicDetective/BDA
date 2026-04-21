import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Big Data Analytics Project",
    layout="wide"
)

APP_DIR = Path(__file__).resolve().parent

if (APP_DIR / "ovarian_bda").exists():
    BASE_DIR = APP_DIR / "ovarian_bda"
elif (APP_DIR / "processed").exists() and (APP_DIR / "raw").exists():
    BASE_DIR = APP_DIR
else:
    BASE_DIR = APP_DIR / "ovarian_bda"

RAW_DIR = BASE_DIR / "raw"
PROCESSED_DIR = BASE_DIR / "processed"
PARQUET_DIR = BASE_DIR / "parquet"

CLASS_CSV = BASE_DIR / "class_distribution.csv"
SPLIT_CSV = BASE_DIR / "split_distribution.csv"
VARIANT_CSV = BASE_DIR / "variant_distribution.csv"
METRICS_CSV = BASE_DIR / "pipeline_metrics.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def path_exists(path):
    return Path(path).exists()


@st.cache_data(show_spinner=False)
def load_csv(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def build_local_index(processed_dir_str):
    processed_dir = Path(processed_dir_str)
    rows = []

    if not processed_dir.exists():
        return pd.DataFrame(rows)

    for image_path in processed_dir.rglob("*"):
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            relative = image_path.relative_to(processed_dir)
        except Exception:
            continue

        parts = relative.parts
        if len(parts) < 4:
            continue

        mode = parts[0]
        split = parts[1]
        label = parts[2]
        variant = image_path.stem.rsplit("_", 1)[-1]

        rows.append(
            {
                "image_path": str(image_path),
                "mode": mode,
                "split": split,
                "label": label,
                "variant": variant,
                "file_size_kb": round(image_path.stat().st_size / 1024, 2),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    return df


@st.cache_data(show_spinner=False)
def load_pipeline_metrics():
    df = load_csv(METRICS_CSV)
    if df.empty:
        return {
            "raw_images": 0,
            "processed_images": 0,
            "labels": 0,
            "processing_seconds": 0,
        }

    row = df.iloc[0].to_dict()
    return {
        "raw_images": int(row.get("raw_images", 0)),
        "processed_images": int(row.get("processed_images", 0)),
        "labels": int(row.get("labels", 0)),
        "processing_seconds": float(row.get("processing_seconds", 0)),
    }


def plot_bar(df, x_col, y_col, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(df[x_col].astype(str), df[y_col])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=35, ha="right")
    st.pyplot(fig, clear_figure=True)


def show_image_grid(image_paths, captions, columns=4):
    if not image_paths:
        st.info("No images found for the selected filters.")
        return

    for start in range(0, len(image_paths), columns):
        row_paths = image_paths[start:start + columns]
        row_caps = captions[start:start + columns]
        cols = st.columns(len(row_paths))
        for col, img_path, cap in zip(cols, row_paths, row_caps):
            try:
                img = Image.open(img_path)
                col.image(img, caption=cap, use_container_width=True)
            except Exception:
                col.warning(f"Could not open:\n{img_path}")


st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Dataset Explorer",
        "Pipeline Metrics",
        "DL Insights"
    ]
)

st.title("Big Data Analytics Project")
st.caption(f"By Ameesh (U23AI009), Bhavya (U23AI008), and Vanishka (U23AI002)")

class_df = load_csv(CLASS_CSV)
split_df = load_csv(SPLIT_CSV)
variant_df = load_csv(VARIANT_CSV)
metrics = load_pipeline_metrics()
local_index = build_local_index(str(PROCESSED_DIR))

raw_dir_ok = RAW_DIR.exists()
processed_dir_ok = PROCESSED_DIR.exists()
parquet_dir_ok = PARQUET_DIR.exists()

if page == "Overview":
    st.header("Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw images", metrics["raw_images"])
    c2.metric("Processed images", metrics["processed_images"])
    c3.metric("Classes", metrics["labels"])
    c4.metric("Processing time (s)", metrics["processing_seconds"])

    left, right = st.columns(2)

    with left:
        st.subheader("Class Distribution")
        if class_df.empty:
            st.info("class_distribution.csv not found.")
        else:
            plot_bar(class_df, "label", "count", "Class Distribution", "Class", "Count")

    with right:
        st.subheader("Train / Val / Test Split")
        if split_df.empty:
            st.info("split_distribution.csv not found.")
        else:
            plot_bar(split_df, "split", "count", "Split Distribution", "Split", "Count")

    st.subheader("Augmentation / Variant Distribution")
    if variant_df.empty:
        st.info("variant_distribution.csv not found.")
    else:
        plot_bar(variant_df, "variant", "count", "Variant Distribution", "Variant", "Count")

    st.subheader("Storage Check")
    s1, s2, s3 = st.columns(3)
    s1.metric("raw/ exists", "Yes" if raw_dir_ok else "No")
    s2.metric("processed/ exists", "Yes" if processed_dir_ok else "No")
    s3.metric("parquet/ exists", "Yes" if parquet_dir_ok else "No")

    st.subheader("Pipeline Snapshot")
    st.code(
        f"""
BASE_DIR = {BASE_DIR}
RAW_DIR = {RAW_DIR}
PROCESSED_DIR = {PROCESSED_DIR}
PARQUET_DIR = {PARQUET_DIR}
"""
    )

elif page == "Dataset Explorer":
    st.header("Dataset Explorer")

    if local_index.empty:
        st.warning("No image index found. Make sure the processed folder exists and contains images.")
    else:
        mode_options = ["all"] + sorted(local_index["mode"].dropna().unique().tolist())
        split_options = ["all"] + sorted(local_index["split"].dropna().unique().tolist())
        label_options = ["all"] + sorted(local_index["label"].dropna().unique().tolist())
        variant_options = ["all"] + sorted(local_index["variant"].dropna().unique().tolist())

        f1, f2, f3, f4 = st.columns(4)
        mode_choice = f1.selectbox("Mode", mode_options)
        split_choice = f2.selectbox("Split", split_options)
        label_choice = f3.selectbox("Class", label_options)
        variant_choice = f4.selectbox("Variant", variant_options)

        sample_count = st.slider("Number of samples", 1, 20, 8)

        filtered = local_index.copy()

        if mode_choice != "all":
            filtered = filtered[filtered["mode"] == mode_choice]
        if split_choice != "all":
            filtered = filtered[filtered["split"] == split_choice]
        if label_choice != "all":
            filtered = filtered[filtered["label"] == label_choice]
        if variant_choice != "all":
            filtered = filtered[filtered["variant"] == variant_choice]

        st.write(f"Matches found: **{len(filtered)}**")

        if filtered.empty:
            st.info("No images match those filters.")
        else:
            preview = filtered.sample(n=min(sample_count, len(filtered)), random_state=42)
            image_paths = preview["image_path"].tolist()
            captions = [
                f'{row.label} | {row.split} | {row.mode} | {row.variant}'
                for row in preview.itertuples(index=False)
            ]
            show_image_grid(image_paths, captions, columns=4)

            with st.expander("Show selected rows"):
                st.dataframe(preview.reset_index(drop=True), use_container_width=True)

elif page == "Pipeline Metrics":
    st.header("Pipeline Metrics")
    
    st.subheader("Pipeline Architecture")

    st.markdown("""RAW DATA SOURCE\n

Kaggle Ovarian Ultrasound Dataset
(~6000 images across 5 classes)

\n____________\n

DATA INGESTION (SPARK)\n

Load image paths into Spark DataFrame
Extract labels from directory structure
Assign train / val / test splits
Repartition dataset into parallel chunks

\n____________\n

DISTRIBUTED PROCESSING (SPARK mapPartitions)\n

Each partition processes a subset of images:

For each image:

Load image (PIL)
Resize → 224×224
Normalize format (RGB)

Data Augmentation:

Rotation (+10°, -10°)
Brightness adjustment
Contrast enhancement

Output:

1 original + 4 augmented images

\n____________\n

METADATA EXTRACTION

For each generated image:

label (class)
split (train/val/test)
variant (real / augmentation type)
file size
dimensions

\n____________\n

STORAGE LAYER

Structured Image Storage:
processed/
├── real / augmented
├── train / val / test
└── class folders
Columnar Storage:
Parquet dataset (Spark)
Enables fast aggregation & queries

\n____________\n

ANALYTICS LAYER


Spark SQL aggregations:
class distribution
split distribution
augmentation distribution
Export summaries → CSV

\n____________\n
 """)
    

    st.caption("Pipeline leverages Spark’s distributed processing model and columnar storage for scalable analytics.")
    
    st.subheader("Pipeline Implementation")

    st.markdown(
        "[Open Processing Notebook](https://colab.research.google.com/drive/1_Dhrr10NURc0FOzbYiz1W8apiTqm15ng?usp=sharing)"
    )

    if metrics["processed_images"] == 0 and metrics["raw_images"] == 0:
        st.warning("pipeline_metrics.csv not found or empty.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Raw images", metrics["raw_images"])
        m2.metric("Processed images", metrics["processed_images"])
        m3.metric("Classes", metrics["labels"])
        m4.metric("Processing time (s)", metrics["processing_seconds"])

    st.subheader("Directory Summary")
    if processed_dir_ok:
        total_local_images = len(list(PROCESSED_DIR.rglob("*.jpg"))) + len(list(PROCESSED_DIR.rglob("*.png")))
        st.write(f"Images found in processed/: **{total_local_images}**")
        st.write(f"Local index rows: **{len(local_index)}**")
    else:
        st.info("processed/ folder not found.")

    st.subheader("CSV Files")
    files = [
        ("class_distribution.csv", CLASS_CSV),
        ("split_distribution.csv", SPLIT_CSV),
        ("variant_distribution.csv", VARIANT_CSV),
        ("pipeline_metrics.csv", METRICS_CSV),
    ]

    for name, path in files:
        st.write(f"**{name}** — {'found' if Path(path).exists() else 'missing'}")

    st.subheader("Preview of Local Index")
    if local_index.empty:
        st.info("No local index available.")
    else:
        st.dataframe(local_index.head(20), use_container_width=True)

    st.subheader("Folder Layout")
    st.code(
        """
ovarian_bda/
├── raw/
├── processed/
│   ├── real/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── augmented/
│       ├── train/
│       ├── val/
│       └── test/
├── parquet/
├── class_distribution.csv
├── split_distribution.csv
├── variant_distribution.csv
└── pipeline_metrics.csv
"""
    )

elif page == "DL Insights":
    st.header("DL Insights")

    optional_dirs = [
        BASE_DIR / "dl_results",
        BASE_DIR / "dl_outputs",
        BASE_DIR / "xai_results",
        BASE_DIR / "xai_outputs",
    ]

    found_dir = None
    for candidate in optional_dirs:
        if candidate.exists():
            found_dir = candidate
            break

    if found_dir is None:
        st.warning("No DL results folder found yet.")
        st.write("Drop your saved plots, confusion matrices, or explainability images into one of these folders:")
        for candidate in optional_dirs:
            st.code(str(candidate))
    else:

        image_files = []
        for ext in IMAGE_EXTENSIONS:
            image_files.extend(sorted(found_dir.rglob(f"*{ext}")))

        csv_files = sorted(found_dir.rglob("*.csv"))

        if csv_files:
            st.subheader("Metrics Tables")
            for csv_path in csv_files:
                st.write(f"**{csv_path.name}**")
                try:
                    st.dataframe(pd.read_csv(csv_path), use_container_width=True)
                except Exception:
                    st.warning(f"Could not read {csv_path.name}")

        if image_files:
            st.subheader("Saved DL / XAI Images")
            image_paths = [str(p) for p in image_files[:12]]
            captions = [p.name for p in image_files[:12]]
            show_image_grid(image_paths, captions, columns=3)
        else:
            st.info("No images found in the results folder.")
    
    st.subheader("Deep Learning Implementation")

    st.markdown(
        "[Open DL Notebook](https://colab.research.google.com/drive/1ovJv6tb0gahNFFZEbvshSG0Lsltv2Do2?usp=sharing)"
    )

    st.caption("This notebook contains model training, evaluation, and XAI implementation.")

    st.subheader("Model Comparison Table")

    model_data = pd.DataFrame({
        "Model": [
            "EfficientNet-B4 (Baseline)",
            "EfficientNet-B4 + CBAM",
            "MobileNetV3 Large",
            "ViT-B/16",
            "Swin Transformer",
            "MaxViT Hybrid",
            "BiomedCLIP (Zero-Shot)"
        ],
        "Architecture Type": [
            "CNN",
            "CNN + Attention",
            "Lightweight CNN",
            "Transformer",
            "Transformer",
            "Hybrid (CNN + Transformer)",
            "Vision-Language Model"
        ],
        "Test Accuracy (%)": [
            93.80,
            94.67,
            98.74,
            97.38,
            96.80,
            96.71,
            32.95
        ],
        "Notes": [
            "Baseline CNN",
            "Attention-enhanced CNN",
            "Best performing lightweight model",
            "Vision Transformer baseline",
            "Strong transformer performance",
            "Hybrid high performance",
            "Zero-shot, no training"
        ]
    })

    model_data_sorted = model_data.sort_values(by="Test Accuracy (%)", ascending=False)

    st.dataframe(model_data_sorted, use_container_width=True)
    
    st.subheader("Explainable AI (XAI) Methods")

    xai_data = pd.DataFrame({
        "XAI Method": [
            "Grad-CAM",
            "Eigen-CAM",
            "Score-CAM",
            "LIME"
        ],
        "Type": [
            "Gradient-based",
            "Activation-based (PCA)",
            "Activation-based",
            "Perturbation-based"
        ],
        "How It Works": [
            "Uses gradients from the final convolutional layer to highlight important regions influencing the model’s prediction.",
            "Applies Principal Component Analysis (PCA) on activation maps to generate class-independent saliency maps without using gradients.",
            "Uses forward activations to compute importance scores, avoiding gradients and producing more stable and less noisy visualizations.",
            "Perturbs regions of the image and observes how predictions change to build a locally interpretable explanation of the model."
        ]
    })

    # 🔹 Compact table (clean view)
    st.dataframe(
        xai_data[["XAI Method", "Type"]],
        use_container_width=True
    )

    st.markdown("---")

    # 🔹 Detailed explanations (readable)
    st.subheader("Method Descriptions")

    for _, row in xai_data.iterrows():
        st.markdown(f"### {row['XAI Method']}")
        st.write(f"**Type:** {row['Type']}")
        st.write(row["How It Works"])
        st.markdown("---")

    # 🔹 Optional insight line
    st.caption(
        "Gradient-based and activation-based XAI methods provide complementary insights into model behavior, while perturbation-based methods offer model-agnostic explanations."
    )

st.sidebar.markdown("---")