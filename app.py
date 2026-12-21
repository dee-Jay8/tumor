import io
import os
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

# ---------------------------------------------------------------------------
# Page & Theme Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroSeg — Brain Tumor Segmentation (U-Net)",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "unet_segmentation_final.pth"
SAMPLES_DIR = BASE_DIR / "samples"
IMG_SIZE = 256
DEVICE = "cpu"  # Streamlit Community Cloud runs on CPU

SAMPLE_IMAGES = {
    "Tumor Positive — Slice 04 (LGG FLAIR)": SAMPLES_DIR / "slice_4_mri.png",
    "Tumor Negative — Slice 01 (Empty Mask)": SAMPLES_DIR / "slice_1_mri.png",
}


# ---------------------------------------------------------------------------
# Model & Preprocessing (matches notebook Cell 24)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading U-Net (EfficientNet-B0) weights...")
def load_segmentation_model(weights_path: str):
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )
    try:
        state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    except TypeError:
        state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    return model


@st.cache_resource
def get_transform():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def predict_mask(model, image_rgb: np.ndarray, threshold: float = 0.5):
    orig_h, orig_w = image_rgb.shape[:2]
    tensor = get_transform()(image=image_rgb)["image"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    prob_resized = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    mask = (prob_resized > threshold).astype(np.uint8) * 255
    return mask, prob_resized


def make_overlay(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45, draw_contour: bool = True):
    overlay = image_rgb.copy()
    tumor = mask > 0
    emerald = np.array([16, 185, 129], dtype=np.float32)
    overlay[tumor] = (overlay[tumor].astype(np.float32) * (1.0 - alpha) + emerald * alpha).astype(np.uint8)

    if draw_contour and tumor.any():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (52, 211, 153), 2)
    return overlay


def make_heatmap(image_rgb: np.ndarray, prob: np.ndarray, alpha: float = 0.50):
    heat_u8 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (image_rgb.astype(np.float32) * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha).astype(np.uint8)
    return blended


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### NeuroSeg Controls")
    source_mode = st.radio(
        "Image Source",
        ["Upload MRI Slice", "Try Sample Slice"],
        index=1,
    )

    sample_choice = None
    if source_mode == "Try Sample Slice":
        sample_choice = st.selectbox("Choose a held-out sample", list(SAMPLE_IMAGES.keys()))

    st.divider()
    threshold = st.slider("Probability Threshold", 0.10, 0.90, 0.50, 0.05)
    alpha = st.slider("Overlay Opacity", 0.10, 0.90, 0.45, 0.05)
    draw_contour = st.checkbox("Draw Tumor Contour", value=True)
    show_heatmap = st.checkbox("Show Probability Heatmap", value=False)

    st.divider()
    st.markdown("**Model Specs**")
    st.caption(
        "Architecture: `U-Net` (`efficientnet-b0`)\n\n"
        "Dataset: `LGG MRI Segmentation` (3,929 slices)\n\n"
        "Loss: `0.5 × Dice + 0.5 × BCE`\n\n"
        "Held-out Test Dice: **`0.9285`** · IoU: **`0.9033`**"
    )


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("Brain Tumor Segmentation — U-Net (EfficientNet-B0)")
st.caption(
    "Pixel-level MRI tumor localization trained on TCGA-LGG (`mateuszbuda/lgg-mri-segmentation`). "
    "Research and educational demo only — not for clinical diagnosis."
)

# Graceful check if weights file is not placed yet
if not WEIGHTS_PATH.exists():
    st.warning(
        f"**Model weights not found:** expected `{WEIGHTS_PATH.name}` in the repository root.\n\n"
        "Download `unet_segmentation_final.pth` from Google Drive "
        "(`/content/drive/MyDrive/brain_tumor_segmentation/unet_segmentation_final.pth`) "
        "and place it next to `app.py`, then refresh this page."
    )
    st.stop()

model = load_segmentation_model(str(WEIGHTS_PATH))

# ---------------------------------------------------------------------------
# Load Input Image
# ---------------------------------------------------------------------------
image_rgb = None
image_name = None

if source_mode == "Upload MRI Slice":
    uploaded = st.file_uploader(
        "Upload an axial MRI slice (PNG, JPG, or TIF)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        image_rgb = np.array(pil_img)
        image_name = uploaded.name
else:
    sample_path = SAMPLE_IMAGES[sample_choice]
    if sample_path.exists():
        pil_img = Image.open(sample_path).convert("RGB")
        image_rgb = np.array(pil_img)
        image_name = sample_path.name
    else:
        st.error(f"Sample image missing: `{sample_path}`")

# ---------------------------------------------------------------------------
# Inference & Results
# ---------------------------------------------------------------------------
if image_rgb is None:
    st.info("Upload an axial MRI slice (or switch to **Try Sample Slice** in the sidebar) to run U-Net segmentation.")
    st.stop()

with st.spinner("Running U-Net segmentation..."):
    mask, prob = predict_mask(model, image_rgb, threshold=threshold)
    overlay = make_overlay(image_rgb, mask, alpha=alpha, draw_contour=draw_contour)

tumor_px = int((mask > 0).sum())
total_px = mask.shape[0] * mask.shape[1]
area_pct = 100.0 * tumor_px / total_px
max_prob = float(prob.max())

# Metrics row
m1, m2, m3, m4 = st.columns(4)
m1.metric("Input Size", f"{image_rgb.shape[1]} × {image_rgb.shape[0]}")
m2.metric("Predicted Tumor Pixels", f"{tumor_px:,}")
m3.metric("Slice Area Coverage", f"{area_pct:.2f}%")
m4.metric("Max Tumor Probability", f"{max_prob:.3f}")

# Side-by-side visuals
cols = st.columns(4 if show_heatmap else 3)
cols[0].image(image_rgb, caption=f"Original MRI ({image_name})", use_container_width=True)
cols[1].image(mask, caption=f"Binary Mask (p > {threshold:.2f})", use_container_width=True)
cols[2].image(overlay, caption="Overlay + Contour", use_container_width=True)
if show_heatmap:
    heatmap = make_heatmap(image_rgb, prob, alpha=0.50)
    cols[3].image(heatmap, caption="Sigmoid Probability Map", use_container_width=True)

# Download button
st.download_button(
    label="Download Predicted Mask (PNG)",
    data=mask_to_png_bytes(mask),
    file_name=f"{Path(image_name).stem}_unet_mask.png",
    mime="image/png",
)

with st.expander("Notebook Evaluation Summary"):
    st.markdown(
        """
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Dataset** | `3,929` slices | `mateuszbuda/lgg-mri-segmentation` (80% train / 10% val / 10% test) |
| **Best Val Dice** | `0.9271` | Epoch 25 / 25 (`val_iou = 0.9020`, LR dropped to `5e-5` after Ep 12) |
| **Held-out Test Dice** | `0.9285` | Includes empty-mask slices (`eps = 1e-7` scores true negatives as `1.0`) |
| **Held-out Test IoU** | `0.9033` | Evaluated across 394 held-out slices |

> **Methodological note:** The notebook splits randomly by slice rather than by patient folder, and keeps empty-mask slices (scored `1.0` when both GT and prediction are empty). Report patient-grouped, tumor-only Dice alongside overall Dice for rigorous benchmarks.
        """
    )
