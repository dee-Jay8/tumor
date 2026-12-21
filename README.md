# Brain Tumor Segmentation — U-Net (EfficientNet-B0)

Streamlit web app for pixel-level brain tumor segmentation on axial FLAIR MRI slices, trained in PyTorch + `segmentation-models-pytorch` on the **LGG MRI Segmentation** dataset (`mateuszbuda/lgg-mri-segmentation`).

> **Disclaimer:** Built for research and educational demonstration only — not cleared for clinical diagnosis.

## Setup

1. Download `unet_segmentation_final.pth` from your Google Drive folder:
   `/content/drive/MyDrive/brain_tumor_segmentation/unet_segmentation_final.pth`
2. Place `unet_segmentation_final.pth` in the root of this repository (right next to `app.py`).

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository (including `unet_segmentation_final.pth`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** → select this repo, branch `main`, and file `app.py`.
4. Under **Advanced settings**, select **Python 3.11**.
5. Click **Deploy!**

## Training Summary (from Colab notebook)

- **Encoder / Architecture:** U-Net with `efficientnet-b0` encoder (ImageNet-pretrained)
- **Dataset:** `3,929` slices (Train: `3,143` · Val: `392` · Test: `394`)
- **Loss:** `0.5 × DiceLoss + 0.5 × BCEWithLogitsLoss`
- **Optimizer:** Adam (`lr=1e-4`), `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)`
- **Best Val Dice:** `0.9271` (Epoch 25, Val IoU `0.9020`)
- **Held-out Test Dice / IoU:** `0.9285` / `0.9033`
