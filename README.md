# ASL Recognition

Classify one isolated American Sign Language sign per clip. The I3D network ranks ten candidate glosses from the WLASL vocabulary. It does not translate continuous sentences.

**Before you start** · Both interfaces call `.cuda()`. You need a CUDA-capable GPU, a compatible PyTorch installation and the separate `.pt` checkpoint. The tracked `.ini` file contains no model weights.

[Install](#installation) · [Weights](#downloading-the-pretrained-model) · [Batch inference](#running-inference-cli) · [Streamlit](#running-the-streamlit-application)

## Installation

1. Clone the repository:

```bash
git clone https://github.com/danyalwg/ASL-Recognition.git
cd ASL-Recognition
```

2. Install Python dependencies:

```bash
python -m pip install torch torchvision numpy opencv-python streamlit
python -c "import torch; print(torch.cuda.is_available())"
```

## Downloading the Pretrained Model

Download the compressed model archive from Google Drive:  
- **Model**: [Model archive](https://drive.google.com/drive/folders/1uSNDrJtP1f0g553kKQMiCsj7fsyww-n_?usp=drive_link)  

Uncompress the archive into the `models/asl2000/` directory so you end up with:

```text
ASL-Recognition/
└── models/
    └── asl2000/
        └── FINAL_nslt_2000_iters=5104_top1=32.48_top5=57.31_top10=66.31.pt
```

Ensure that `inference.py` and `streamlit_app.py` can access `models/asl2000/`.

## Running Inference (CLI)

Back up `inference_results.txt` first. Each run overwrites it. Process MP4, MOV and AVI videos in `data/WLASL2000/` and save predictions to `inference_results.txt`:

```bash
python inference.py
```

- **Output**: `inference_results.txt` containing top-10 predictions per video.  
- **Logs**: Console output shows progress and skipped files.  

## Running the Streamlit Application

Launch the interactive web interface:

```bash
python -m streamlit run streamlit_app.py
```

1. Open the displayed URL (e.g., `http://localhost:8501`).  
2. Upload a single video (`.mp4` or `.mov`).  
3. Click **▶ Start Inference** to view predictions and confidence bars.  
4. Download results as CSV via the **Export Results** button.  

## Results

- **CLI Output**: A text file (`inference_results.txt`) with sectioned top-10 lists.  
- **Web UI**: Real-time display and CSV download of `(label, confidence%)`.  

## How predictions are made

[inference.py](inference.py) reads all frames with OpenCV, resizes each to 224 × 224, converts BGR to RGB and scales pixels to 0–1. [I3D](pytorch_i3d.py) receives a tensor shaped `1 × 3 × frames × 224 × 224`. The script averages logits over time and applies softmax. Label order comes from [the class list](preprocess/wlasl_class_list.txt). The percentages describe the model’s ranking, with no guarantee of correctness.

## Troubleshooting

- If the CUDA check prints `False`, check the driver and PyTorch build before launching.
- If loading fails, verify the exact filename above and use only trusted model weights.
- Start with `data/WLASL2000/07068.mp4`. If OpenCV skips it, check codec support. If memory runs out, shorten the clip because the full frame sequence is held in memory.

## License

The original project declares the MIT License.
