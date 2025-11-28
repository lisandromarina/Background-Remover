# 🎥 Background Remover with U-Net + ResNet50

A deep learning project for **automatic background removal** from images and videos using a custom U-Net architecture with a ResNet50 encoder. The model performs semantic segmentation to identify and remove backgrounds, replacing them with a customizable color (default: magenta).

---

## 📋 Table of Contents

- [Features](#-features)
- [Project Structure](#-project-structure)
- [Model Architecture](#-model-architecture)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Usage](#-usage)
  - [Training](#1-training)
  - [Image Prediction](#2-image-prediction)
  - [Video Processing](#3-video-processing)
- [Configuration](#-configuration)
- [Customization](#-customization)
- [Troubleshooting](#-troubleshooting)
- [License](#-license)

---

## ✨ Features

- 🎯 **High Accuracy**: U-Net architecture with ResNet50 encoder for precise segmentation
- 🎬 **Video Support**: Process entire videos frame-by-frame with progress tracking
- 🖼️ **Image Support**: Remove backgrounds from individual images
- 🎨 **Customizable Background**: Replace removed backgrounds with any color
- 📊 **Training Metrics**: Track IoU (Intersection over Union) during training
- 💾 **Model Checkpointing**: Automatic saving of best model during training

---

## 📁 Project Structure

```
.
├── dataset/
│   ├── images/        # Input training images (.png)
│   └── masks/         # Corresponding binary masks (1 channel, .png)
├── files/
│   ├── model.h5       # Trained model checkpoint (best model)
│   ├── best_model.h5  # Alternative model checkpoint
│   └── data.csv       # Training log (generated after training)
├── test/
│   ├── images/        # Test images for prediction
│   └── masks/         # Generated prediction outputs
├── videos/
│   ├── inputs/        # Input videos (.mp4)
│   └── outputs/       # Output processed videos (.avi)
├── model.py           # U-Net + ResNet50 model architecture
├── train.py           # Training script
├── predict.py         # Background removal for images
├── videos.py          # Background removal for videos
├── Background_remover.ipynb  # Jupyter notebook (optional)
└── README.md
```

---

## 🧠 Model Architecture

### Architecture Overview

The model uses a **U-Net** architecture with the following components:

- **Encoder**: ResNet50 (pretrained on ImageNet) as the backbone
  - Extracts multi-scale features from input images
  - Uses skip connections at different resolution levels
  
- **Decoder**: Custom decoder with:
  - **Residual blocks**: For better gradient flow and feature refinement
  - **Dilated convolutions**: Multi-scale context aggregation (dilation rates: 3, 6, 9)
  - **Transposed convolutions**: Upsampling with skip connections
  - **Multi-scale outputs**: 4 different resolution predictions combined via concatenation

### Loss Function & Metrics

- **Loss**: Combined Binary Crossentropy + Dice Loss
  - Binary Crossentropy: Standard pixel-wise classification loss
  - Dice Loss: Handles class imbalance and improves segmentation boundaries
  
- **Metric**: IoU (Intersection over Union)
  - Measures overlap between predicted and ground truth masks
  - Higher IoU = better segmentation accuracy

### Training Configuration

- **Input Size**: 256×256 pixels
- **Batch Size**: 4
- **Learning Rate**: 1e-4 (with ReduceLROnPlateau callback)
- **Epochs**: 100 (with early stopping)
- **Validation Split**: 20%
- **Optimizer**: Adam

---

## 📦 Requirements

### Python Version
- Python 3.7+

### Dependencies

```txt
tensorflow>=2.0.0
opencv-python>=4.5.0
numpy>=1.19.0
scikit-learn>=0.24.0
tqdm>=4.60.0
```

### Hardware Recommendations

- **GPU**: NVIDIA GPU with CUDA support (recommended for faster training)
- **RAM**: 8GB+ recommended
- **Storage**: Sufficient space for dataset and model files

---

## 🚀 Installation

### 1. Clone or Download the Repository

```bash
cd "Background remover"
```

### 2. Install Dependencies

```bash
pip install tensorflow opencv-python tqdm numpy scikit-learn
```

**Note**: For GPU support, install TensorFlow with GPU:
```bash
pip install tensorflow-gpu
```

### 3. Verify Installation

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

---

## 💻 Usage

### 1. Training

#### Prepare Your Dataset

1. Organize your training data:
   ```
   dataset/
   ├── images/
   │   ├── image1.png
   │   ├── image2.png
   │   └── ...
   └── masks/
       ├── image1.png
       ├── image2.png
       └── ...
   ```

2. **Dataset Requirements**:
   - Images and masks must have **matching filenames**
   - Masks must be **single-channel** grayscale images
   - Foreground (object): White pixels (`255`)
   - Background: Black pixels (`0`)
   - Supported format: PNG

#### Run Training

```bash
python train.py
```

**Training Process**:
- Automatically splits data into train/validation (80/20)
- Saves best model to `files/model.h5` based on validation loss
- Logs training metrics to `files/data.csv`
- Includes callbacks:
  - **ModelCheckpoint**: Saves best model
  - **ReduceLROnPlateau**: Reduces learning rate when plateau detected
  - **EarlyStopping**: Stops training if no improvement for 15 epochs
  - **CSVLogger**: Logs training history

**Expected Output**:
```
Epoch 1/100
...
Model saved to files/model.h5
...
```

---

### 2. Image Prediction

Remove backgrounds from individual images in the `test/images/` directory.

#### Prepare Test Images

Place your test images in:
```
test/images/
├── your_image1.jpg
├── your_image2.png
└── ...
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`

#### Run Prediction

```bash
python predict.py
```

**Output**:
- Processed images saved to `test/masks/`
- Each output shows: Original image | Separator | Masked image (background removed)
- Images are automatically resized to 256×256 for processing, then resized back to original dimensions

**Example**:
```bash
Images found: 12
Loading model...
Model loaded.
Processing: 100%|████████████| 12/12 [00:15<00:00,  1.25s/it]
Saved transparent background image: messi
...
Done!
```

---

### 3. Video Processing

Remove backgrounds from entire videos frame-by-frame.

#### Prepare Input Video

1. Place your video in:
   ```
   videos/inputs/video-1.mp4
   ```

2. **Supported Formats**: MP4, AVI, MOV (any format supported by OpenCV)

#### Run Video Processing

```bash
python videos.py
```

**Processing Details**:
- Processes each frame at 256×256 resolution
- Upscales predictions back to original video dimensions
- Replaces background with magenta color
- Output saved as `.avi` format (MJPG codec)

**Output Location**:
```
videos/outputs/video-1.avi
```

**Note**: To process a different video, edit the `video_name` variable in `videos.py`:
```python
video_name = "your-video-name"  # Without extension
```

---

## ⚙️ Configuration

### Training Hyperparameters

Edit `train.py` to modify:

```python
image_h = 256          # Image height
image_w = 256          # Image width
batch_size = 4         # Batch size (adjust based on GPU memory)
lr = 1e-4              # Learning rate
num_epochs = 100       # Maximum epochs
```

### Model Input Size

The model expects 256×256 input. To change this:
1. Modify `image_h` and `image_w` in `train.py`
2. Update `input_shape` in `build_model()` call
3. Retrain the model

---

## 🛠 Customization

### Change Background Color

#### For Videos (`videos.py`)

Edit line 73 in `videos.py`:
```python
background_mask = background_mask * [255, 0, 255]  # Magenta (R, G, B)
```

**Examples**:
- White: `[255, 255, 255]`
- Black: `[0, 0, 0]`
- Green: `[0, 255, 0]`
- Blue: `[0, 0, 255]`
- Custom: `[R, G, B]` (values 0-255)

#### For Images (`predict.py`)

Currently outputs masked images. To add background color:
1. Modify `predict.py` after line 50
2. Add similar logic as in `videos.py`

### Transparent Background

To output PNG with alpha channel (transparent background):
1. Modify the output format in `predict.py` or `videos.py`
2. Use 4-channel output (RGBA) instead of 3-channel (RGB)
3. Set alpha channel based on mask values

### Video Frame Rate

Edit line 46 in `videos.py`:
```python
out = cv2.VideoWriter(..., 30, ...)  # Change 30 to desired FPS
```

---

## 🔧 Troubleshooting

### Common Issues

#### 1. **Out of Memory Error**
- **Solution**: Reduce `batch_size` in `train.py` (try 2 or 1)
- Enable GPU memory growth (already included in code)

#### 2. **Model Not Found Error**
- **Solution**: Ensure `files/model.h5` exists. Train the model first using `python train.py`

#### 3. **No Images Found**
- **Solution**: Check that images are in the correct directory:
  - Training: `dataset/images/` and `dataset/masks/`
  - Testing: `test/images/`

#### 4. **Mask/Image Mismatch**
- **Solution**: Ensure filenames match exactly (case-sensitive)
- Verify mask format: single-channel grayscale PNG

#### 5. **Poor Segmentation Results**
- **Solution**: 
  - Train for more epochs
  - Check mask quality (clear foreground/background separation)
  - Increase dataset size
  - Adjust learning rate or batch size

#### 6. **Video Processing is Slow**
- **Solution**: 
  - Use GPU for inference
  - Reduce video resolution before processing
  - Process fewer frames per second

### GPU Setup

If you have an NVIDIA GPU:

1. Install CUDA and cuDNN
2. Install TensorFlow GPU:
   ```bash
   pip install tensorflow-gpu
   ```
3. Verify GPU detection:
   ```python
   import tensorflow as tf
   print(tf.config.list_physical_devices('GPU'))
   ```

---

## 📊 Training Tips

1. **Dataset Quality**: Ensure high-quality masks with clear boundaries
2. **Data Augmentation**: Consider adding augmentation for better generalization
3. **Learning Rate**: Start with 1e-4, adjust if loss doesn't decrease
4. **Early Stopping**: Monitor validation loss to prevent overfitting
5. **Model Checkpointing**: Best model is automatically saved based on validation loss

---

## 📝 Notes

- The model outputs 4-channel masks during training (for multi-scale supervision), but uses the last channel for inference
- Input images are normalized to [0, 1] range
- Masks are resized to match input dimensions (256×256) during training
- Video output uses MJPG codec for compatibility

---

## 📄 License

MIT License. Free to use, modify, and distribute.

---

## 🙏 Credits

- **Model Architecture**: U-Net with ResNet50 encoder
- **Deep Learning Framework**: TensorFlow/Keras
- **Image Processing**: OpenCV
- **Progress Tracking**: tqdm

---

## 🔗 Related Resources

- [U-Net Paper](https://arxiv.org/abs/1505.04597)
- [ResNet Paper](https://arxiv.org/abs/1512.03385)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [OpenCV Documentation](https://docs.opencv.org/)
