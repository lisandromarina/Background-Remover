import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import cv2
from tqdm import tqdm
import tensorflow as tf
from model import bce_dice_loss, iou, dice_loss

# Global parameters
H = 256
W = 256

# Create output directory if it doesn't exist
def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

if __name__ == "__main__":
    # Seeding
    np.random.seed(42)
    tf.random.set_seed(42)

    # Output directory
    create_dir("videos/outputs")

    # Load the trained model
    model = tf.keras.models.load_model(
        "files/model.h5",
        custom_objects={"bce_dice_loss": bce_dice_loss, "iou": iou, "dice_loss": dice_loss}
    )

    # Video path
    video_name = "video-1"
    video_path = f"videos/inputs/{video_name}.mp4"

    # Read video to get dimensions
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    _, frame = cap.read()
    h, w, _ = frame.shape
    cap.release()

    # Prepare video writer
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(f'videos/outputs/{video_name}.avi', fourcc, 30, (w, h), True)

    # Process video frame-by-frame
    cap = cv2.VideoCapture(video_path)

    for _ in tqdm(range(total_frames), desc="Processing frames", unit="frame"):
        ret, frame = cap.read()
        if not ret:
            break

        ori_frame = frame.copy()
        frame = cv2.resize(frame, (W, H))
        frame = np.expand_dims(frame, axis=0)  # (1, H, W, 3)
        frame = frame / 255.0

        # Predict mask
        mask = model.predict(frame, verbose=0)[0][:, :, 0]  # Assuming 1-channel output
        mask = cv2.resize(mask, (w, h))
        mask = np.expand_dims(mask.astype(np.float32), axis=-1)

        # Apply mask
        photo_mask = mask
        background_mask = np.abs(1 - mask)
        masked_frame = ori_frame * photo_mask

        # Color the background (magenta)
        background_mask = np.concatenate([background_mask] * 3, axis=-1)
        background_mask = background_mask * [255, 0, 255]
        final_frame = masked_frame + background_mask
        final_frame = final_frame.astype(np.uint8)

        out.write(final_frame)

    cap.release()
    out.release()
    print("✅ Video processing completed!")
