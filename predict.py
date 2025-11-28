import os
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm
import tensorflow as tf
from train import create_dir
from model import bce_dice_loss, iou, dice_loss

image_h = 256
image_w = 256

if __name__ == "__main__":
    np.random.seed(42)
    tf.random.set_seed(42)

    data_x = glob("test/images/*")
    print(f"Images found: {len(data_x)}")
    if not data_x:
        print("No images found in test/images/. Please add some images.")
        exit()

    create_dir("test/masks")

    print("Loading model...")
    model = tf.keras.models.load_model(
        "files/model.h5",
        custom_objects={"bce_dice_loss": bce_dice_loss, "iou": iou, "dice_loss": dice_loss}
    )
    print("Model loaded.")

    for path in tqdm(data_x, total=len(data_x)):
        """ Extracting name """
        name = os.path.splitext(os.path.basename(path))[0]

        """ Reading the image """
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        h, w, _ = image.shape
        x = cv2.resize(image, (image_w, image_h))
        x = x/255.0
        x = x.astype(np.float32) ## (h, w, 3)
        x = np.expand_dims(x, axis=0) ## (1, h, w, 3)

        """ Prediction """
        y = model.predict(x, verbose=0)[0][:,:,-1]
        y = cv2.resize(y, (w, h))
        y = np.expand_dims(y, axis=-1)

        """ Save the image """
        masked_image = image * y
        line = np.ones((h, 10, 3)) * 128
        cat_images = np.concatenate([image, line, masked_image], axis=1)

        cv2.imwrite(f"test/masks/{name}.png", cat_images)
        print(f"Saved transparent background image: {name}")

    print("Done!")
