import os
import cv2
import numpy as np
from tqdm import tqdm

IMG_SIZE = 256

def load_images(folder):
    images = []

    for img_name in tqdm(os.listdir(folder)):
        path = os.path.join(folder, img_name)

        img = cv2.imread(path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = img / 255.0   # keep this
        # ❌ REMOVE transpose

        images.append(img)

    return np.array(images, dtype=np.float32)


if __name__ == "__main__":
    train_live_path = "my_dataset/test/spoof"

    data = load_images(train_live_path)

    print("Shape:", data.shape)

    np.save("test_spoof.npy", data)
    print("Saved successfully!")