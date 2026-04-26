import os
import json
import cv2
import numpy as np

label_map = {
    "angry": 0, "disgust": 1, "fear": 2,
    "happy": 3, "neutral": 4, "sad": 5, "surprise": 6
}

def load_fer_images(base_path):
    images, labels = [], []
    for emotion in label_map.keys():
        path = os.path.join(base_path, emotion)
        for file in os.listdir(path):
            img = cv2.imread(os.path.join(path, file), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (48, 48))
                img = img / 255.0
                images.append(img)
                labels.append(label_map[emotion])
    return np.array(images), np.array(labels)

# Load both train and test
X_train, y_train = load_fer_images('datasets/fer2013/train')
X_test, y_test = load_fer_images('datasets/fer2013/test')

# Reshape (add channel dimension) but KEEP train/test separate
X_train = X_train.reshape(-1, 48, 48, 1)
X_test  = X_test.reshape(-1, 48, 48, 1)


#  class counts (optional but good)
u_tr, c_tr = np.unique(y_train, return_counts=True)
u_te, c_te = np.unique(y_test, return_counts=True)
print("Train image class counts:", dict(zip(u_tr, c_tr)))
print("Test image class counts:", dict(zip(u_te, c_te)))


# print class distribution
unique, counts = np.unique(y_img, return_counts=True)
print("Image class counts:", dict(zip(unique, counts)))

# Save separately (research-clean)
np.save('data/X_img_train.npy', X_train)
np.save('data/y_img_train.npy', y_train)
np.save('data/X_img_test.npy', X_test)
np.save('data/y_img_test.npy', y_test)

with open("data/label_map.json", "w") as f:
    json.dump(label_map, f, indent=2)
    
print("Saved X_img_train/y_img_train and X_img_test/y_img_test")

