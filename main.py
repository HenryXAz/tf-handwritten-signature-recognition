import tensorflow as tf
from tensorflow import keras
import numpy as np
from sklearn.model_selection import train_test_split
import os
import cv2

def load_signature_data(data_path):
    images = []
    labels = []

    dataset_dirs = [
        'dataset_signature_final/Dataset',
        'dataset_Signature_Fina/Dataset',
        'sample_signature',
        'sample_Signature',
    ]

    for dataset_dir in dataset_dirs:
        full_path = os.path.join(data_path, dataset_dir)

        if not os.path.exists(full_path):
            continue

        if 'Dataset' in dataset_dir and 'sample' not in dataset_dir:
            for subdir in os.listdir(full_path):
                subdir_path = os.path.join(full_path, subdir)

                if os.path.isdir(subdir_path):
                    real_path = os.path.join(subdir_path, 'real')
                    real1_path = os.path.join(subdir_path, 'real1')

                for real_folder in [real_path, real1_path]:
                    if os.path.exists(real_folder):
                        for img_file in os.listdir(real_folder):
                            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                                img_path = os.path.join(real_folder, img_file)
                                img = cv2.imread(img_path)

                                if img is not None:
                                    img_resized = cv2.resize(img, (256, 256))
                                    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                                    img_normalized = img_rgb.astype(np.float32) / 255.0

                                    images.append(img_normalized)
                                    labels.append(1)  # Real signature

                        forge_path = os.path.join(subdir_path, 'forge')
                        if os.path.exists(forge_path):
                            for img_file in os.listdir(forge_path):
                                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                                    img_path = os.path.join(forge_path, img_file)
                                    img = cv2.imread(img_path)

                                    if img is not None:
                                        img_resized = cv2.resize(img, (256, 256))
                                        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                                        img_normalized = img_rgb.astype(np.float32) / 255.0

                                        images.append(img_normalized)
                                        labels.append(0)  # Forged signature
        else:
            genuine_path = os.path.join(full_path, 'genuine')
            forged_path = os.path.join(full_path, 'forged')

            if os.path.exists(genuine_path):
                for img_file in os.listdir(genuine_path):
                    if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(genuine_path, img_file)
                        img = cv2.imread(img_path)

                    if img is not None:
                        img_resized = cv2.resize(img, (256, 256))
                        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                        img_normalized = img_rgb.astype(np.float32) / 255.0

                        images.append(img_normalized)
                        labels.append(1)

                    if os.path.exists(forged_path):
                        for img_file in os.listdir(forged_path):
                            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                                img_path = os.path.join(forged_path, img_file)
                                img = cv2.imread(img_path)

                        if img is not None:
                            img_resized = cv2.resize(img, (256, 256))
                            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                            image_normalized = img_rgb.astype(np.float32) / 255.0

                            images.append(image_normalized)
                            labels.append(0)

    X = np.array(images)
    y = np.array(labels)

    print(f"Loaded {len(X)} images: {np.sum(y == 1)} real, {np.sum(y == 0)} forged")

    return X, y

model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(256, 256, 3)),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid') # Binary: signature or not
])

X, y = load_signature_data('dataset')

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, validation_data=(X_val, y_val))
# model.fit(X_train, y_train, epochs=10, validation-data=(X_val, x_val))


# Save model for go
model.export('signature_model')

