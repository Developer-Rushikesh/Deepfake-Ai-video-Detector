import os
import numpy as np
from utils import extract_frames
from model import create_model
from sklearn.model_selection import train_test_split

data = []
labels = []

dataset_path = "dataset"

print("Loading dataset...")

for category in ["real", "fake"]:
    path = os.path.join(dataset_path, category)
    label = 0 if category == "real" else 1

    print(f"\nProcessing {category.upper()} videos...")

    if not os.path.exists(path):
        print(f"Folder not found: {path}")
        continue

    videos = os.listdir(path)
    print(f"Total videos found: {len(videos)}")

    for index, video in enumerate(videos):
        video_path = os.path.join(path, video)

        print(f"[{index + 1}/{len(videos)}] Reading video: {video}")

        try:
            frames = extract_frames(video_path)

            print(f"   Extracted {len(frames)} frames")

            for frame in frames:
                data.append(frame)
                labels.append(label)

        except Exception as e:
            print(f"   Error processing {video}: {e}")

print("\nDataset loaded successfully!")
print(f"Total samples collected: {len(data)}")

X = np.array(data)
y = np.array(labels)

print("Splitting dataset into train and test...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

print("\nCreating model...")
model = create_model()

print("\nStarting model training...")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test),
    verbose=1
)

print("\nTraining completed!")

if not os.path.exists("models"):
    os.makedirs("models")

model.save("models/deepfake_model.h5")

print("Model saved successfully at: models/deepfake_model.h5")