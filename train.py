import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os

# -----------------------------
# Dataset Path
# -----------------------------
dataset_path = "cattle_dataset"

# -----------------------------
# Image Parameters
# -----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100

# -----------------------------
# Data Augmentation + Rescaling
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,       # 80% Train, 20% Validation
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# -----------------------------
# Training Data
# -----------------------------
train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

# -----------------------------
# Validation Data
# -----------------------------
val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# -----------------------------
# Load MobileNetV2 Base Model
# -----------------------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze Pretrained Layers
base_model.trainable = False

# -----------------------------
# Add Custom Classification Layers
# -----------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)

x = Dense(256, activation="relu")(x)
x = Dropout(0.3)(x)

output = Dense(train_data.num_classes, activation="softmax")(x)

# Final Model
model = Model(inputs=base_model.input, outputs=output)

# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Model Summary
# -----------------------------
model.summary()

# -----------------------------
# Train Model
# -----------------------------
print("\n✅ Training Started...\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# -----------------------------
# Save Model
# -----------------------------
model.save("cattle_breed_model.h5")

print("\n✅ Training Completed Successfully!")
print("Model saved as: cattle_breed_model.h5")

# -----------------------------
# Save Class Labels
# -----------------------------
with open("class_labels.txt", "w") as f:
    for label in train_data.class_indices:
        f.write(label + "\n")

print("Class labels saved in class_labels.txt")
