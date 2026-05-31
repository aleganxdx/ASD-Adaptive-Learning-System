import os
import tensorflow as tf
# pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, callbacks
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# --- 1. CONFIGURATION ---
# Setting up paths and basic hyperparameters.
TRAIN_DIR = "../dataset/train"
TEST_DIR = "../dataset/test"
MODEL_SAVE_PATH = "../model/emotion_model.h5"

IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 10
NUM_CLASSES = 4

# --- 2. DATA AUGMENTATION (ImageDataGenerator) ---
# We use data augmentation to create variations of the images (rotations, flips, etc.).
# This prevents overfitting and helps the model generalize better with fewer images.
train_datagen = ImageDataGenerator(
    rescale=1./255,           # Normalize pixel values to [0,1]
    rotation_range=15,        # Randomly rotate images by up to 15 degrees
    width_shift_range=0.1,    # Randomly shift images horizontally
    height_shift_range=0.1,   # Randomly shift images vertically
    horizontal_flip=True,     # Randomly flip images horizontally
    zoom_range=0.1            # Randomly zoom into images
)

test_datagen = ImageDataGenerator(rescale=1./255) # Only normalize test data

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

val_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# --- 3. HANDLING CLASS IMBALANCE ---
# Some emotions have more images than others. 'compute_class_weight' gives 
# more importance to classes with fewer images so the model doesn't become biased.
classes = train_generator.classes
class_weights_arr = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(classes),
    y=classes
)
class_weights = dict(enumerate(class_weights_arr))
print(f"Class Weights: {class_weights}")

# --- 4. CNN ARCHITECTURE ---
# A lightweight Convolutional Neural Network designed to train quickly on 48x48 images.
def build_fast_cnn():
    model = models.Sequential([
        # Block 1 - Extracts simple features like edges
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
        layers.BatchNormalization(), # Stabilizes learning
        layers.MaxPooling2D((2, 2)), # Shrinks the image size to save memory
        layers.Dropout(0.25),        # Randomly turns off neurons to prevent overfitting

        # Block 2 - Extracts more complex shapes
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3 - Extracts abstract features (like a smile or frown)
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Classifier Head - Makes the final prediction
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax') # Softmax outputs 4 probabilities
    ])
    return model

model = build_fast_cnn()

# Adam optimizer is fast and reliable.
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- 5. CALLBACKS ---
# Callbacks control the training process dynamically.
my_callbacks = [
    # Save the model automatically when validation accuracy reaches a new high.
    callbacks.ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    # Reduce the learning rate if validation loss stops improving (helps it fine-tune).
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)
]

if __name__ == "__main__":
    # --- 6. TRAINING ---
    print("Starting fast training...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        class_weight=class_weights,
        callbacks=my_callbacks
    )

    print(f"\n✅ Training complete! Best model saved to: {MODEL_SAVE_PATH}")
