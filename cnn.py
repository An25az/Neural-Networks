import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import numpy as np

# Load and preprocess CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize pixel values to [0, 1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Data augmentation
data_augmentation = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
data_augmentation.fit(x_train)

# Build CNN model
def build_cnn_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.Flatten(),

        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    return model

# Compile the model
model = build_cnn_model()
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train model without data augmentation
history_without_aug = model.fit(
    x_train, y_train,
    epochs=20,
    batch_size=64,
    validation_data=(x_test, y_test),
    verbose=1
)

# Evaluate the model
scores_without_aug = model.evaluate(x_test, y_test, verbose=0)
print("Model without augmentation - Test Accuracy: {:.2f}%".format(scores_without_aug[1] * 100))

# Train model with data augmentation
model_with_aug = build_cnn_model()
model_with_aug.compile(optimizer='adam',
                       loss='categorical_crossentropy',
                       metrics=['accuracy'])

history_with_aug = model_with_aug.fit(
    data_augmentation.flow(x_train, y_train, batch_size=64),
    epochs=20,
    validation_data=(x_test, y_test),
    verbose=1
)

# Evaluate the model with augmentation
scores_with_aug = model_with_aug.evaluate(x_test, y_test, verbose=0)
print("Model with augmentation - Test Accuracy: {:.2f}%".format(scores_with_aug[1] * 100))

# Plot loss and accuracy curves
def plot_training_curves(history, title):
    plt.figure(figsize=(12, 5))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(title + ' - Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(title + ' - Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.show()

plot_training_curves(history_without_aug, 'Without Augmentation')
plot_training_curves(history_with_aug, 'With Augmentation')

# Confusion matrix
def plot_confusion_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.show()

# Predictions for confusion matrix
pred_without_aug = np.argmax(model.predict(x_test), axis=1)
pred_with_aug = np.argmax(model_with_aug.predict(x_test), axis=1)
true_labels = np.argmax(y_test, axis=1)

plot_confusion_matrix(true_labels, pred_without_aug, 'Confusion Matrix - Without Augmentation')
plot_confusion_matrix(true_labels, pred_with_aug, 'Confusion Matrix - With Augmentation')

# Classification report
report_without_aug = classification_report(true_labels, pred_without_aug, target_names=[str(i) for i in range(10)])
report_with_aug = classification_report(true_labels, pred_with_aug, target_names=[str(i) for i in range(10)])

print("Classification Report - Without Augmentation:\n", report_without_aug)
print("Classification Report - With Augmentation:\n", report_with_aug)
