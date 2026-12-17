import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import ParameterSampler
from datasets import load_dataset

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# Define hyperparameter search space
param_grid = {
    'learning_rate': [1e-4, 1e-3],
    'num_layers': [2, 3],
    'num_units': [32, 64],
    'batch_size': [32, 64],
    'optimizer': ['adam', 'rmsprop'],
    'activation': ['relu', 'tanh'],
    'dropout_rate': [0.2, 0.3],
    'kernel_size': [(3, 3)],
    'stride': [(1, 1)],
    'weight_init': ['glorot_uniform']
}

# Generate random samples for hyperparameter search
num_samples = 3  # Train 3 models each for CNN and RNN
param_samples = list(ParameterSampler(param_grid, n_iter=num_samples, random_state=42))

# CNN Model
def build_cnn_model(params, input_shape=(28, 28, 1)):
    model = keras.Sequential()
    model.add(layers.Conv2D(
        filters=params['num_units'],
        kernel_size=params['kernel_size'],
        strides=params['stride'],
        activation=params['activation'],
        kernel_initializer=params['weight_init'],
        padding="same",
        input_shape=input_shape
    ))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    
    for _ in range(1, params['num_layers']):
        model.add(layers.Conv2D(
            filters=params['num_units'] * 2,
            kernel_size=params['kernel_size'],
            strides=params['stride'],
            activation=params['activation'],
            kernel_initializer=params['weight_init'],
            padding="same"
        ))
        model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation=params['activation']))
    model.add(layers.Dropout(params['dropout_rate']))
    model.add(layers.Dense(10, activation="softmax"))
    
    optimizer = keras.optimizers.Adam(params['learning_rate']) if params['optimizer'] == 'adam' else keras.optimizers.RMSprop(params['learning_rate'])
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

# RNN Model
def build_rnn_model(params, vocab_size=1000):
    model = keras.Sequential()
    model.add(layers.Embedding(input_dim=vocab_size, output_dim=64))
    
    for _ in range(params['num_layers'] - 1):
        model.add(layers.LSTM(params['num_units'], return_sequences=True, activation=params['activation'], kernel_initializer=params['weight_init']))
        model.add(layers.Dropout(params['dropout_rate']))
    
    model.add(layers.LSTM(params['num_units'], activation=params['activation'], kernel_initializer=params['weight_init']))
    model.add(layers.Dense(vocab_size, activation="softmax"))
    
    optimizer = keras.optimizers.Adam(params['learning_rate']) if params['optimizer'] == 'adam' else keras.optimizers.RMSprop(params['learning_rate'])
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

# Load synthetic dataset for CNN
def generate_synthetic_data(num_samples=5000, img_size=(28, 28)):
    X = np.random.rand(num_samples, *img_size, 1).astype(np.float32)
    y = np.random.randint(0, 10, num_samples)
    return X, y

# Load Shakespeare dataset for RNN
def load_shakespeare_data():
    dataset = load_dataset("tiny_shakespeare", trust_remote_code=True)["train"]
    text_data = " ".join(dataset["text"])[:50000]
    
    tokenized_data = np.array([ord(c) % 1000 for c in text_data], dtype=np.int32)
    tokenized_sequences = np.array([tokenized_data[i:i+100] for i in range(len(tokenized_data)-100)])
    labels = np.array([tokenized_data[i+100] for i in range(len(tokenized_data)-100)])
    
    return tokenized_sequences, labels

# Train models and evaluate performance
best_cnn_model, best_rnn_model, best_cnn_acc, best_rnn_acc = None, None, 0, 0

for params in param_samples:
    print(f"Training CNN with params: {params}")
    X_train, y_train = generate_synthetic_data()
    cnn_model = build_cnn_model(params)
    cnn_model.fit(X_train, y_train, batch_size=params['batch_size'], epochs=3, validation_split=0.2, verbose=1)
    cnn_acc = cnn_model.evaluate(X_train, y_train, verbose=0)[1]
    
    if cnn_acc > best_cnn_acc:
        best_cnn_acc = cnn_acc
        best_cnn_model = cnn_model
    
    print(f"Training RNN with params: {params}")
    X_train, y_train = load_shakespeare_data()
    X_train = X_train.astype(np.int32)  
    
    rnn_model = build_rnn_model(params)
    rnn_model.fit(X_train, y_train, batch_size=params['batch_size'], epochs=3, validation_split=0.2, verbose=1)
    rnn_acc = rnn_model.evaluate(X_train, y_train, verbose=0)[1]
    
    if rnn_acc > best_rnn_acc:
        best_rnn_acc = rnn_acc
        best_rnn_model = rnn_model

# Testing best models
X_test_cnn, y_test_cnn = generate_synthetic_data(num_samples=1000)
X_test_rnn, y_test_rnn = load_shakespeare_data()
X_test_rnn = X_test_rnn.astype(np.int32)

test_cnn_acc = best_cnn_model.evaluate(X_test_cnn, y_test_cnn, verbose=0)[1]
test_rnn_acc = best_rnn_model.evaluate(X_test_rnn, y_test_rnn, verbose=0)[1]

# Compare best models
print(f"Best CNN Model Validation Accuracy: {best_cnn_acc}")
print(f"Best CNN Model Test Accuracy: {test_cnn_acc}")
print(f"Best RNN Model Validation Accuracy: {best_rnn_acc}")
print(f"Best RNN Model Test Accuracy: {test_rnn_acc}")
