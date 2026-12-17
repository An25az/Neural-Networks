# Neural Network Fundamentals: Perceptron, Convolution from Scratch, CNN, RNN and Hyperparameter Search

Five scripts that build up deep learning from first principles: a hand-coded perceptron, a convolution implemented from scratch, a CIFAR-10 CNN, an RNN text generator, and a random hyperparameter search.

| Script | What it does | Stack |
|---|---|---|
| [`perceptron.py`](perceptron.py) | Single-layer perceptron with the error-correction learning rule on a synthetic 2-feature dataset. Plots the decision boundary and the training errors over time. | NumPy, Matplotlib |
| [`convolution.py`](convolution.py) | **2-D convolution implemented from scratch**, with configurable kernel, kernel size, stride and padding (valid or same) and both convolution and correlation modes. Applies edge-detection, blur, sharpen and Sobel kernels. | NumPy, scikit-image (sample image) |
| [`cnn.py`](cnn.py) | CNN for 10-class CIFAR-10, trained with and without data augmentation. Plots learning curves and confusion matrices. | TensorFlow / Keras |
| [`vanilla_rnn.py`](vanilla_rnn.py) | Vanilla RNN that predicts the next word on Tiny Shakespeare, using the GPT-2 tokenizer, an embedding layer and 256 hidden units. Reports perplexity and word accuracy and generates text. | PyTorch, Hugging Face |
| [`cnn_rnn_search.py`](cnn_rnn_search.py) | Random search over learning rate, depth, width, batch size, optimizer, activation and dropout for a CNN and a stacked-LSTM model. | TensorFlow, scikit-learn |

## Highlights

**Data augmentation on the CIFAR-10 CNN:**

| | Accuracy | Precision | Recall |
|---|---|---|---|
| Without augmentation | 70.3% | 0.71 | 0.70 |
| **With augmentation** (flips and shifts) | **75.8%** | **0.76** | **0.76** |

Without augmentation, validation loss started rising while training loss kept falling, which is a clear sign of overfitting. Augmentation closed that gap.

**RNN text generation:** after 10 epochs the training loss fell from 5.22 to 2.75. Seeded with *"To be or not to"*, the model continues: *"To be or not to take it. First Lord: I"*.

**Perceptron:** the labels depend on the *product* of the two features, so the data isn't linearly separable. A single perceptron can't separate it, which is the classic case for multi-layer networks.

## Run it

```bash
pip install numpy scipy scikit-image matplotlib seaborn scikit-learn tensorflow torch transformers datasets
python cnn.py          # or any other script
```

CIFAR-10 and Tiny Shakespeare download automatically.

---
Coursework for a university Generative AI course.
