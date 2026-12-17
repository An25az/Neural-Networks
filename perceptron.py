import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Step 1: Generate synthetic dataset
def generate_dataset(n_samples=500):
    np.random.seed(42)
    X = np.random.randn(n_samples, 2)
    y = np.where(X[:, 0] * X[:, 1] > 0, 1, 0)  # Labels: 1 if x1*x2 > 0, else 0
    return X, y

# Step 2: Visualization of dataset
def visualize_dataset(X, y, title="Dataset"):
    plt.figure(figsize=(8, 6))
    plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', label='Class 0')
    plt.scatter(X[y == 1, 0], X[y == 1, 1], color='blue', label='Class 1')
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.show()

# Step 3: Perceptron Implementation
class Perceptron:
    def __init__(self, lr=0.01, epochs=100):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def step_function(self, z):
        return 1 if z > 0 else 0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        errors = []

        for epoch in range(self.epochs):
            total_errors = 0
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_pred = self.step_function(linear_output)
                error = y[idx] - y_pred
                if error != 0:
                    self.weights += self.lr * error * x_i
                    self.bias += self.lr * error
                    total_errors += 1
            errors.append(total_errors)
        return errors

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return np.array([self.step_function(x) for x in linear_output])

# Step 4: Plotting the decision boundary
def plot_decision_boundary(X, y, model):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01), np.arange(y_min, y_max, 0.01))
    grid = np.c_[xx.ravel(), yy.ravel()]
    predictions = model.predict(grid)
    predictions = predictions.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, predictions, alpha=0.7, cmap=plt.cm.Paired)
    plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', label='Class 0')
    plt.scatter(X[y == 1, 0], X[y == 1, 1], color='blue', label='Class 1')
    plt.title("Decision Boundary")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # Generate dataset
    X, y = generate_dataset()
    visualize_dataset(X, y, "Original Dataset")

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and train perceptron
    perceptron = Perceptron(lr=0.01, epochs=100)
    errors = perceptron.fit(X_train, y_train)

    # Plot training errors
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, len(errors) + 1), errors, marker='o')
    plt.title("Training Errors Over Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Number of Errors")
    plt.show()

    # Visualize decision boundary
    plot_decision_boundary(X_test, y_test, perceptron)

    # Evaluate on test set
    y_pred = perceptron.predict(X_test)
    accuracy = np.mean(y_pred == y_test) * 100
    print(f"Model Accuracy on Test Set: {accuracy:.2f}%")
