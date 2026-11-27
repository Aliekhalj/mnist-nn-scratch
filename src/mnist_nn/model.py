import numpy as np

class NeuralNetwork:
    def __init__(self, input_size=784, hidden_size=128, output_size=10):

        rng = np.random.default_rng(seed=67)


        # Layer 1: Input -> Hidden
        self.W1 = rng.standard_normal((hidden_size, input_size)) * np.sqrt(2 / input_size)
        self.b1 = np.zeros((hidden_size, 1))

        # Layer 2: Hidden -> Output
        self.W2 = rng.standard_normal((output_size, hidden_size)) * np.sqrt(2 / hidden_size)
        self.b2 = np.zeros((output_size, 1))

    @staticmethod
    def relu(Z):
        return np.maximum(0, Z)

    @staticmethod
    def softmax(Z):
        exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)

    def forward(self, X):

        self.Z1 = self.W1 @ X + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = self.W2 @ self.A1 + self.b2 
        self.A2 = self.softmax(self.Z2)

        return self.A2

    
    def compute_loss(self, Y):
        """
        Compute average cross-entropy loss.

        A2: (output_size, m)
        Y:  (m,)
        """

        m = Y.size

        # Select the probability assigned to each correct label.
        correct_probs = self.A2[Y, np.arange(m)]

        # Avoid log(0).
        correct_probs = np.clip(correct_probs, 1e-12, 1.0)

        return -np.mean(np.log(correct_probs))

    
    def backward(self, X, Y):
        """
        Calculate gradients for all weights and biases.

        X: (input_size, m)
        Y: (m,)
        """

        m = Y.size

        # One-hot encode labels.
        one_hot_Y = np.zeros_like(self.A2)
        one_hot_Y[Y, np.arange(m)] = 1

        # Output layer gradients.
        dZ2 = self.A2 - one_hot_Y
        dW2 = (1 / m) * (dZ2 @ self.A1.T)
        db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

        # Hidden layer gradients.
        dZ1 = (self.W2.T @ dZ2) * (self.Z1 > 0)
        dW1 = (1 / m) * (dZ1 @ X.T)
        db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

        return dW1, db1, dW2, db2

    def update_parameters(self, gradients, learning_rate):
        """
        Update weights and biases using gradient descent.
        """
        dW1, db1, dW2, db2 = gradients

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

    def compute_accuracy(self, predictions, Y):
        predicted_labels = np.argmax(predictions, axis=0)
        return np.mean(predicted_labels == Y)

    def save(self, file_path):
        np.savez(
            file_path,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2
        )

    def load(self, file_path):
        data = np.load(file_path)

        self.W1 = data["W1"]
        self.b1 = data["b1"]
        self.W2 = data["W2"]
        self.b2 = data["b2"]

    def predict(self, X):
        predictions = self.forward(X)
        predicted_labels = np.argmax(predictions, axis=0)
        return predicted_labels, predictions