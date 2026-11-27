import numpy as np


class Trainer:
    def __init__(
        self,
        model,
        learning_rate=0.1,
        batch_size=64,
        epochs=10
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs

    def create_batches(self, X, Y):
        m = X.shape[1]

        indices = np.random.permutation(m)

        X_shuffled = X[:, indices]
        Y_shuffled = Y[indices]

        batches = []

        for start in range(0, m, self.batch_size):
            end = start + self.batch_size

            X_batch = X_shuffled[:, start:end]
            Y_batch = Y_shuffled[start:end]

            batches.append((X_batch, Y_batch))

        return batches

    def evaluate(self, X, Y):
        predictions = self.model.forward(X)

        loss = self.model.compute_loss(Y)
        accuracy = self.model.compute_accuracy(predictions, Y)

        return loss, accuracy

    def train(self, X_train, Y_train, X_val, Y_val):
        for epoch in range(self.epochs):

            batches = self.create_batches(X_train, Y_train)

            for X_batch, Y_batch in batches:

                self.model.forward(X_batch)

                gradients = self.model.backward(X_batch, Y_batch)

                self.model.update_parameters(
                    gradients,
                    self.learning_rate
                )

            train_loss, train_accuracy = self.evaluate(
                X_train, Y_train
            )

            val_loss, val_accuracy = self.evaluate(
                X_val, Y_val
            )

            print(
                f"Epoch {epoch + 1}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy * 100:.2f}% | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_accuracy * 100:.2f}%"
            )