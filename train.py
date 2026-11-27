import numpy as np

from mnist_nn.dataset import load_mnist, prepare_data
from mnist_nn.model import NeuralNetwork
from mnist_nn.trainer import Trainer


def main():
    # 1. Load MNIST
    X_train_raw, Y_train_raw, X_test_raw, Y_test_raw = load_mnist()

    # 2. Shuffle and split training data
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X_train_raw))

    train_indices = indices[:55000]
    val_indices = indices[55000:]

    X_train, Y_train = prepare_data(
        X_train_raw[train_indices],
        Y_train_raw[train_indices]
    )

    X_val, Y_val = prepare_data(
        X_train_raw[val_indices],
        Y_train_raw[val_indices]
    )

    X_test, Y_test = prepare_data(X_test_raw, Y_test_raw) 

    # 3. Initialize model
    model = NeuralNetwork()

    # 4. Initialize trainer
    trainer = Trainer(
        model=model,
        learning_rate=0.1,
        batch_size=64,
        epochs=10
    )

    # 5. Train
    trainer.train(X_train, Y_train, X_val, Y_val)

    # 6. Final evaluation on the test set
    test_loss, test_accuracy = trainer.evaluate(X_test, Y_test)

    print("\n" + "=" * 40)
    print("FINAL TEST RESULTS")
    print("=" * 40)

    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    model.save("models/mnist_model.npz")
    print("Model saved successfully!")


if __name__ == "__main__":
    main()
