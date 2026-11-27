# MNIST Neural Network From Scratch

A handwritten digit recognition system built from scratch using **NumPy**. This project implements and trains a fully connected neural network to classify handwritten digits from the MNIST dataset, then provides an interactive GUI for real-time predictions.

The neural network's forward propagation, backpropagation, loss calculation, and parameter updates are implemented manually without using deep learning frameworks such as PyTorch or TensorFlow.

## Demo

![MNIST Digit Recognizer Demo](assets/mnist-demo.gif)

## Features

- Neural network implemented from scratch using NumPy.
- Manual forward propagation and backpropagation.
- ReLU activation and Softmax output.
- Cross-entropy loss.
- Mini-batch gradient descent.
- Training, validation, and test evaluation.
- Model weight saving and loading.
- Handwritten digit preprocessing using Pillow.
- Interactive Tkinter GUI with live predictions and class probabilities.

## Network Architecture

The model is a fully connected feedforward neural network with one hidden layer.

```text
Input Layer       Hidden Layer       Output Layer
  784 neurons  →   128 neurons   →    10 neurons
                    ReLU              Softmax
```

- **Input layer:** 784 neurons, corresponding to the flattened 28 × 28 grayscale image.
- **Hidden layer:** 128 neurons with ReLU activation.
- **Output layer:** 10 neurons, representing digits 0 through 9, with Softmax activation.

### Forward Propagation

The hidden layer computes:

$$
Z_1 = W_1X + b_1
$$

$$
A_1 = \operatorname{ReLU}(Z_1)
$$

The output layer computes:

$$
Z_2 = W_2A_1 + b_2
$$

$$
A_2 = \operatorname{Softmax}(Z_2)
$$

The output is a probability distribution over the ten digit classes.

### Training

The network is trained using cross-entropy loss and manually implemented backpropagation.

Parameters are updated using mini-batch gradient descent:

$$
W \leftarrow W - \alpha \frac{\partial L}{\partial W}
$$

where $\alpha$ is the learning rate and $L$ is the loss.

## Dataset

The project uses the [MNIST handwritten digit dataset](http://yann.lecun.com/exdb/mnist/).

The dataset contains 70,000 grayscale images of handwritten digits, each with a resolution of 28 × 28 pixels.

The data is divided into:

| Split | Samples |
|---|---:|
| Training | 55,000 |
| Validation | 5,000 |
| Testing | 10,000 |

Training and validation samples are obtained by randomly shuffling the original training set using a fixed random seed (`42`).

The test set is kept separate and used only for final evaluation.

### Data Preprocessing

For the original MNIST dataset:

1. Images are converted to `float32`.
2. Pixel values are normalized to the range `[0, 1]`.
3. Images are flattened into 784-dimensional vectors.
4. Data is transposed into column-oriented batches for matrix operations.

For images drawn in the GUI, an additional preprocessing pipeline is applied:

1. Convert to grayscale.
2. Detect and crop the digit's bounding box.
3. Resize proportionally to fit within a 20 × 20 region.
4. Center the digit on a 28 × 28 black canvas.
5. Normalize pixel values and reshape into a 784 × 1 vector.

## Results

The model was trained for 10 epochs.

| Hyperparameter | Value |
|---|---:|
| Learning rate | 0.1 |
| Batch size | 64 |
| Epochs | 10 |
| Hidden layer size | 128 |
| Optimizer | Mini-batch gradient descent |

### Test Performance

| Metric | Result |
|---|---:|
| Test Loss | 0.0865 |
| Test Accuracy | 97.35% |

The final evaluation was performed on the held-out 10,000-image test set.

## Project Structure

```text
mnist-nn-scratch/
├── assets/
│   └── mnist-demo.gif
├── data/
│   └── raw/
├── models/
├── src/
│   └── mnist_nn/
│       ├── __init__.py
│       ├── dataset.py
│       ├── model.py
│       ├── trainer.py
│       ├── preprocessing.py
│       └── gui.py
├── tests/
├── legacy/
│   └── original_notebook.ipynb
├── train.py
├── pyproject.toml
├── uv.lock
└── README.md
```

### Main Components

- `model.py`: Neural network architecture, forward propagation, backpropagation, loss, and parameter updates.
- `trainer.py`: Mini-batch training loop and evaluation.
- `dataset.py`: MNIST IDX file loading and data preparation.
- `preprocessing.py`: Image preprocessing for handwritten input.
- `gui.py`: Interactive digit recognition interface.
- `train.py`: Training pipeline, final evaluation, and model saving.

## Installation

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Tkinter (usually included with Python; on Ubuntu, it may need to be installed separately).

Clone the repository:

```bash
git clone https://github.com/Aliekhalj/mnist-nn-scratch.git
cd mnist-nn-scratch
```

Install dependencies:

```bash
uv sync
```

On Ubuntu, if Tkinter is unavailable:

```bash
sudo apt install python3-tk
```

### Dataset Setup

Download the four original MNIST IDX gzip files from the [official MNIST dataset page](http://yann.lecun.com/exdb/mnist/):

- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

Place all four files inside:

```text
data/raw/
```

The raw dataset is not included in the repository.

## Usage

### Train the Network

From the repository root:

```bash
PYTHONPATH=src uv run python train.py
```

The training script loads the dataset, prepares the training and validation splits, trains the network, evaluates it on the test set, and saves the trained weights.

The model is saved to:

```text
models/mnist_model.npz
```

### Launch the GUI

After training:

```bash
PYTHONPATH=src uv run python -m mnist_nn.gui
```

Draw a digit using your mouse. The application displays the predicted digit, its confidence, and the probability distribution across all ten classes.

## Technologies

- **Python** — Main programming language.
- **NumPy** — Neural network implementation and numerical computations.
- **Pillow** — Image processing and preprocessing.
- **Tkinter** — Graphical user interface.
- **Matplotlib** — Data visualization.
- **uv** — Python dependency and project management.

## Limitations and Future Improvements

Potential directions for extending this project:

- Implement alternative optimization algorithms such as Adam.
- Experiment with different network architectures and hyperparameters.
- Compare the fully connected network against convolutional neural networks.
- Improve input preprocessing and robustness to different handwriting styles.
- Add more detailed training visualizations.

---

**Built as a learning project to understand the fundamentals of neural networks, gradient-based optimization, and handwritten digit classification from first principles.**