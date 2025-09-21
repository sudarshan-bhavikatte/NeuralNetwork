# Neural Network with Matrix Operations

A C++ implementation of a neural network using custom matrix operations for backpropagation learning.

## Project Structure

```
neural-network/
├── src/                    # Source files
│   ├── main.cpp           # Main program entry point
│   ├── neural_network.cpp # Neural network implementation
│   └── matrix.cpp         # Matrix operations implementation
├── include/               # Header files
│   ├── neural_network.h   # Neural network class definition
│   └── matrix.h           # Matrix class definition
├── data/                  # Dataset files
│   └── seeds_dataset.csv  # Seeds classification dataset
├── build/                 # Build artifacts (created during compilation)
├── Makefile              # Build configuration
└── README.md             # This file
```

## Features

- **Custom Matrix Class**: Full-featured matrix operations including:
  - Basic arithmetic (addition, subtraction, multiplication)
  - Element-wise operations (Hadamard product)
  - Matrix transpose
  - Function application (for activation functions)
  - Random initialization and utility functions

- **Neural Network**: 
  - Configurable architecture (input, hidden, output layers)
  - Sigmoid activation function
  - Backpropagation learning algorithm
  - Cross-validation evaluation

## Building and Running

### Prerequisites
- C++17 compatible compiler (g++, clang++)
- Make utility

### Build Commands

```bash
# Build the project
make

# Build and run
make run

# Clean build artifacts
make clean

# Debug build with symbols
make debug

# Optimized release build
make release

# Show help
make help
```

### Manual Compilation
```bash
g++ -std=c++17 -Wall -Wextra -O2 -Iinclude -o build/neural_network src/*.cpp
```

## Usage

The program will:
1. Load the seeds dataset from `data/seeds_dataset.csv`
2. Normalize the input features
3. Perform 5-fold cross-validation
4. Train neural networks with backpropagation
5. Display accuracy results

### Configuration
You can modify the network parameters in `src/main.cpp`:
- `n_folds`: Number of cross-validation folds
- `l_rate`: Learning rate
- `n_epoch`: Number of training epochs
- `n_hidden`: Number of hidden layer neurons

## Dataset

The included seeds dataset contains measurements of wheat kernels with 3 classes:
- 7 input features (area, perimeter, compactness, etc.)
- 3 output classes (different wheat varieties)

## Architecture

The neural network uses a simple 3-layer architecture:
- Input layer: 7 neurons (features)
- Hidden layer: 5 neurons (configurable)
- Output layer: 3 neurons (classes)

## Matrix Operations

The Matrix class provides efficient operations for:
- Forward propagation: `output = sigmoid(W^T * input + bias)`
- Backward propagation: `delta = error ⊙ sigmoid'(activation)`
- Weight updates: `W += learning_rate * input * delta^T`

Where ⊙ represents element-wise multiplication (Hadamard product).