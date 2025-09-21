#include "../include/neural_network.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>

MatrixNeuralNetwork::MatrixNeuralNetwork()
    : n_inputs(0), n_hidden(0), n_outputs(0) {}

MatrixNeuralNetwork::~MatrixNeuralNetwork() {}

void MatrixNeuralNetwork::initialize_network(int inputs, int hidden,
                                             int outputs) {
  n_inputs = inputs;
  n_hidden = hidden;
  n_outputs = outputs;

  // Initialize weight matrices with random values
  weights_input_hidden = Matrix::random(n_inputs, n_hidden, 0.0f, 1.0f);
  weights_hidden_output = Matrix::random(n_hidden, n_outputs, 0.0f, 1.0f);

  // Initialize biases with random values
  bias_hidden = Matrix::random(n_hidden, 1, 0.0f, 1.0f);
  bias_output = Matrix::random(n_outputs, 1, 0.0f, 1.0f);

  // Initialize activations and deltas
  hidden_activations = Matrix::zeros(n_hidden, 1);
  output_activations = Matrix::zeros(n_outputs, 1);
  hidden_deltas = Matrix::zeros(n_hidden, 1);
  output_deltas = Matrix::zeros(n_outputs, 1);
}

Matrix MatrixNeuralNetwork::sigmoid(const Matrix &x) {
  return x.apply([](float val) { return 1.0f / (1.0f + std::exp(-val)); });
}

Matrix MatrixNeuralNetwork::sigmoid_derivative(const Matrix &x) {
  return x.apply([](float val) { return val * (1.0f - val); });
}

Matrix MatrixNeuralNetwork::forward_propagate(const Matrix &inputs) {
  // Calculate hidden layer activations: W^T * inputs + bias
  hidden_activations = weights_input_hidden.transpose() * inputs + bias_hidden;

  // Apply sigmoid activation to hidden layer
  hidden_activations = sigmoid(hidden_activations);

  // Calculate output layer activations: W^T * hidden + bias
  output_activations =
      weights_hidden_output.transpose() * hidden_activations + bias_output;

  // Apply sigmoid activation to output layer
  output_activations = sigmoid(output_activations);

  return output_activations;
}

void MatrixNeuralNetwork::backward_propagate(const Matrix &expected) {
  // Calculate output layer deltas: (expected - output) * sigmoid'(output)
  Matrix output_error = expected - output_activations;
  Matrix output_derivatives = sigmoid_derivative(output_activations);
  output_deltas = output_error.hadamard(output_derivatives);

  // Calculate hidden layer deltas: W * output_deltas * sigmoid'(hidden)
  Matrix hidden_error = weights_hidden_output * output_deltas;
  Matrix hidden_derivatives = sigmoid_derivative(hidden_activations);
  hidden_deltas = hidden_error.hadamard(hidden_derivatives);
}

void MatrixNeuralNetwork::update_weights(const Matrix &inputs, float l_rate) {
  // Update weights between hidden and output layers: W += lr * hidden *
  // output_deltas^T
  Matrix hidden_output_gradient =
      hidden_activations * output_deltas.transpose();
  weights_hidden_output += hidden_output_gradient * l_rate;

  // Update output layer biases: bias += lr * deltas
  bias_output += output_deltas * l_rate;

  // Update weights between input and hidden layers: W += lr * inputs *
  // hidden_deltas^T
  Matrix input_hidden_gradient = inputs * hidden_deltas.transpose();
  weights_input_hidden += input_hidden_gradient * l_rate;

  // Update hidden layer biases: bias += lr * deltas
  bias_hidden += hidden_deltas * l_rate;
}

void MatrixNeuralNetwork::train(
    const std::vector<std::vector<float>> &training_data, float l_rate,
    int n_epochs, int n_outputs_param) {
  for (int epoch = 0; epoch < n_epochs; ++epoch) {
    float sum_error = 0.0f;

    for (const auto &row : training_data) {
      // Extract input (all except last element) and convert to Matrix
      std::vector<float> input_vec(row.begin(), row.end() - 1);
      Matrix inputs(input_vec, true); // Column vector

      // Forward propagation
      Matrix outputs = forward_propagate(inputs);

      // Create expected output vector (one-hot encoding)
      std::vector<float> expected_vec(n_outputs, 0.0f);
      expected_vec[static_cast<int>(row.back())] = 1.0f;
      Matrix expected(expected_vec, true); // Column vector

      // Calculate error
      Matrix error = expected - outputs;
      for (int i = 0; i < n_outputs; ++i) {
        sum_error += std::pow(error(i, 0), 2);
      }

      // Backward propagation
      backward_propagate(expected);

      // Update weights
      update_weights(inputs, l_rate);
    }

    std::cout << "[>] epoch=" << epoch << ", l_rate=" << l_rate
              << ", error=" << sum_error << std::endl;
  }
}

int MatrixNeuralNetwork::predict(const std::vector<float> &input) {
  // Extract input (all except last element if it exists)
  std::vector<float> input_vec;
  if (input.size() > static_cast<size_t>(n_inputs)) {
    input_vec = std::vector<float>(input.begin(), input.begin() + n_inputs);
  } else {
    input_vec = input;
  }

  Matrix inputs(input_vec, true); // Column vector
  Matrix outputs = forward_propagate(inputs);

  // Find index of maximum output
  int max_index = 0;
  float max_value = outputs(0, 0);
  for (int i = 1; i < n_outputs; ++i) {
    if (outputs(i, 0) > max_value) {
      max_value = outputs(i, 0);
      max_index = i;
    }
  }

  return max_index;
}

void MatrixNeuralNetwork::display_network() {
  std::cout << "[Matrix Neural Network]" << std::endl;
  std::cout << "Inputs: " << n_inputs << ", Hidden: " << n_hidden
            << ", Outputs: " << n_outputs << std::endl;

  std::cout << "\nInput-Hidden Weights:" << std::endl;
  std::cout << weights_input_hidden << std::endl;

  std::cout << "\nHidden-Output Weights:" << std::endl;
  std::cout << weights_hidden_output << std::endl;

  std::cout << "\nHidden Biases:" << std::endl;
  std::cout << bias_hidden.transpose() << std::endl;

  std::cout << "\nOutput Biases:" << std::endl;
  std::cout << bias_output.transpose() << std::endl;
}
// Utility functions implementation
std::vector<std::vector<float>> load_csv_data(const std::string &filename) {
  std::ifstream file(filename);
  std::vector<std::vector<float>> data;
  std::string line;
  std::vector<float> mins, maxs;
  bool first = true;

  while (std::getline(file, line)) {
    std::vector<float> row;
    std::stringstream ss(line);
    std::string cell;

    while (std::getline(ss, cell, ',')) {
      row.push_back(std::stof(cell));
    }

    // Track min/max for normalization
    if (first) {
      mins = row;
      maxs = row;
      first = false;
    } else {
      for (size_t i = 0; i < row.size(); ++i) {
        mins[i] = std::min(mins[i], row[i]);
        maxs[i] = std::max(maxs[i], row[i]);
      }
    }

    data.push_back(row);
  }

  // Normalize data (except last column)
  for (auto &row : data) {
    for (size_t i = 0; i < row.size() - 1; ++i) {
      if (maxs[i] != mins[i]) {
        row[i] = (row[i] - mins[i]) / (maxs[i] - mins[i]);
      }
    }
  }

  return data;
}

std::vector<float> evaluate_network(std::vector<std::vector<float>> dataset,
                                    int n_folds, float l_rate, int n_epoch,
                                    int n_hidden) {
  std::vector<float> scores;
  size_t fold_size = dataset.size() / n_folds;

  // Shuffle dataset
  std::random_device rd;
  std::mt19937 g(rd());
  std::shuffle(dataset.begin(), dataset.end(), g);

  // Create folds
  for (int fold = 0; fold < n_folds; ++fold) {
    // Split data into train and test
    std::vector<std::vector<float>> test_set(dataset.begin() + fold * fold_size,
                                             dataset.begin() +
                                                 (fold + 1) * fold_size);
    std::vector<std::vector<float>> train_set;

    // Add all other folds to training set
    for (int i = 0; i < n_folds; ++i) {
      if (i != fold) {
        size_t start = i * fold_size;
        size_t end = (i + 1) * fold_size;
        train_set.insert(train_set.end(), dataset.begin() + start,
                         dataset.begin() + end);
      }
    }

    // Get number of unique outputs
    std::set<int> unique_outputs;
    for (const auto &row : train_set) {
      unique_outputs.insert(static_cast<int>(row.back()));
    }
    int n_outputs = unique_outputs.size();
    int n_inputs = train_set[0].size() - 1;

    // Create and train network
    MatrixNeuralNetwork network;
    network.initialize_network(n_inputs, n_hidden, n_outputs);
    network.train(train_set, l_rate, n_epoch, n_outputs);

    // Test network
    std::vector<int> expected, predicted;
    for (const auto &row : test_set) {
      expected.push_back(static_cast<int>(row.back()));
      predicted.push_back(network.predict(row));
    }

    scores.push_back(accuracy_metric(expected, predicted));
  }

  return scores;
}

float accuracy_metric(const std::vector<int> &expected,
                      const std::vector<int> &predicted) {
  int correct = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] == predicted[i]) {
      correct++;
    }
  }
  return static_cast<float>(correct * 100.0f / expected.size());
}