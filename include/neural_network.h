#pragma once
#include <vector>
#include <string>
#include "matrix.h"

class MatrixNeuralNetwork {
public:
    MatrixNeuralNetwork();
    ~MatrixNeuralNetwork();
    
    void initialize_network(int n_inputs, int n_hidden, int n_outputs);
    void train(const std::vector<std::vector<float>>& training_data, float l_rate, int n_epochs, int n_outputs);
    int predict(const std::vector<float>& input);
    void display_network();
    
private:
    // Activation functions
    Matrix sigmoid(const Matrix& x);
    Matrix sigmoid_derivative(const Matrix& x);
    
    // Network operations
    Matrix forward_propagate(const Matrix& inputs);
    void backward_propagate(const Matrix& expected);
    void update_weights(const Matrix& inputs, float l_rate);
    
    // Network structure
    Matrix weights_input_hidden;   // Input to hidden layer weights
    Matrix weights_hidden_output;  // Hidden to output layer weights
    Matrix bias_hidden;            // Hidden layer biases
    Matrix bias_output;            // Output layer biases
    
    // Activations and deltas for backpropagation
    Matrix hidden_activations;
    Matrix output_activations;
    Matrix hidden_deltas;
    Matrix output_deltas;
    
    int n_inputs;
    int n_hidden;
    int n_outputs;
};

// Utility functions
std::vector<std::vector<float>> load_csv_data(const std::string& filename);
std::vector<float> evaluate_network(std::vector<std::vector<float>> dataset, int n_folds, float l_rate, int n_epoch, int n_hidden);
float accuracy_metric(const std::vector<int>& expected, const std::vector<int>& predicted);