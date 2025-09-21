#include <iostream>
#include <vector>
#include <numeric>
#include <map>
#include "../include/neural_network.h"

int main(int argc, char* argv[]) {
    std::cout << "Matrix-based Neural Network with Backpropagation in C++" << std::endl;
    
    // Load and preprocess data
    std::vector<std::vector<float>> csv_data = load_csv_data("data/seeds_dataset.csv");
    
    // Normalize output labels (convert to 0-based indexing)
    std::map<int, int> label_map;
    int index = 0;
    for (auto& row : csv_data) {
        int original_label = static_cast<int>(row.back());
        auto result = label_map.insert({original_label, index});
        row.back() = static_cast<float>(result.first->second);
        if (result.second) {
            index++;
        }
    }
    
    // Network parameters
    int n_folds = 5;
    float l_rate = 0.3f;
    int n_epoch = 500;
    int n_hidden = 5;
    
    // Evaluate network using cross-validation
    std::vector<float> scores = evaluate_network(csv_data, n_folds, l_rate, n_epoch, n_hidden);
    
    // Calculate mean accuracy
    float mean_accuracy = std::accumulate(scores.begin(), scores.end(), 0.0f) / scores.size();
    std::cout << "\nCross-validation scores: ";
    for (float score : scores) {
        std::cout << score << "% ";
    }
    std::cout << "\nMean accuracy: " << mean_accuracy << "%" << std::endl;
    
    return 0;
}

// Alternative main function for testing with small dataset
/*
int main(int argc, char* argv[]) {
    std::cout << "Matrix Neural Network - Small Dataset Test" << std::endl;
    
    // Small test dataset
    std::vector<std::vector<float>> test_data = {
        {2.7810836f,     2.550537003f,    0},
        {1.465489372f,   2.362125076f,    0},
        {3.396561688f,   4.400293529f,    0},
        {1.38807019f,    1.850220317f,    0},
        {3.06407232f,    3.005305973f,    0},
        {7.627531214f,   2.759262235f,    1},
        {5.332441248f,   2.088626775f,    1},
        {6.922596716f,   1.77106367f,     1},
        {8.675418651f,   -0.242068655f,   1},
        {7.673756466f,   3.508563011f,    1}
    };
    
    // Network parameters
    int n_inputs = 2;
    int n_hidden = 2;
    int n_outputs = 2;
    float learn_rate = 0.4f;
    int epochs = 50;
    
    // Create and train network
    MatrixNeuralNetwork network;
    network.initialize_network(n_inputs, n_hidden, n_outputs);
    network.train(test_data, learn_rate, epochs, n_outputs);
    
    // Display network
    network.display_network();
    
    // Test predictions
    std::cout << "\n[Predictions]" << std::endl;
    for (const auto& row : test_data) {
        int prediction = network.predict(row);
        std::cout << "\t[>] Expected=" << static_cast<int>(row.back()) 
                  << ", Got=" << prediction << std::endl;
    }
    
    return 0;
}
*/