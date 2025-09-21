#pragma once

// Neural Network Configuration
namespace Config {
    // Default network parameters
    constexpr int DEFAULT_HIDDEN_NEURONS = 5;
    constexpr float DEFAULT_LEARNING_RATE = 0.3f;
    constexpr int DEFAULT_EPOCHS = 500;
    constexpr int DEFAULT_FOLDS = 5;
    
    // Matrix initialization
    constexpr float WEIGHT_INIT_MIN = 0.0f;
    constexpr float WEIGHT_INIT_MAX = 1.0f;
    
    // Display settings
    constexpr int MATRIX_PRECISION = 4;
    constexpr int MATRIX_WIDTH = 8;
    
    // File paths
    constexpr const char* DEFAULT_DATASET = "data/seeds_dataset.csv";
}