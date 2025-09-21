#pragma once
#include <vector>
#include <iostream>
#include <random>
#include <functional>

class Matrix {
public:
    // Constructors
    Matrix();
    Matrix(int rows, int cols);
    Matrix(int rows, int cols, float value);
    Matrix(const std::vector<std::vector<float>>& data);
    Matrix(const std::vector<float>& vec, bool is_column = true);
    
    // Basic operations
    int rows() const { return m_rows; }
    int cols() const { return m_cols; }
    
    // Element access
    float& operator()(int row, int col);
    const float& operator()(int row, int col) const;
    std::vector<float>& operator[](int row);
    const std::vector<float>& operator[](int row) const;
    
    // Matrix operations
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix operator*(float scalar) const;
    Matrix& operator+=(const Matrix& other);
    Matrix& operator-=(const Matrix& other);
    Matrix& operator*=(float scalar);
    
    // Matrix functions
    Matrix transpose() const;
    Matrix hadamard(const Matrix& other) const;  // Element-wise multiplication
    void fill(float value);
    void randomize(float min = 0.0f, float max = 1.0f);
    
    // Conversion functions
    std::vector<float> to_vector() const;
    std::vector<std::vector<float>> to_2d_vector() const;
    
    // Utility functions
    void print() const;
    Matrix apply(std::function<float(float)> func) const;
    
    // Static utility functions
    static Matrix from_vector(const std::vector<float>& vec, bool is_column = true);
    static Matrix zeros(int rows, int cols);
    static Matrix ones(int rows, int cols);
    static Matrix random(int rows, int cols, float min = 0.0f, float max = 1.0f);
    
private:
    std::vector<std::vector<float>> m_data;
    int m_rows;
    int m_cols;
    
    void resize(int rows, int cols);
};

// Non-member operators
Matrix operator*(float scalar, const Matrix& matrix);
std::ostream& operator<<(std::ostream& os, const Matrix& matrix);