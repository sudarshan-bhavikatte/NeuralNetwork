#include "../include/matrix.h"
#include <stdexcept>
#include <iomanip>
#include <algorithm>

// Constructors
Matrix::Matrix() : m_rows(0), m_cols(0) {}

Matrix::Matrix(int rows, int cols) : m_rows(rows), m_cols(cols) {
    resize(rows, cols);
}

Matrix::Matrix(int rows, int cols, float value) : m_rows(rows), m_cols(cols) {
    resize(rows, cols);
    fill(value);
}

Matrix::Matrix(const std::vector<std::vector<float>>& data) {
    if (data.empty()) {
        m_rows = m_cols = 0;
        return;
    }
    
    m_rows = data.size();
    m_cols = data[0].size();
    m_data = data;
}

Matrix::Matrix(const std::vector<float>& vec, bool is_column) {
    if (is_column) {
        m_rows = vec.size();
        m_cols = 1;
        resize(m_rows, m_cols);
        for (int i = 0; i < m_rows; ++i) {
            m_data[i][0] = vec[i];
        }
    } else {
        m_rows = 1;
        m_cols = vec.size();
        resize(m_rows, m_cols);
        m_data[0] = vec;
    }
}

// Element access
float& Matrix::operator()(int row, int col) {
    if (row < 0 || row >= m_rows || col < 0 || col >= m_cols) {
        throw std::out_of_range("Matrix index out of bounds");
    }
    return m_data[row][col];
}

const float& Matrix::operator()(int row, int col) const {
    if (row < 0 || row >= m_rows || col < 0 || col >= m_cols) {
        throw std::out_of_range("Matrix index out of bounds");
    }
    return m_data[row][col];
}

std::vector<float>& Matrix::operator[](int row) {
    if (row < 0 || row >= m_rows) {
        throw std::out_of_range("Matrix row index out of bounds");
    }
    return m_data[row];
}

const std::vector<float>& Matrix::operator[](int row) const {
    if (row < 0 || row >= m_rows) {
        throw std::out_of_range("Matrix row index out of bounds");
    }
    return m_data[row];
}

// Matrix operations
Matrix Matrix::operator+(const Matrix& other) const {
    if (m_rows != other.m_rows || m_cols != other.m_cols) {
        throw std::invalid_argument("Matrix dimensions must match for addition");
    }
    
    Matrix result(m_rows, m_cols);
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            result.m_data[i][j] = m_data[i][j] + other.m_data[i][j];
        }
    }
    return result;
}

Matrix Matrix::operator-(const Matrix& other) const {
    if (m_rows != other.m_rows || m_cols != other.m_cols) {
        throw std::invalid_argument("Matrix dimensions must match for subtraction");
    }
    
    Matrix result(m_rows, m_cols);
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            result.m_data[i][j] = m_data[i][j] - other.m_data[i][j];
        }
    }
    return result;
}

Matrix Matrix::operator*(const Matrix& other) const {
    if (m_cols != other.m_rows) {
        throw std::invalid_argument("Matrix dimensions incompatible for multiplication");
    }
    
    Matrix result(m_rows, other.m_cols, 0.0f);
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < other.m_cols; ++j) {
            for (int k = 0; k < m_cols; ++k) {
                result.m_data[i][j] += m_data[i][k] * other.m_data[k][j];
            }
        }
    }
    return result;
}

Matrix Matrix::operator*(float scalar) const {
    Matrix result(m_rows, m_cols);
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            result.m_data[i][j] = m_data[i][j] * scalar;
        }
    }
    return result;
}

Matrix& Matrix::operator+=(const Matrix& other) {
    *this = *this + other;
    return *this;
}

Matrix& Matrix::operator-=(const Matrix& other) {
    *this = *this - other;
    return *this;
}

Matrix& Matrix::operator*=(float scalar) {
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            m_data[i][j] *= scalar;
        }
    }
    return *this;
}

// Matrix functions
Matrix Matrix::transpose() const {
    Matrix result(m_cols, m_rows);
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            result.m_data[j][i] = m_data[i][j];
        }
    }
    return result;
}

Matrix Matrix::hadamard(const Matrix& other) const {
    if (m_rows != other.m_rows || m_cols != other.m_cols) {
        throw std::invalid_argument("Matrix dimensions must match for Hadamard product");
    }
    
    Matrix result(m_rows, m_cols);
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            result.m_data[i][j] = m_data[i][j] * other.m_data[i][j];
        }
    }
    return result;
}

void Matrix::fill(float value) {
    for (int i = 0; i < m_rows; ++i) {
        std::fill(m_data[i].begin(), m_data[i].end(), value);
    }
}

void Matrix::randomize(float min, float max) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(min, max);
    
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            m_data[i][j] = dis(gen);
        }
    }
}

// Conversion functions
std::vector<float> Matrix::to_vector() const {
    std::vector<float> result;
    result.reserve(m_rows * m_cols);
    
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            result.push_back(m_data[i][j]);
        }
    }
    return result;
}

std::vector<std::vector<float>> Matrix::to_2d_vector() const {
    return m_data;
}

// Utility functions
void Matrix::print() const {
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            std::cout << std::setw(8) << std::fixed << std::setprecision(4) << m_data[i][j] << " ";
        }
        std::cout << std::endl;
    }
}

Matrix Matrix::apply(std::function<float(float)> func) const {
    Matrix result(m_rows, m_cols);
    for (int i = 0; i < m_rows; ++i) {
        for (int j = 0; j < m_cols; ++j) {
            result.m_data[i][j] = func(m_data[i][j]);
        }
    }
    return result;
}

// Static utility functions
Matrix Matrix::from_vector(const std::vector<float>& vec, bool is_column) {
    return Matrix(vec, is_column);
}

Matrix Matrix::zeros(int rows, int cols) {
    return Matrix(rows, cols, 0.0f);
}

Matrix Matrix::ones(int rows, int cols) {
    return Matrix(rows, cols, 1.0f);
}

Matrix Matrix::random(int rows, int cols, float min, float max) {
    Matrix result(rows, cols);
    result.randomize(min, max);
    return result;
}

// Private functions
void Matrix::resize(int rows, int cols) {
    m_data.resize(rows);
    for (int i = 0; i < rows; ++i) {
        m_data[i].resize(cols);
    }
}

// Non-member operators
Matrix operator*(float scalar, const Matrix& matrix) {
    return matrix * scalar;
}

std::ostream& operator<<(std::ostream& os, const Matrix& matrix) {
    for (int i = 0; i < matrix.rows(); ++i) {
        for (int j = 0; j < matrix.cols(); ++j) {
            os << std::setw(8) << std::fixed << std::setprecision(4) << matrix(i, j) << " ";
        }
        if (i < matrix.rows() - 1) {
            os << std::endl;
        }
    }
    return os;
}