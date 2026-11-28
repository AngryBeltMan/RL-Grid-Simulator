// include/la.h
#pragma once
#include <common.h>
typedef struct {
    size_t columnLen; // Number of columns in a row
    size_t nElements; // Number of elements
    double *elements;
} matrix_t;

// m - rows
// n - columns
matrix_t matrixNew(size_t m, size_t n);

// Creates a new nueral network with random values between [-0.5, 0.5]
matrix_t matrixNewRand(size_t m, size_t n);

void matrixFree(matrix_t matrix);

// m - row
// n - column
double matrixIndex(matrix_t matrix, size_t m, size_t n);

size_t getArrayIndex(matrix_t matrix, size_t m, size_t n);

// Element wise multiplication
void matrixElementMultiplication(matrix_t m1, matrix_t m2, matrix_t out);

// (A^T)x, where A is a matrix and x is a vector
void matrixATransposeX(matrix_t A, matrix_t x, matrix_t out);

void matrixScale(matrix_t matrix, double scalar);

void matrixAdd(matrix_t m1, matrix_t m2, matrix_t out);

double matrixMaxV(matrix_t finalOutputLayer);

// Finds the flattened 1d index that corresponds to the highest value in the matrix.
// If multiple entries share a maximum value, then the earliest entry is used.
size_t matrixMaxVIndex(matrix_t matrix);

void matrixTranspose(matrix_t *matrix);

void matrixPrint(matrix_t matrix);

// Does matrix multiplication lm x rm with dimension (m x n) (n x k).
void matrixMultiplication(matrix_t lhs, matrix_t rhs, matrix_t output);

