// src/la.c
#include <la.h>
static void matrixSanityCheck(matrix_t matrix) {
    assert(matrix.elements && matrix.nElements % matrix.columnLen == 0);
}

static inline size_t rows(matrix_t matrix) {
    return matrix.nElements / matrix.columnLen;
}

// Converts the 2d matrix coordinate into the corresponding 1-d array index.
size_t getArrayIndex(matrix_t matrix, size_t m, size_t n) {
    matrixSanityCheck(matrix);
    assert(m * matrix.columnLen + n < matrix.nElements);
    assert(n < matrix.columnLen);
    return m * matrix.columnLen + n;
}

matrix_t matrixNew(size_t m, size_t n) {
    double *elements = calloc(sizeof(double), m * n);
    assert(elements);
    return (matrix_t) {
        .columnLen = n,
        .nElements = m * n,
        .elements = elements,
    };
}

matrix_t matrixNewRand(size_t m, size_t n) {
    matrix_t matrix = matrixNew(m, n);
    int32_t v;
    for (int i = 0; i < matrix.nElements; i++) {
        RAND_bytes((uint8_t *)&v, sizeof(int32_t));
        matrix.elements[i] = ((double)v / INT32_MAX) / 2;
    }
    return matrix;
}

void matrixFree(matrix_t matrix) {
    free(matrix.elements);
}

double matrixIndex(matrix_t matrix, size_t m, size_t n) {
    return matrix.elements[getArrayIndex(matrix, m, n)];
}


void matrixElementMultiplication(matrix_t m1, matrix_t m2, matrix_t out) {
    matrixSanityCheck(m1);
    matrixSanityCheck(m2);
    matrixSanityCheck(out);

    assert(m1.nElements == m2.nElements && m1.nElements == out.nElements);
    for (int i = 0; i < m1.nElements; i++) {
        out.elements[i] = m1.elements[i] * m2.elements[i];
    }
}

// (A^T)x, where A is a matrix and x is a vector
void matrixATransposeX(matrix_t A, matrix_t x, matrix_t out) {
    matrixSanityCheck(A);
    matrixSanityCheck(x);
    matrixSanityCheck(out);
    // Check dimensions: (m x n)^T (m x 1) = (n x 1)
    assert(A.columnLen == rows(out)); // n
    assert(rows(A) == rows(x)); // m
    assert(x.columnLen == 1 && out.columnLen == 1); // 1

    for (int iRows = 0; iRows < rows(out); iRows++) {
        double value = 0;
        for (int inner = 0; inner < rows(A); inner++) {
            value += matrixIndex(A, inner, iRows) * matrixIndex(x, inner, 0);
        }
        out.elements[getArrayIndex(out, iRows, 0)] = value;
    }
}

void matrixScale(matrix_t matrix, double scalar) {
    matrixSanityCheck(matrix);
    for (int i = 0; i < matrix.nElements; i++) {
        matrix.elements[i] *= scalar;
    }
}

void matrixAdd(matrix_t m1, matrix_t m2, matrix_t out) {
    matrixSanityCheck(m1);
    matrixSanityCheck(m2);
    matrixSanityCheck(out);

    assert(m1.nElements == m2.nElements && m1.nElements == out.nElements);
    for (int i = 0; i < m1.nElements; i++) {
        out.elements[i] = m1.elements[i] + m2.elements[i];
    }
}
double matrixMaxV(matrix_t matrix) {
    matrixSanityCheck(matrix);
    double maxV = matrix.elements[0];
    for (action_t i = 1; i < matrix.nElements; i++) {
        if (matrix.elements[i] > maxV) {
            maxV = matrix.elements[i];
        }
    }
    return maxV;
}

size_t matrixMaxVIndex(matrix_t matrix) {
    matrixSanityCheck(matrix);
    size_t iMaxV = 0;
    for (action_t i = 1; i < matrix.nElements; i++) {
        if (matrix.elements[i] > matrix.elements[iMaxV]) {
            iMaxV = i;
        }
    }
    return iMaxV;
}

void matrixTranspose(matrix_t *matrix) {
    assert(NULL && "TODO");
    // matrix->columnLen = matrix.
}

void matrixPrint(matrix_t matrix) {
    matrixSanityCheck(matrix);
    for (int iRows = 0; iRows < matrix.nElements / matrix.columnLen; iRows++) {
        for (int iCol = 0; iCol < matrix.columnLen; iCol++) {
            printf("%f ", matrixIndex(matrix, iRows, iCol));
        }
        printf("\n");
    }
}

// Does matrix multiplication lm x rm with dimension (m x n) (n x k).
void matrixMultiplication(matrix_t lhs, matrix_t rhs, matrix_t output) {
    matrixSanityCheck(lhs);
    matrixSanityCheck(rhs);
    matrixSanityCheck(output);

    // Dimensions of matricies should match (m x n) (n x k) = (m x k)
    assert(rows(lhs) == rows(output)); // m
    assert(lhs.columnLen == rows(rhs)); // n
    assert(rhs.columnLen == output.columnLen); // k

    for (size_t iRows = 0; iRows < rows(output); iRows++) {
        for (size_t iCols = 0; iCols < output.columnLen; iCols++) {
            double result = 0;
            for (size_t inner = 0; inner < lhs.columnLen; inner++) {
                result += matrixIndex(lhs, iRows, inner) * matrixIndex(rhs, inner, iCols);
            }
            output.elements[getArrayIndex(output, iRows, iCols)] = result;
        }
    }
}
