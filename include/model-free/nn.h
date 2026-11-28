// model-free/nn.h
#pragma once
#include <common.h>
#include <model-free/sarsa/sarsa.h>
#include <string.h>
#include <la.h>

typedef struct {
    matrix_t weights;
    matrix_t biases; // Vector matrix
    matrix_t outputCache;
    double (*activation)(double x);
    double (*activationDerivative)(double activationOut); // Derivative of activation function, in terms of the activation function output, activationOut.
} nn_layer_t;

typedef struct {
    nn_layer_t *layers;
    size_t nLayers;
} nn_t;

double leakyReLu(double x);

double leakyReLuDerivative(double o);

// Function to contrain the td error to a certain range (often [-1, 1]) to prevent exploading gradients. By default, td errors will be clipped from [-1, 1]. Pass a custom function or use NULL for a non default clipping function or no clipping. Only the main's NN clipping function will be used.
double defaultTDClipping(double tdError);

nn_layer_t NNLAYER_newRand(size_t in, size_t out, double (*activation)(double x), double (*activationDerivative)(double activationOut));

void NNLAYER_evaluate(nn_layer_t layer, matrix_t input, matrix_t output);

nn_t NN_new(size_t *layerSizes, size_t nLayerSizes, double (*activation)(double), double (*activationDerivative)(double));

void NN_evaluate(nn_t nn, matrix_t input);

// No copying, writes the weights and biases of one nn into another nn, output cache and activation function/derivative remain untouched. NN's dimensions must match.
void NN_writeWeights(nn_t from, nn_t to);
