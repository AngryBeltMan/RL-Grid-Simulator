// src/model-free/nn.c
#include "la.h"
#include <model-free/nn.h>
#include <string.h>

double leakyReLu(double x) {
    return x > 0 ? x : 0.01 * x;
}

double leakyReLuDerivative(double o) {
    return o > 0 ? 1 : 0.01;
}


nn_layer_t NNLAYER_newRand(size_t in, size_t out, double (*activation)(double x), double (*activationDerivative)(double activationOut)) {
    matrix_t weights = matrixNewRand(out, in);
    matrix_t biases = matrixNew(out, 1); // Biases start at 0
    matrix_t outputCache = matrixNew(out, 1);

    nn_layer_t layer = (nn_layer_t) {
        .weights = weights,
        .biases = biases,
        .outputCache = outputCache,
        .activation = activation,
        .activationDerivative = activationDerivative

    };
    return layer;
}

void NNLAYER_evaluate(nn_layer_t layer, matrix_t input, matrix_t output) {
    matrixMultiplication(layer.weights, input, output);
    matrixAdd(output, layer.biases, output);
    // Apply activation function on all of the outputs
    if (layer.activation) {
        for (int i = 0; i < output.nElements; i++) {
            output.elements[i] = layer.activation(output.elements[i]);
        }
    }
}
nn_t NN_new(size_t *layerSizes, size_t nLayerSizes, double (*activation)(double), double (*activationDerivative)(double)) {
    assert(layerSizes && nLayerSizes >= 3); // NN needs to have atleast 3 layer sizes First, for the number of inputs. Second, for at least one hidden layer. Fourth, for the number of outputs.
    nn_layer_t *layers = malloc(sizeof(nn_layer_t) * (nLayerSizes - 1));
    for (size_t layer = 0; layer < nLayerSizes - 1; layer++) {
        // First argument in, second out
        layers[layer] = NNLAYER_newRand(layerSizes[layer], layerSizes[layer + 1], activation,  activationDerivative);
    }
    // Last layer will get no activation function
    layers[nLayerSizes - 2].activation = NULL;
    layers[nLayerSizes - 2].activationDerivative = NULL;
    return (nn_t) {
        .layers = layers,
        .nLayers = nLayerSizes - 1,
    };
}

void NN_writeWeights(nn_t from, nn_t to) {
    assert(from.nLayers == to.nLayers);
    for (size_t layer = 0; layer < from.nLayers; layer++) {
        nn_layer_t fromLayer = from.layers[layer];
        nn_layer_t toLayer = to.layers[layer];
        assert(fromLayer.weights.nElements == toLayer.weights.nElements);
        assert(fromLayer.weights.columnLen == toLayer.weights.columnLen);
        assert(fromLayer.biases.nElements == toLayer.biases.nElements);
        assert(fromLayer.biases.columnLen == toLayer.biases.columnLen);
        memcpy(toLayer.weights.elements, fromLayer.weights.elements, sizeof(double) * fromLayer.weights.nElements);
        memcpy(toLayer.biases.elements, fromLayer.biases.elements, sizeof(double) * fromLayer.biases.nElements);
    }
}

void NN_evaluate(nn_t nn, matrix_t input) {
    NNLAYER_evaluate(nn.layers[0], input, nn.layers[0].outputCache);
    for (int iLayer = 1; iLayer < nn.nLayers; iLayer++) { // Evaluate through the hidden layers
        NNLAYER_evaluate(nn.layers[iLayer], nn.layers[iLayer - 1].outputCache, nn.layers[iLayer].outputCache);
    }
}
