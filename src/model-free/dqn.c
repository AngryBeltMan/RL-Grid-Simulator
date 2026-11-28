#include <model-free/dqn.h>

static void checkMatrix(matrix_t m, size_t rows, size_t cols) {
    assert(m.elements != NULL);
    assert(rows > 0 && cols > 0);
    assert(m.columnLen == cols);
    assert(m.nElements == rows * cols);
    for (size_t i = 0; i < m.nElements; i++) {
        assert(isfinite(m.elements[i]) && "Neural Network's gradients are likely growing too fast. Consider adjusting the learning rate, tdClipping function, and or rewards.");
    }
}

static void checkNN(nn_t nn) {
    assert(nn.layers != NULL && nn.nLayers > 0);
    size_t nIn = nn.layers[0].weights.columnLen;
    for (size_t i = 0; i < nn.nLayers; i++) {
        nn_layer_t l = nn.layers[i];
        size_t nOut = l.biases.nElements;
        checkMatrix(l.weights, nOut, nIn);
        checkMatrix(l.biases, nOut, 1);
        checkMatrix(l.outputCache, nOut, 1);
        nIn = nOut;
    }
    assert(nIn == N_ACTIONS);
}

double defaultTDClipping(double tdError) {
    return fmax(-1.0, fmin(1.0, tdError));
}

dqn_config_t DQN_defaultConfig() {
    return (dqn_config_t) {
        .learningRate = 0.01,
        .tdClipping = defaultTDClipping
    };
}

void oneHotStateVector(matrix_t vector, uint32_t stateIndex) {
    assert(stateIndex < vector.nElements);
    vector.elements[stateIndex] = 1;
}

void normalizedCoordinateVector(matrix_t vector, uint32_t stateIndex, uint32_t gridWidth, uint32_t gridHeight) {
    assert(vector.nElements == 2);
    assert(stateIndex < gridWidth * gridHeight);
    vector.elements[0] = (double)(stateIndex % gridWidth) / gridWidth; // x
    vector.elements[1] = (double)(stateIndex / gridWidth) / gridHeight; // y
}

void DQN_updateWeights(dqn_config_t config, nn_t mainNN, nn_t targetNN, matrix_t sTInput, action_t aT, matrix_t sPrimeInput, double immReward) {
    checkNN(mainNN);
    checkNN(targetNN);

    nn_layer_t outputLayer = mainNN.layers[mainNN.nLayers - 1];
    NN_evaluate(targetNN, sPrimeInput);

    double maxQ = matrixMaxV(targetNN.layers[targetNN.nLayers - 1].outputCache);
    double target = immReward + DISCOUNT * maxQ;
    NN_evaluate(mainNN, sTInput);

    assert((size_t)aT < N_ACTIONS);
    double q = mainNN.layers[mainNN.nLayers - 1].outputCache.elements[aT];
    double tdError = target - q;

    double clipped = config.tdClipping ? config.tdClipping(tdError) : tdError;
    double stepSize = config.learningRate * clipped; // TD clipped step size to prevent gradients from exploding

    matrix_t delta = matrixNew(N_ACTIONS, 1);
    assert(delta.nElements > aT);
    delta.elements[aT] = 1;

    // Back propagate all of the hidden layers, starting from the output layer side
    for (size_t iLayer = mainNN.nLayers; iLayer-- > 0;) {
        nn_layer_t currLayer = mainNN.layers[iLayer];
        matrix_t prevOutput = iLayer > 0 ? mainNN.layers[iLayer - 1].outputCache : sTInput;
        matrix_t newDelta = matrixNew(prevOutput.nElements, 1);

        if (iLayer > 0) {
            nn_layer_t leftLayer = mainNN.layers[iLayer - 1];
            matrixATransposeX(currLayer.weights, delta, newDelta);
            if (leftLayer.activationDerivative) {
                for (size_t i = 0; i < newDelta.nElements; i++) {
                    newDelta.elements[i] *= leftLayer.activationDerivative(prevOutput.elements[i]);
                }
            }
        }
        assert(newDelta.nElements == prevOutput.nElements);
        for (size_t iRows = 0; iRows < delta.nElements; iRows++) {
            for (size_t iCol = 0; iCol < prevOutput.nElements; iCol++) {
                currLayer.weights.elements[getArrayIndex(currLayer.weights, iRows, iCol)] +=
                    stepSize * matrixIndex(delta, iRows, 0) * matrixIndex(prevOutput, iCol, 0);
            }
            currLayer.biases.elements[iRows] += stepSize * delta.elements[iRows];
        }
        matrixFree(delta);
        delta = newDelta;
    }
    matrixFree(delta);
}
