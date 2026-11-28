#pragma once
#include <model-free/nn.h>
typedef struct {
    double learningRate;
    double (*tdClipping)(double tdError); // Function to contrain the td error to a certain range (often [-1, 1]) to prevent exploading gradients. By default, td errors will be clipped from [-1, 1]. Pass a custom function or use NULL for a non default clipping function or no clipping. Only the main's NN clipping function will be used.
} dqn_config_t;

double defaultTDClipping(double tdError);

// Function to represent states as vector inputs.
void oneHotStateVector(matrix_t vector, uint32_t stateIndex);

void normalizedCoordinateVector(matrix_t vector, uint32_t stateIndex, uint32_t gridWidth, uint32_t gridHeight) ;

dqn_config_t DQN_defaultConfig();

// Updates the mainNN's weights from following a loss function's gradient.
// Arguments:
// @config - Configurable inputs to change how the network learns. Check the struct for more information.
// @mainNN - The main neural network. Its weights (layer's weights and biases) will be changed.
// @targetNN - Static version of the mainNN. Weights are kept constant when updating the gradient.
// @sTInput - Inital state (s_t) converted into a vector (n x 1 matrix) that will be inputted directly into the network.
// @aT - Action generated from an exploritory policy.
// @sPrimeInput - Next state (s_t+1) converted into a vector (n x 1 matrix) that will be inputted directly into the network.
// @immReward - Immediate reward from transitioning from state s_t to s_t+1.
void DQN_updateWeights(dqn_config_t config, nn_t mainNN, nn_t targetNN, matrix_t sTInput, action_t aT, matrix_t sPrimeInput, double immReward);
