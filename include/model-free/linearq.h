#pragma once
#include <model-free/sarsa/sarsa.h>
typedef struct {
    double *vecWeights; // Array
    double *featureVectorOut;
    // double (*qHat)(double_t *vecWeights, uint32_t stateIndex, action_t action);
    void (*featureVector)(uint32_t stateIndex, action_t action, double* featureVectorOut);
    size_t dimensions;
} lin_q_t;

void linearQUpdateWeights(lin_q_t linQ, sarsa_t sarsa);

void linearQGreedyPolicy(lin_q_t linQ, policy_table_t outPolicy, uint32_t nStates);

void featureVectorPlane(uint32_t stateIndex, action_t action, double* featureVectorOut);
