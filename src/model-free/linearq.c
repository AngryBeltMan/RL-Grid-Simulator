#include "bellman/policy_table.h"
#include <model-free/linearq.h>
#include <string.h>

static double qHat(lin_q_t linQ, uint32_t stateIndex, action_t action) {
    double q = 0;
    linQ.featureVector(stateIndex, action, linQ.featureVectorOut);
    for (size_t i = 0; i < linQ.dimensions; i++) {
        q += linQ.featureVectorOut[i] * linQ.vecWeights[i];
    }
    return q;
}
static action_t highestLinearQAction(lin_q_t linQ, uint32_t stateIndex) {
    action_t highestAction = 0;
    double highestActionValue = qHat(linQ, stateIndex, highestAction);
    for (action_t action = 1; action < N_ACTIONS; action++) {
        double currQ = qHat(linQ, stateIndex, action);
        if (currQ > highestActionValue) {
            highestAction = action;
            highestActionValue = currQ;
        }
    }
    return highestAction;
}

static double maxQ(lin_q_t linQ, uint32_t stateIndex) {
    return qHat(linQ, stateIndex, highestLinearQAction(linQ, stateIndex));
}

// Hard coded values at the moment
#define GRID_W 5
#define GRID_H 5
#define GOAL_STATE 1
#define HAZARD_STATE 8

static uint32_t nextState(uint32_t s, action_t a) {
    int x = s % GRID_W, y = s / GRID_W;
    switch (a) {
        case ACTION_UP:    y--; break;
        case ACTION_DOWN:  y++; break;
        case ACTION_LEFT:  x--; break;
        case ACTION_RIGHT: x++; break;
        case ACTION_STAY:  break;
        default: break;
    }
    if (x < 0) x = 0; else if (x >= GRID_W) x = GRID_W - 1;
    if (y < 0) y = 0; else if (y >= GRID_H) y = GRID_H - 1;
    return (uint32_t)(y * GRID_W + x);
}

static int manhattan(uint32_t a, uint32_t b) {
    return abs((int)(a % GRID_W) - (int)(b % GRID_W)) +
           abs((int)(a / GRID_W) - (int)(b / GRID_W));
}

// R3 Vector
void featureVectorPlane(uint32_t stateIndex, action_t action, double* out) {
    uint32_t sn = nextState(stateIndex, action);
    out[0] = pow(DISCOUNT, manhattan(sn, GOAL_STATE));
    out[1] = pow(DISCOUNT, manhattan(sn, HAZARD_STATE));
    out[2] = 1.0;
}

void linearQUpdateWeights(lin_q_t linQ, sarsa_t sarsa) {
    assert(linQ.vecWeights && linQ.featureVectorOut && linQ.featureVector);
    double tdTarget = sarsa.rPrime + DISCOUNT * maxQ(linQ, sarsa.sPrime);
    double tdError = tdTarget - qHat(linQ, sarsa.sT, sarsa.aT);
    double phi[linQ.dimensions]; // Feature Vector
    memcpy(phi, linQ.featureVectorOut, sizeof(double) * linQ.dimensions);
    double alpha = 0.05;
    for (size_t row = 0; row < linQ.dimensions; row++) {
        linQ.vecWeights[row] += alpha * tdError * phi[row]; // featureVectorOut cached the correct feature vector (s_t, a_t).
    }
}

void linearQGreedyPolicy(lin_q_t linQ, policy_table_t outPolicy, uint32_t nStates) {
    double greedyProb[N_ACTIONS] = {0};
    for (uint32_t stateIndex = 0; stateIndex < nStates; stateIndex++) {
        action_t highestAction = highestLinearQAction(linQ, stateIndex);
        greedyProb[highestAction] = 1;
        PT_setAction(outPolicy, stateIndex, greedyProb);
        greedyProb[highestAction] = 0;
    }
}
