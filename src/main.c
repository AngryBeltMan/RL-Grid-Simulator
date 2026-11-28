#include "bellman/policy_table.h"
#include "bellman/q_table.h"
#include "la.h"
#include <training/model_policy_evaluation.h>
#include <training/policy_iteration.h>
#include <model-free/sarsa/sarsa.h>
#include <model-free/linearq.h>
#include <model-free/nn.h>
#include <model-free/dqn.h>

int main(int argc, char* args[]) {
    // // strtod
    const size_t gridSideLen = 5;
    const size_t nStates = gridSideLen * gridSideLen;
    const int screenWidth = gridSideLen * 100;
    const int screenHeight = gridSideLen * 100;
    const int targetFPS = 30;


    grid_t grid = GRID_new(gridSideLen, gridSideLen);
    GRID_changeTileType(grid, 1, STATE_GOAL);
    GRID_changeTileType(grid, 6, STATE_HAZARD);
    GRID_changeTileType(grid, 7, STATE_HAZARD);
    GRID_changeTileType(grid, 8, STATE_HAZARD);
    GRID_changeTileType(grid, 9, STATE_HAZARD);
    GRID_dbgPrint(grid);

    policy_table_t policy = PT_newRandomized(gridSideLen * gridSideLen);
    double greedyProb[N_ACTIONS];
    uint8_t b[2];
    double exploritoryProb[N_ACTIONS] = {0.2,0.2,0.2,0.2,0.2};
    for (size_t state = 0; state < nStates; state++) {
        PT_setAction(policy, state, exploritoryProb);
    }
    size_t layerLens[] = {25, 32, 5};
    nn_t nn = NN_new(layerLens, 3, leakyReLu, leakyReLuDerivative);
    nn_t targetNN = NN_new(layerLens, 3, leakyReLu, leakyReLuDerivative);
    matrix_t st = matrixNew(nStates, 1);
    matrix_t sPrime = matrixNew(nStates, 1);
    NN_writeWeights(nn, targetNN);

    size_t nEpisodes = 2000;
    size_t totalSteps = 0;
    size_t episodeLen = 100;
    size_t nSteps = 1;
    sarsa_t *sarsaArray = mallocSarsaArray(nSteps);
    dqn_config_t dqn = DQN_defaultConfig();
    for (size_t episode = 0; episode < nEpisodes; episode++) {
        RAND_bytes(b, sizeof(uint8_t) * 1);
        b[0] %= nStates; // constrain to a valid state index
        sarsaSlice(grid, policy, b[0], sarsaArray, nSteps);

        for (size_t step = 0; step < episodeLen; step++) {
            if (step > 0) sarsaShiftSlice(grid, policy, sarsaArray, nSteps);
            oneHotStateVector(st, sarsaArray[0].sT);
            oneHotStateVector(sPrime, sarsaArray[0].sPrime);

            DQN_updateWeights(dqn, nn, targetNN, st, sarsaArray[0].aT, sPrime,  sarsaArray[0].rPrime);
            if (++totalSteps % 200 == 0) { // Swap both networks occationally to ensure that the neural network can hopefully converge to the optimal policy
                NN_writeWeights(nn, targetNN);
            }
            st.elements[sarsaArray[0].sT] = 0;
            sPrime.elements[sarsaArray[0].sPrime] = 0;
        }
    }

    for (int state = 0; state < nStates; state++) {
        matrix_t i = matrixNew(nStates, 1);
        i.elements[state] = 1;
        NN_evaluate(nn, i);
        double highestActionValue = matrixMaxV(nn.layers[nn.nLayers - 1].outputCache);
        action_t highestAction = matrixMaxVIndex(nn.layers[nn.nLayers - 1].outputCache);
        printf("State: %d\n", state);
        matrixPrint(nn.layers[nn.nLayers - 1].outputCache);
        memset(greedyProb, 0, sizeof(double) * N_ACTIONS);
        greedyProb[highestAction] = 1.0;
        PT_setAction(policy, state, greedyProb);
        matrixFree(i);
    }

    InitWindow(screenWidth, screenHeight, "Reinforcement Learning Sim");

    if (targetFPS > 0) SetTargetFPS(targetFPS);

    while (!WindowShouldClose()) {
        BeginDrawing();
        ClearBackground(WHITE);
        GRID_draw(grid);
        PT_draw(policy, gridSideLen);
        EndDrawing();
    }
}
