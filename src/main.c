#include "bellman/policy_table.h"
#include "bellman/q_table.h"
#include <training/model_policy_evaluation.h>
#include <training/policy_iteration.h>
#include <model-free/sarsa/sarsa.h>

int main(int argc, char* args[]) {
    // strtod
    const size_t gridSideLen = 5;
    const size_t nStates = gridSideLen * gridSideLen;
    const int screenWidth = gridSideLen * 100;
    const int screenHeight = gridSideLen * 100;
    const int targetFPS = 30;


    grid_t grid = GRID_new(gridSideLen, gridSideLen);
    GRID_changeTileType(grid, 1, STATE_GOAL);
    GRID_changeTileType(grid, 8, STATE_HAZARD);
    GRID_dbgPrint(grid);

    policy_table_t policy = PT_newRandomized(gridSideLen * gridSideLen);
    q_table_t qTable = QTABLE_new(gridSideLen * gridSideLen);
    q_table_t qTableScratch = QTABLE_new(gridSideLen * gridSideLen);

    double greedyProb[N_ACTIONS];

    double *v = calloc(gridSideLen * gridSideLen, sizeof(double));
    uint8_t b[2];
    // for (int i = 0; i < 4; i++) {
    //     // RAND_bytes(&b, sizeof(uint8_t));
    //     // b %= gridSideLen * gridSideLen; // constrain to a valid state index
    //     // double discountedReturn = evaluatePolicy(policy, qTable, qTableScratch, grid, b, 25);
    //
    //     // v = truncatedPolicyIteration(policy, grid, qTable, 9, v);
    //     // v = policyIteration(policy, grid, qTable, 0.001, v);
    //     v = valueIteration(policy, grid, qTable, v);
    //     assert(v);
    //     // memset(v, 0, sizeof(double) * gridSideLen * gridSideLen);
    //     // memset(greedyProb, 0, sizeof(double) * N_ACTIONS);
        // action_t highestAction = QTABLE_highestAction(qTable, b);
    //     // greedyProb[highestAction] = 1.0;
    //     // PT_setAction(policy, b, greedyProb);
    //     QTABLE_clear(qTable);
    //     // QTABLE_clearDependent(qTable, grid, policy, b);
    //
    // }
    for (size_t s = 0; s < nStates; s++) {
        ACTION_ITER(action) {
            QTABLE_set(qTable, s, action, 0);
        }
    }
    double exploritoryProb[N_ACTIONS] = {0.2,0.2,0.2,0.2,0.2};
    for (size_t state = 0; state < nStates; state++) {
        PT_setAction(policy, state, exploritoryProb);
    }
    size_t nEpisodes = 50000;
    size_t episodeLen = 10;
    size_t nSteps = 1;
    sarsa_t *sarsaArray = mallocSarsaArray(nSteps);
    for (size_t episode = 0; episode < nEpisodes; episode++) {
        size_t currentStep = nSteps;
        RAND_bytes(b, sizeof(uint8_t) * 1);
        b[0] %= nStates; // constrain to a valid state index
        sarsaSlice(grid, policy, b[0], sarsaArray, nSteps);
        // nSarsaUpdateQ(qTable, sarsaArray, nSteps);
        qLearningUpdateQ(qTable, sarsaArray, nSteps);
        while (currentStep < episodeLen) {
            sarsaShiftSlice(grid, policy, sarsaArray, nSteps);
            // nSarsaUpdateQ(qTable, sarsaArray, nSteps);
            qLearningUpdateQ(qTable, sarsaArray, nSteps);
            // action_t highestAction = QTABLE_highestAction(qTable, sarsaArray[0].sT);
            // memset(greedyProb, 0, sizeof(double) * N_ACTIONS);
            // greedyProb[highestAction] = 1.0;
            // PT_setAction(policy, sarsaArray[0].sT, greedyProb);
            // PT_highestActionEpsilonGreedy(policy, sarsaArray[0].sT, highestAction, 0.1);
            currentStep++;
        }
    }
    for (int state = 0; state < nStates; state++) {
        action_t highestAction = QTABLE_highestAction(qTable, state);
        memset(greedyProb, 0, sizeof(double) * N_ACTIONS);
        greedyProb[highestAction] = 1.0;
        PT_setAction(policy, state, greedyProb);
    }

    // ACTION_ITER(action) {
    //     sarsaSlice(grid, policy, 1, action, sarsaArray, nSteps);
    //     for (size_t s = 0; s < nSteps; s++) {
    //         sarsa_t sa = sarsaArray[s];
    //         printf("s %i a %i r' %f s' %i a' %i\n",sa.sT, sa.aT, sa.rPrime, sa.sPrime, sa.aPrime );
    //     }
    //     nSarsaUpdateQ(qTable, sarsaArray, nSteps);
    //     action_t highestAction = QTABLE_highestAction(qTable, b[0]);
    // }
    //
    // if (PT_action(policy, 1) != ACTION_STAY) {
    //     for (int i = 0; i < 50; i++) {
    //         sarsaSlice(grid, policy, 1, ACTION_STAY, sarsaArray, nSteps);
    //         for (size_t s = 0; s < nSteps; s++) {
    //             sarsa_t sa = sarsaArray[s];
    //             printf("s %i a %i r' %f s' %i a' %i\n",sa.sT, sa.aT, sa.rPrime, sa.sPrime, sa.aPrime );
    //         }
    //         nSarsaUpdateQ(qTable, sarsaArray, nSteps);
    //         action_t highestAction = QTABLE_highestAction(qTable, b[0]);
    //         memset(greedyProb, 0, sizeof(double) * N_ACTIONS);
    //         greedyProb[highestAction] = 1.0;
    //         PT_setAction(policy, b[0], greedyProb);
    //     }
    //     printf("_____________________________________________________\n");
    // }


    // evaluatePolicy(policy, qTable, qTableScratch, grid, 9, 10);
    // ACTION_ITER(action) {
    //     printf("action %s action value %f\n", ACTIONS_STR[action], QTABLE_get(qTable, 9, action));
    // }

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
