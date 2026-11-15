#include <model-free/sarsa/sarsa.h>

sarsa_t *mallocSarsaArray(uint32_t len) {
    sarsa_t *array = malloc(sizeof(sarsa_t) * len);
    assert(array);
    return array;
}

void sarsaSlice(grid_t model, policy_table_t policy, uint32_t epochState, sarsa_t *arraySarsa, uint32_t steps) {
    assert(model && policy && arraySarsa);
    arraySarsa[0].sT = epochState;
    arraySarsa[0].aT = PT_action(policy, arraySarsa[0].sT);
    for (uint32_t step = 0; step < steps; step++) {
        if (step > 0) {
            arraySarsa[step].sT = arraySarsa[step - 1].sPrime;
            arraySarsa[step].aT = arraySarsa[step - 1].aPrime;
        }
        arraySarsa[step].sPrime = GRID_stepProcess(model, arraySarsa[step].sT, arraySarsa[step].aT,  &arraySarsa[step].rPrime);
        arraySarsa[step].aPrime = PT_action(policy, arraySarsa[step].sPrime);
    }
}

// TODO check implementation for correctness.
void sarsaShiftSlice(grid_t model, policy_table_t policy, sarsa_t *arraySarsa, uint32_t nSarsa) {
    assert(model && policy && arraySarsa);
    assert(nSarsa >= 1);
    if (nSarsa == 1) {
        sarsaSlice(model, policy, arraySarsa[0].sPrime, arraySarsa, nSarsa);
    } else {
        memcpy(arraySarsa, &arraySarsa[1], sizeof(sarsa_t) * (nSarsa - 1));
        arraySarsa[nSarsa - 1].sT =  arraySarsa[nSarsa - 2].sPrime;
        arraySarsa[nSarsa - 1].aT =  arraySarsa[nSarsa - 2].aPrime;
        arraySarsa[nSarsa - 1].sPrime = GRID_stepProcess(model, arraySarsa[nSarsa - 1].sT, arraySarsa[nSarsa - 1].aT, &arraySarsa[nSarsa - 1].rPrime);
        arraySarsa[nSarsa - 1].aPrime = PT_action(policy, arraySarsa[nSarsa - 1].sPrime);
    }
}

void nSarsaUpdateQ(q_table_t qTable, sarsa_t *arraySarsa, uint32_t n) {
    assert(qTable && arraySarsa);
    double gT = 0.0;
    double alpha = 0.2;
    uint32_t sT = arraySarsa[0].sT;
    action_t aT = arraySarsa[0].aT;
    double qT = QTABLE_get(qTable, sT, aT);
    assert(!isnan(qT) && "Q table needs to be initalized with starting guesses.");
    for (int i = 0; i < n; i++) {
        gT += arraySarsa[i].rPrime * pow(DISCOUNT, i);
    }
    gT += QTABLE_get(qTable, arraySarsa[n-1].sPrime, arraySarsa[n-1].aPrime) * pow(DISCOUNT, n);
    double qPrime = qT - alpha * (qT - gT);
    QTABLE_set(qTable, sT, aT, qPrime);
}

void qLearningUpdateQ(q_table_t qTable, sarsa_t *arraySarsa, uint32_t n) {
    assert(qTable && arraySarsa);
    double gT = 0.0;
    double alpha = 0.2;
    uint32_t sT = arraySarsa[0].sT;
    action_t aT = arraySarsa[0].aT;
    double qT = QTABLE_get(qTable, sT, aT);
    assert(!isnan(qT) && "Q table needs to be initalized with starting guesses.");
    for (int i = 0; i < n; i++) {
        gT += arraySarsa[i].rPrime * pow(DISCOUNT, i);
    }
    // Primary difference from sarsa. We follow the later actions that result in the highest q value instead of traversing the q value generated from following any policy.
    gT += QTABLE_highestQ(qTable, arraySarsa[n-1].sPrime) * pow(DISCOUNT, n);
    double qPrime = qT - alpha * (qT - gT);
    QTABLE_set(qTable, sT, aT, qPrime);
}

void singleSarsaUpdateQ(q_table_t qTable, sarsa_t *arraySarsa) {
    nSarsaUpdateQ(qTable, arraySarsa, 1);
}
