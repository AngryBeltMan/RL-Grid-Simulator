// Use sarsa with a sufficently large n value instead.
// #include "bellman/policy_table.h"
// #include <model-free/sarsa/montecarlo.h>
//
// int sarsaMCSlice(grid_t model, policy_table_t policy, uint32_t epochState, sarsa_t **pArraySarsa, size_t *arraySarsaLen, double minDifference) {
//     sarsa_t *arraySarsa = *pArraySarsa;
//     size_t arrayLen = *arraySarsaLen;
//     double difference;
//     double stdErr;
//     double meanQ = 0.0;
//     size_t n = 0;
//     arraySarsa[0].sT = epochState;
//     arraySarsa[0].aT = PT_action(policy, epochState); // TODO: Change so that the action can be inputed to extend it to mc exploring starts.
//     do {
//         if (n > arrayLen) {
//             // double the array length
//         }
//         if (n > 0) {
//             arraySarsa[n].sT = arraySarsa[n - 1].sPrime;
//             arraySarsa[n].aT = arraySarsa[n - 1].aPrime;
//         }
//         arraySarsa[n].sPrime = GRID_stepProcess(model, arraySarsa[n].sT, arraySarsa[n].aT,  &arraySarsa[n].rPrime);
//         arraySarsa[n].aPrime = PT_action(policy, arraySarsa[n].sPrime);
//         meanQ +=
//
//     } while (difference >= minDifference);
//     return 0;
// }
