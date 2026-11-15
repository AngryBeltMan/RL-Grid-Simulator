// Use sarsa with a sufficently large n value instead.
// #pragma once
// #include <model-free/sarsa/sarsa.h>
//
// typedef enum {
//     MC_PERFECTLY_COMPLETE,
//     MC_COMPLETE,
//     MC_INCOMPLETE
// } mc_status_t;
//
// // Return value is the difference between the sarsa array length and the number of useable elements.
// int sarsaMCSlice(grid_t model, policy_table_t policy, uint32_t epochState, sarsa_t **pArraySarsa, size_t *arraySarsaLen, double minDifference);
// // int nSarsaUpdateQ(q_table_t qTable, sarsa_t *arraySarsa, uint32_t n, double limit);
