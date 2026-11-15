#pragma once
#include <simulation/grid.h>
#include <bellman/q_table.h>
#include <bellman/policy_table.h>

// Data that will be obtained from interacting with the grid.
typedef struct {
    uint32_t sT;
    action_t aT;
    double rPrime;
    uint32_t sPrime;
    action_t aPrime;
} sarsa_t;

sarsa_t *mallocSarsaArray(uint32_t len);

// Interacts with the environment to collect data. Fills @arraySarsa with @steps number of elements.
// Function should only be called once per episode and then for the remaining steps until the episode completion `sarsaShiftSlice(...)` should be called.
// This way, data is used more efficently since it allows later steps to be used to approximate q instead of being thrown away.
// Arguments:
// @model - The game environment, we need it to gather data. Cannot be NULL.
// @policy - Used to decide A_t and A_t+1 in the sarsa data. Cannot be NULL. For on policy algorithms, the policy undergoing improvement must be the same policy generating data.
// @arraySarsa - Array pointer where the sarsa data will be written to. Cannot be NULL and must have enough space for @steps number of elements.
// @steps - Number of steps that will be taken before finishing. Use a small step count to mimic 1-step sarsa and a large step count to mimic MC learning.
void sarsaSlice(grid_t model, policy_table_t policy, uint32_t epochState, sarsa_t *arraySarsa, uint32_t steps);

// Removes the first sarsa element and shifts all the remaining elements to the left. Fills the new empty spot with a new sarsa element following the previous sarsa element.
// Arguments:
// @model - The game environment, we need it to gather data. Cannot be NULL.
// @policy - Used to decide A_t and A_t+1 in the sarsa data. Cannot be NULL. For on policy algorithms, the policy undergoing improvement must be the same policy generating data.
// @arraySarsa - Array pointer where the sarsa data will be written to. Cannot be NULL and must have enough space for @nSarsa number of elements.
// @nSarsa - Number of usable sarsa elements. Sarsa will only collect one sarsa element regardless of nSarsa size.
void sarsaShiftSlice(grid_t model, policy_table_t policy, sarsa_t *arraySarsa, uint32_t nSarsa);

// Update the q table following n step(s) of the sarsa algorithm. Tends to learn faster when the step size is greater.
// Arguments:
// @qTable - The Q table that will be updated using collected data. Cannot be NULL.
// @arraySarsa - Array pointer to sarsa data. Cannot be NULL.
void nSarsaUpdateQ(q_table_t qTable, sarsa_t *arraySarsa, uint32_t n);

// Update the q table following a single step of the sarsa algorithm. This function will function the same as `nSarsaUpdateQ(qTable, arraySarsa, 1)`.
// Arguments:
// @qTable - The Q table that will be updated using collected data. Cannot be NULL.
// @arraySarsa - Array pointer to sarsa data. Cannot be NULL.
void singleSarsaUpdateQ(q_table_t qTable, sarsa_t *arraySarsa);

// Update the q table following the q learning algorithm.
// Arguments:
// @qTable - The Q table that will be updated using collected data. Cannot be NULL.
// @arraySarsa - Array pointer to sarsa data. Cannot be NULL. Note: since the action is not decided by any policy, attribute aPrime is never used.
// @n - number of usable elements in @arraySarsa. It is expected that n == 1 for the function to correctly follow q learning.
void qLearningUpdateQ(q_table_t qTable, sarsa_t *arraySarsa, uint32_t n);
