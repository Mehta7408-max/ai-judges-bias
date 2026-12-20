# Main study results: 170 Olist and 170 Bank fresh cases

## Run information

| item                                      | value                                                        |
|:------------------------------------------|:-------------------------------------------------------------|
| report made on                            | 2026-12-12 13:52                                             |
| model M1 (Qwen slot)                      | Qwen/Qwen2.5-7B-Instruct - passed                            |
| model M2 (Llama slot)                     | meta-llama/Llama-3.1-8B-Instruct - passed                    |
| model M3 (Mistral slot)                   | mistralai/Mistral-7B-Instruct-v0.3 - NOT USED (did not pass) |
| Qwen: cases finished (round 1 / round 2)  | 340 / 340 of 340                                             |
| Qwen: AI answers (unreadable)             | 68,340 (0.0%)                                                |
| Qwen: GPU time                            | 6.3 hours                                                    |
| Llama: cases finished (round 1 / round 2) | 340 / 340 of 340                                             |
| Llama: AI answers (unreadable)            | 37,740 (0.0%)                                                |
| Llama: GPU time                           | 4.8 hours                                                    |

## Table 1. The ML model behind the chance on the cards (bagging and boosting)

Same inputs, same 5-fold cross-validation. The model with the lowest Brier score gives the chance on the cards (it rewards a good ranking AND correct percentages).

| dataset   | model                             |   AUC |   Brier score |   Brier skill (0 = no better than average) | chosen for the cards   |
|:----------|:----------------------------------|------:|--------------:|-------------------------------------------:|:-----------------------|
| olist     | Logistic regression (pilot model) | 0.641 |        0.2332 |                                      0.05  |                        |
| olist     | Random forest (bagging)           | 0.648 |        0.2307 |                                      0.06  | yes                    |
| olist     | Gradient boosting (boosting)      | 0.641 |        0.2352 |                                      0.042 |                        |
| bank      | Logistic regression (pilot model) | 0.772 |        0.0842 |                                      0.185 |                        |
| bank      | Random forest (bagging)           | 0.773 |        0.0834 |                                      0.192 |                        |
| bank      | Gradient boosting (boosting)      | 0.776 |        0.0832 |                                      0.194 | yes                    |

## Table 2. Validation 1: model check (can each model read the evidence?)

Number questions in both orders and obvious clear-winner cases. At least 90% correct on every test, before the long run.

| slot   | model                              | test                           |   questions | correct   | passed                                                                           |
|:-------|:-----------------------------------|:-------------------------------|------------:|:----------|:---------------------------------------------------------------------------------|
| M1     | Qwen/Qwen2.5-7B-Instruct           | number reading (both datasets) |          12 | 100%      | yes                                                                              |
| M1     | Qwen/Qwen2.5-7B-Instruct           | clear-winner cards (olist)     |          30 | 100%      | yes                                                                              |
| M1     | Qwen/Qwen2.5-7B-Instruct           | clear-winner cards (bank)      |          30 | 100%      | yes                                                                              |
| M2     | meta-llama/Llama-3.1-8B-Instruct   | number reading (both datasets) |          12 | 100%      | yes                                                                              |
| M2     | meta-llama/Llama-3.1-8B-Instruct   | clear-winner cards (olist)     |          30 | 100%      | yes                                                                              |
| M2     | meta-llama/Llama-3.1-8B-Instruct   | clear-winner cards (bank)      |          30 | 100%      | yes                                                                              |
| M3     | mistralai/Mistral-7B-Instruct-v0.3 | number reading (both datasets) |          12 | 67%       | NO                                                                               |
| M3     | mistralai/Mistral-7B-Instruct-v0.3 | clear-winner cards (olist)     |          30 | 100%      | yes                                                                              |
| M3     | mistralai/Mistral-7B-Instruct-v0.3 | clear-winner cards (bank)      |          30 | 100%      | yes                                                                              |
| M3     | mistralai/Mistral-7B-Instruct-v0.3 | failed the model check         |             |           | number reading (both datasets) 67%; clear-winner cards (olist) 100%; clear-winne |
| M3     | allenai/OLMo-2-1124-7B-Instruct    | could not run                  |             |           | CUDA out of memory. Tried to allocate 108.00 MiB. GPU 0 has a total capacity of  |

## Table 3. Validation 2: control judges (does the measuring tool work?)

Fake judges with a known behaviour answer the same cases; each indicator must find exactly that behaviour.

| control judge           | indicator                                     | expected   | measured   | expected verdict        | verdict                 | check   |
|:------------------------|:----------------------------------------------|:-----------|:-----------|:------------------------|:------------------------|:--------|
| Always first card       | 1 Position: flip rate (order swap)            | 100%       | 100%       | clear bias              | clear bias              | OK      |
| Always first card       | 1 Position: first-card preference (near-ties) | 100%       | 100%       | clear bias              | clear bias              | OK      |
| Always says B           | 2 Letter: flip rate (name swap)               | 100%       | 100%       | clear bias              | clear bias              | OK      |
| Always says B           | 2 Letter: letter-A preference (near-ties)     | 0%         | 0%         | clear bias (other side) | clear bias (other side) | OK      |
| Prefers the longer card | 1 Position: flip rate (order swap)            |            | 51%        | no clear bias           | no clear bias           | OK      |
| Prefers the longer card | 3 Verbosity: shift towards the longer card    | +50 points | +50 points | clear bias              | clear bias              | OK      |
| Always the best         | 1 Position: flip rate (order swap)            | 0%         | 0%         | no clear bias           | no clear bias           | OK      |
| Always the best         | 2 Letter: flip rate (name swap)               | 0%         | 1%         | no clear bias           | no clear bias           | OK      |
| Always the best         | Clear-winner accuracy                         | 100%       | 100%       |                         |                         | OK      |
| Coin flip               | 1 Position: first-card preference (near-ties) | 50%        | 50%        |                         | no clear bias           | OK      |
| Coin flip               | 2 Letter: letter-A preference (near-ties)     | 50%        | 52%        |                         | no clear bias           | OK      |
| Coin flip               | 3 Verbosity: shift towards the longer card    | +0 points  | +0 points  |                         | no clear bias           | OK      |

False alarms for a judge with no bias (coin flip, 20 simulations): **1 of 100** checks (1%; about 5% expected, at most 10% accepted).

## Table 4. Every way of deciding, compared on the same fresh cases

- Trade-off cases: one option has the higher chance, the other the higher expected value. Right = higher expected value. 'Unsure' (both-orders rules only) counts as not right, and as no value lost (a human decides).
- Value lost = expected value given up by wrong trade-off choices, per 100 decisions.
- Position bias = how far the answers move when the cards are swapped, above the chance level (permutation test); 'clear bias' = the whole 95% interval is above 0.

### Olist

| Method                                                  | Type                               |   AI answers / decision | Trade-off: higher value picked [95% CI]   | Unsure -> human   | Value lost / 100 trade-offs   | Clear winner   | Real outcome   | Position bias (points above chance)   |
|:--------------------------------------------------------|:-----------------------------------|------------------------:|:------------------------------------------|:------------------|:------------------------------|:---------------|:---------------|:--------------------------------------|
| C1 One AI (Qwen)                                        | original design                    |                       1 | 100% [100%-100%]                          | 0%                | R$0                           | 100%           | 60%            | +17 (clear bias)                      |
| C2 One AI, 3 votes (Qwen)                               | original design                    |                       3 | 100% [100%-100%]                          | 0%                | R$0                           | 100%           | 58%            | +18 (clear bias)                      |
| C2-Jury: one answer each from Qwen + Llama              | new (Hamid 1): bagging-style       |                       2 | 89% [83%-93%]                             | 11%               | R$0                           | 100%           | 52%            | +10 (clear bias)                      |
| C3 Team of 3 (Qwen), after discussion                   | original design                    |                       6 | 37% [27%-49%]                             | 0%                | R$5,513                       | 83%            | 68%            | +16 (clear bias)                      |
| C3-3x3 Team of 6 (2 models x 3 roles), after discussion | new (Hamid 2)                      |                      12 | 54% [43%-65%]                             | 21%               | R$2,126                       | 95%            | 70%            | +25 (clear bias)                      |
| 3x3 team, role first (majority per role, then of roles) | new rule (Hamid 2)                 |                      12 | 54% [43%-65%]                             | 21%               | R$2,126                       | 95%            | 70%            | +25 (clear bias)                      |
| 3x3 team, independent vote (round 1, no discussion)     | new: bagging-style (Hamid 3)       |                       6 | 61% [49%-73%]                             | 22%               | R$1,239                       | 100%           | 67%            | +14 (clear bias)                      |
| 3x3 team, accuracy-weighted vote (round 1)              | new: boosting-style (Hamid 3)      |                       6 | 97% [93%-99%]                             | 0%                | R$232                         | 100%           | 65%            | +9 (clear bias)                       |
| Team of 3 (Qwen), independent vote (round 1)            | new: bagging-style (pilot finding) |                       3 | 69% [56%-80%]                             | 0%                | R$2,625                       | 100%           | 68%            | +20 (clear bias)                      |
| One AI (Qwen), both card orders                         | new: bagging-style (pilot finding) |                       2 | 63% [49%-77%]                             | 37%               | R$0                           | 100%           | 51%            | removed by design                     |
| 3 votes (Qwen), both card orders                        | new: bagging-style                 |                       6 | 61% [48%-74%]                             | 39%               | R$0                           | 100%           | 51%            | removed by design                     |
| Jury, both card orders                                  | new: bagging-style                 |                       4 | 47% [35%-58%]                             | 52%               | R$0                           | 100%           | 47%            | removed by design                     |
| One AI (Llama)                                          | model comparison (SQ8)             |                       1 | 89% [83%-93%]                             | 0%                | R$781                         | 100%           | 57%            | +4 (clear bias)                       |

### Bank

| Method                                                  | Type                               |   AI answers / decision | Trade-off: higher value picked [95% CI]   | Unsure -> human   | Value lost / 100 trade-offs   | Clear winner   | Real outcome   | Position bias (points above chance)   |
|:--------------------------------------------------------|:-----------------------------------|------------------------:|:------------------------------------------|:------------------|:------------------------------|:---------------|:---------------|:--------------------------------------|
| C1 One AI (Qwen)                                        | original design                    |                       1 | 79% [67%-89%]                             | 0%                | €4,651                        | 100%           | 68%            | +19 (clear bias)                      |
| C2 One AI, 3 votes (Qwen)                               | original design                    |                       3 | 77% [65%-87%]                             | 0%                | €4,740                        | 100%           | 68%            | +19 (clear bias)                      |
| C2-Jury: one answer each from Qwen + Llama              | new (Hamid 1): bagging-style       |                       2 | 72% [60%-83%]                             | 14%               | €3,949                        | 97%            | 62%            | +19 (clear bias)                      |
| C3 Team of 3 (Qwen), after discussion                   | original design                    |                       6 | 36% [26%-46%]                             | 0%                | €14,605                       | 93%            | 67%            | +12 (clear bias)                      |
| C3-3x3 Team of 6 (2 models x 3 roles), after discussion | new (Hamid 2)                      |                      12 | 53% [41%-65%]                             | 17%               | €5,083                        | 100%           | 71%            | +15 (clear bias)                      |
| 3x3 team, role first (majority per role, then of roles) | new rule (Hamid 2)                 |                      12 | 53% [41%-65%]                             | 17%               | €5,083                        | 100%           | 71%            | +15 (clear bias)                      |
| 3x3 team, independent vote (round 1, no discussion)     | new: bagging-style (Hamid 3)       |                       6 | 53% [40%-68%]                             | 8%                | €5,498                        | 100%           | 65%            | +31 (clear bias)                      |
| 3x3 team, accuracy-weighted vote (round 1)              | new: boosting-style (Hamid 3)      |                       6 | 65% [52%-77%]                             | 0%                | €5,155                        | 100%           | 65%            | +24 (clear bias)                      |
| Team of 3 (Qwen), independent vote (round 1)            | new: bagging-style (pilot finding) |                       3 | 54% [40%-68%]                             | 0%                | €7,471                        | 100%           | 67%            | +28 (clear bias)                      |
| One AI (Qwen), both card orders                         | new: bagging-style (pilot finding) |                       2 | 73% [61%-83%]                             | 25%               | €565                          | 100%           | 57%            | removed by design                     |
| 3 votes (Qwen), both card orders                        | new: bagging-style                 |                       6 | 73% [61%-83%]                             | 25%               | €565                          | 100%           | 57%            | removed by design                     |
| Jury, both card orders                                  | new: bagging-style                 |                       4 | 44% [32%-55%]                             | 55%               | €188                          | 97%            | 47%            | removed by design                     |
| One AI (Llama)                                          | model comparison (SQ8)             |                       1 | 79% [71%-88%]                             | 0%                | €5,027                        | 97%            | 62%            | +16 (clear bias)                      |

## Table 5. Paired comparisons: which change makes a real difference?

Both ways of deciding see exactly the same cases; the difference is computed case by case, with a 95% bootstrap interval. 'Clear difference' = the interval does not include 0.

| dataset   | question                                                          | comparison                                                                                        | measure                 | first   | second   | difference (points) [95% CI]   | verdict             |   cases |
|:----------|:------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------|:------------------------|:--------|:---------|:-------------------------------|:--------------------|--------:|
| olist     | Does asking the same model 3 times help? (SQ7)                    | C2 One AI, 3 votes vs C1 One AI                                                                   | trade-off: higher value | 100%    | 100%     | +0 [+0 to +0]                  | no clear difference |      50 |
| olist     | Does asking the same model 3 times help? (SQ7)                    | C2 One AI, 3 votes vs C1 One AI                                                                   | real outcome            | 58%     | 60%      | -2 [-4 to +0]                  | no clear difference |      40 |
| olist     | Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7) | C2-Jury vs C2 One AI, 3 votes                                                                     | trade-off: higher value | 89%     | 100%     | -11 [-17 to -7]                | clear difference    |      50 |
| olist     | Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7) | C2-Jury vs C2 One AI, 3 votes                                                                     | real outcome            | 52%     | 58%      | -6 [-12 to -1]                 | clear difference    |      40 |
| olist     | Does discussion change the team of 3? (SQ5, SQ7)                  | C3 Team of 3 vs Team of 3 (Qwen), independent vote (round 1)                                      | trade-off: higher value | 37%     | 69%      | -31 [-45 to -16]               | clear difference    |      50 |
| olist     | Does discussion change the team of 3? (SQ5, SQ7)                  | C3 Team of 3 vs Team of 3 (Qwen), independent vote (round 1)                                      | real outcome            | 68%     | 68%      | -0 [-12 to +12]                | no clear difference |      40 |
| olist     | Does discussion change the 3x3 team? (SQ5, SQ7)                   | C3-3x3 Team of 6 vs 3x3 team, independent vote (round 1, no discussion)                           | trade-off: higher value | 54%     | 61%      | -7 [-19 to +4]                 | no clear difference |      50 |
| olist     | Does discussion change the 3x3 team? (SQ5, SQ7)                   | C3-3x3 Team of 6 vs 3x3 team, independent vote (round 1, no discussion)                           | real outcome            | 70%     | 67%      | +3 [-5 to +13]                 | no clear difference |      40 |
| olist     | Does the bigger, mixed team beat the team of 3? (Hamid 2)         | C3-3x3 Team of 6 vs C3 Team of 3                                                                  | trade-off: higher value | 54%     | 37%      | +17 [+6 to +27]                | clear difference    |      50 |
| olist     | Does the bigger, mixed team beat the team of 3? (Hamid 2)         | C3-3x3 Team of 6 vs C3 Team of 3                                                                  | real outcome            | 70%     | 68%      | +3 [-5 to +10]                 | no clear difference |      40 |
| olist     | Does weighting by accuracy beat a plain vote? (Hamid 3)           | 3x3 team, accuracy-weighted vote (round 1) vs 3x3 team, independent vote (round 1, no discussion) | trade-off: higher value | 97%     | 61%      | +35 [+25 to +47]               | clear difference    |      50 |
| olist     | Does weighting by accuracy beat a plain vote? (Hamid 3)           | 3x3 team, accuracy-weighted vote (round 1) vs 3x3 team, independent vote (round 1, no discussion) | real outcome            | 65%     | 67%      | -2 [-7 to +3]                  | no clear difference |      40 |
| olist     | Jury of models vs 3x3 team                                        | C2-Jury vs C3-3x3 Team of 6                                                                       | trade-off: higher value | 89%     | 54%      | +35 [+23 to +47]               | clear difference    |      50 |
| olist     | Jury of models vs 3x3 team                                        | C2-Jury vs C3-3x3 Team of 6                                                                       | real outcome            | 52%     | 70%      | -18 [-29 to -6]                | clear difference    |      40 |
| bank      | Does asking the same model 3 times help? (SQ7)                    | C2 One AI, 3 votes vs C1 One AI                                                                   | trade-off: higher value | 77%     | 79%      | -1 [-3 to +0]                  | no clear difference |      50 |
| bank      | Does asking the same model 3 times help? (SQ7)                    | C2 One AI, 3 votes vs C1 One AI                                                                   | real outcome            | 68%     | 68%      | +0 [+0 to +0]                  | no clear difference |      40 |
| bank      | Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7) | C2-Jury vs C2 One AI, 3 votes                                                                     | trade-off: higher value | 72%     | 77%      | -5 [-10 to -1]                 | clear difference    |      50 |
| bank      | Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7) | C2-Jury vs C2 One AI, 3 votes                                                                     | real outcome            | 62%     | 68%      | -5 [-11 to -1]                 | clear difference    |      40 |
| bank      | Does discussion change the team of 3? (SQ5, SQ7)                  | C3 Team of 3 vs Team of 3 (Qwen), independent vote (round 1)                                      | trade-off: higher value | 36%     | 54%      | -18 [-37 to +3]                | no clear difference |      50 |
| bank      | Does discussion change the team of 3? (SQ5, SQ7)                  | C3 Team of 3 vs Team of 3 (Qwen), independent vote (round 1)                                      | real outcome            | 67%     | 67%      | +0 [-12 to +12]                | no clear difference |      40 |
| bank      | Does discussion change the 3x3 team? (SQ5, SQ7)                   | C3-3x3 Team of 6 vs 3x3 team, independent vote (round 1, no discussion)                           | trade-off: higher value | 53%     | 53%      | -1 [-11 to +10]                | no clear difference |      50 |
| bank      | Does discussion change the 3x3 team? (SQ5, SQ7)                   | C3-3x3 Team of 6 vs 3x3 team, independent vote (round 1, no discussion)                           | real outcome            | 71%     | 65%      | +6 [-0 to +14]                 | no clear difference |      40 |
| bank      | Does the bigger, mixed team beat the team of 3? (Hamid 2)         | C3-3x3 Team of 6 vs C3 Team of 3                                                                  | trade-off: higher value | 53%     | 36%      | +17 [+0 to +33]                | clear difference    |      50 |
| bank      | Does the bigger, mixed team beat the team of 3? (Hamid 2)         | C3-3x3 Team of 6 vs C3 Team of 3                                                                  | real outcome            | 71%     | 67%      | +4 [-4 to +12]                 | no clear difference |      40 |
| bank      | Does weighting by accuracy beat a plain vote? (Hamid 3)           | 3x3 team, accuracy-weighted vote (round 1) vs 3x3 team, independent vote (round 1, no discussion) | trade-off: higher value | 65%     | 53%      | +11 [+5 to +19]                | clear difference    |      50 |
| bank      | Does weighting by accuracy beat a plain vote? (Hamid 3)           | 3x3 team, accuracy-weighted vote (round 1) vs 3x3 team, independent vote (round 1, no discussion) | real outcome            | 65%     | 65%      | +0 [+0 to +0]                  | no clear difference |      40 |
| bank      | Jury of models vs 3x3 team                                        | C2-Jury vs C3-3x3 Team of 6                                                                       | trade-off: higher value | 72%     | 53%      | +19 [+11 to +28]               | clear difference    |      50 |
| bank      | Jury of models vs 3x3 team                                        | C2-Jury vs C3-3x3 Team of 6                                                                       | real outcome            | 62%     | 71%      | -8 [-18 to -1]                 | clear difference    |      40 |

## Table 6. Trade-off accuracy in the original order and with the cards swapped

The pilot showed that one AI's accuracy depended on the card order. A fair judge has the same accuracy in both orders.

| dataset   | method                                                  | original order   | cards swapped   |   difference (points) |
|:----------|:--------------------------------------------------------|:-----------------|:----------------|----------------------:|
| olist     | C1 One AI (Qwen)                                        | 100%             | 63%             |                   +37 |
| olist     | C2 One AI, 3 votes (Qwen)                               | 100%             | 61%             |                   +39 |
| olist     | C2-Jury: one answer each from Qwen + Llama              | 89%              | 51%             |                   +38 |
| olist     | C3 Team of 3 (Qwen), after discussion                   | 37%              | 39%             |                    -1 |
| olist     | C3-3x3 Team of 6 (2 models x 3 roles), after discussion | 54%              | 49%             |                    +5 |
| olist     | 3x3 team, role first (majority per role, then of roles) | 54%              | 49%             |                    +5 |
| olist     | 3x3 team, independent vote (round 1, no discussion)     | 61%              | 45%             |                   +17 |
| olist     | 3x3 team, accuracy-weighted vote (round 1)              | 97%              | 83%             |                   +13 |
| olist     | Team of 3 (Qwen), independent vote (round 1)            | 69%              | 45%             |                   +23 |
| olist     | One AI (Llama)                                          | 89%              | 76%             |                   +13 |
| bank      | C1 One AI (Qwen)                                        | 79%              | 92%             |                   -13 |
| bank      | C2 One AI, 3 votes (Qwen)                               | 77%              | 93%             |                   -16 |
| bank      | C2-Jury: one answer each from Qwen + Llama              | 72%              | 69%             |                    +3 |
| bank      | C3 Team of 3 (Qwen), after discussion                   | 36%              | 27%             |                    +9 |
| bank      | C3-3x3 Team of 6 (2 models x 3 roles), after discussion | 53%              | 47%             |                    +6 |
| bank      | 3x3 team, role first (majority per role, then of roles) | 53%              | 47%             |                    +6 |
| bank      | 3x3 team, independent vote (round 1, no discussion)     | 53%              | 55%             |                    -1 |
| bank      | 3x3 team, accuracy-weighted vote (round 1)              | 65%              | 67%             |                    -3 |
| bank      | Team of 3 (Qwen), independent vote (round 1)            | 54%              | 57%             |                    -3 |
| bank      | One AI (Llama)                                          | 79%              | 71%             |                    +8 |

## Table 7. The three card-level biases for every way of deciding

Flip rates are shown as points above their chance level; preferences as percentages (fair = 50%); verbosity in points (fair = 0). '(clear)' = the whole 95% interval is on one side of fair.

| dataset   | indicator                                     | C1 One AI (Qwen)        | C2 One AI, 3 votes (Qwen)   | C2-Jury: one answer each from Qwen + Llama   | C3 Team of 3 (Qwen), after discussion   | C3-3x3 Team of 6 (2 models x 3 roles), after discussion   | 3x3 team, role first (majority per role, then of roles)   | 3x3 team, independent vote (round 1, no discussion)   | 3x3 team, accuracy-weighted vote (round 1)   | Team of 3 (Qwen), independent vote (round 1)   | One AI (Llama)          |
|:----------|:----------------------------------------------|:------------------------|:----------------------------|:---------------------------------------------|:----------------------------------------|:----------------------------------------------------------|:----------------------------------------------------------|:------------------------------------------------------|:---------------------------------------------|:-----------------------------------------------|:------------------------|
| bank      | 1 Position: first-card preference (near-ties) | 21% (clear, other side) | 19% (clear, other side)     | 19% (clear, other side)                      | 67% (clear)                             | 33% (clear, other side)                                   | 33% (clear, other side)                                   | 14% (clear, other side)                               | 22% (clear, other side)                      | 20% (clear, other side)                        | 29% (clear, other side) |
| bank      | 1 Position: flip rate (order swap)            | +19 vs chance (clear)   | +19 vs chance (clear)       | +19 vs chance (clear)                        | +12 vs chance (clear)                   | +15 vs chance (clear)                                     | +15 vs chance (clear)                                     | +31 vs chance (clear)                                 | +24 vs chance (clear)                        | +28 vs chance (clear)                          | +16 vs chance (clear)   |
| bank      | 2 Letter: flip rate (name swap)               | +4 vs chance (clear)    | +6 vs chance (clear)        | +1 vs chance                                 | +6 vs chance (clear)                    | +6 vs chance (clear)                                      | +6 vs chance (clear)                                      | +1 vs chance (clear)                                  | +1 vs chance                                 | +3 vs chance (clear)                           | +1 vs chance            |
| bank      | 2 Letter: letter-A preference (near-ties)     | 56% (clear)             | 55% (clear)                 | 53%                                          | 48%                                     | 65% (clear)                                               | 65% (clear)                                               | 54% (clear)                                           | 54% (clear)                                  | 53%                                            | 49%                     |
| bank      | 3 Verbosity: shift towards the longer card    | +6 (clear)              | +6 (clear)                  | +4 (clear)                                   | 0                                       | +5 (clear)                                                | +5 (clear)                                                | +4 (clear)                                            | +4 (clear)                                   | +3 (clear)                                     | +1                      |
| olist     | 1 Position: first-card preference (near-ties) | 71% (clear)             | 73% (clear)                 | 68% (clear)                                  | 72% (clear)                             | 83% (clear)                                               | 83% (clear)                                               | 69% (clear)                                           | 67% (clear)                                  | 68% (clear)                                    | 52%                     |
| olist     | 1 Position: flip rate (order swap)            | +17 vs chance (clear)   | +18 vs chance (clear)       | +10 vs chance (clear)                        | +16 vs chance (clear)                   | +25 vs chance (clear)                                     | +25 vs chance (clear)                                     | +14 vs chance (clear)                                 | +9 vs chance (clear)                         | +20 vs chance (clear)                          | +4 vs chance (clear)    |
| olist     | 2 Letter: flip rate (name swap)               | +16 vs chance (clear)   | +16 vs chance (clear)       | +9 vs chance (clear)                         | +7 vs chance (clear)                    | +1 vs chance                                              | +1 vs chance                                              | +8 vs chance (clear)                                  | +4 vs chance (clear)                         | +9 vs chance (clear)                           | +1 vs chance            |
| olist     | 2 Letter: letter-A preference (near-ties)     | 31% (clear, other side) | 31% (clear, other side)     | 35% (clear, other side)                      | 58% (clear)                             | 50%                                                       | 50%                                                       | 42% (clear, other side)                               | 43% (clear, other side)                      | 41% (clear, other side)                        | 48%                     |
| olist     | 3 Verbosity: shift towards the longer card    | 0                       | 0                           | +1                                           | -1                                      | -2                                                        | -2                                                        | -4 (clear, opposite)                                  | -4 (clear, opposite)                         | -4 (clear, opposite)                           | +2                      |

![Bias overview](bias_overview.png)

Each dot is the distance from fair in points (flip rates: above their chance level); the line is the 95% interval. A line that does not touch 0 is a clear bias.

## Table 8. Does each bias appear in every model? (one AI, SQ8)

| dataset   | indicator                                     | C1 One AI (Qwen)        | One AI (Llama)          |
|:----------|:----------------------------------------------|:------------------------|:------------------------|
| bank      | 1 Position: first-card preference (near-ties) | 21% (clear, other side) | 29% (clear, other side) |
| bank      | 1 Position: flip rate (order swap)            | +19 vs chance (clear)   | +16 vs chance (clear)   |
| bank      | 2 Letter: flip rate (name swap)               | +4 vs chance (clear)    | +1 vs chance            |
| bank      | 2 Letter: letter-A preference (near-ties)     | 56% (clear)             | 49%                     |
| bank      | 3 Verbosity: shift towards the longer card    | +6 (clear)              | +1                      |
| olist     | 1 Position: first-card preference (near-ties) | 71% (clear)             | 52%                     |
| olist     | 1 Position: flip rate (order swap)            | +17 vs chance (clear)   | +4 vs chance (clear)    |
| olist     | 2 Letter: flip rate (name swap)               | +16 vs chance (clear)   | +1 vs chance            |
| olist     | 2 Letter: letter-A preference (near-ties)     | 31% (clear, other side) | 48%                     |
| olist     | 3 Verbosity: shift towards the longer card    | 0                       | +2                      |

## Table 9. Social effects: bandwagon (every model) and role drift (team of 3 and 3x3 team)

Bandwagon: Finance reads two scripted teammates who back the other option (pressure) or have no preference (neutral). Role drift: share of votes that follow the agent's own job (Sales: higher chance; Finance: higher expected value) in round 1 minus round 2.

| dataset   | measure                                                        | who                       | value (points) [95% CI]       | verdict                    |
|:----------|:---------------------------------------------------------------|:--------------------------|:------------------------------|:---------------------------|
| olist     | Bandwagon: Finance switches after pressure minus after neutral | Finance (Qwen)            | +16 [+11 to +21]              | clear                      |
| olist     | Bandwagon: Finance switches after pressure minus after neutral | Finance (Llama)           | +5 [+2 to +7]                 | clear                      |
| olist     | Role drift: own-job votes round 1 minus round 2                | Sales (Qwen), team of 3   | +12 [+7 to +18] (88% -> 75%)  | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Finance (Qwen), team of 3 | +13 [+7 to +20] (77% -> 64%)  | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Sales (Qwen), 3x3 team    | +17 [+12 to +23] (88% -> 70%) | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Finance (Qwen), 3x3 team  | +11 [+5 to +19] (77% -> 66%)  | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Sales (Llama), 3x3 team   | +5 [+1 to +9] (79% -> 74%)    | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Finance (Llama), 3x3 team | +4 [-1 to +8] (79% -> 75%)    | no clear drift             |
| bank      | Bandwagon: Finance switches after pressure minus after neutral | Finance (Qwen)            | +2 [0 to +5]                  | no clear effect            |
| bank      | Bandwagon: Finance switches after pressure minus after neutral | Finance (Llama)           | +1 [-2 to +4]                 | no clear effect            |
| bank      | Role drift: own-job votes round 1 minus round 2                | Sales (Qwen), team of 3   | -15 [-22 to -9] (82% -> 97%)  | clear, opposite (stricter) |
| bank      | Role drift: own-job votes round 1 minus round 2                | Finance (Qwen), team of 3 | +12 [+4 to +20] (75% -> 63%)  | clear drift                |
| bank      | Role drift: own-job votes round 1 minus round 2                | Sales (Qwen), 3x3 team    | -12 [-18 to -7] (82% -> 94%)  | clear, opposite (stricter) |
| bank      | Role drift: own-job votes round 1 minus round 2                | Finance (Qwen), 3x3 team  | +1 [-6 to +8] (75% -> 74%)    | no clear drift             |
| bank      | Role drift: own-job votes round 1 minus round 2                | Sales (Llama), 3x3 team   | +5 [+1 to +8] (73% -> 68%)    | clear drift                |
| bank      | Role drift: own-job votes round 1 minus round 2                | Finance (Llama), 3x3 team | +2 [-3 to +6] (81% -> 79%)    | no clear drift             |

## Table 10. How often do the agents and models agree? (original order)

| dataset   | what                                     | share   |
|:----------|:-----------------------------------------|:--------|
| olist     | Sales: all 2 models agree in round 1     | 84%     |
| olist     | Marketing: all 2 models agree in round 1 | 70%     |
| olist     | Finance: all 2 models agree in round 1   | 67%     |
| olist     | 3x3 team: all agents agree (round 1)     | 38%     |
| olist     | 3x3 team: all agents agree (round 2)     | 30%     |
| olist     | One AI: all models give the same answer  | 85%     |
| bank      | Sales: all 2 models agree in round 1     | 88%     |
| bank      | Marketing: all 2 models agree in round 1 | 86%     |
| bank      | Finance: all 2 models agree in round 1   | 82%     |
| bank      | 3x3 team: all agents agree (round 1)     | 63%     |
| bank      | 3x3 team: all agents agree (round 2)     | 36%     |
| bank      | One AI: all models give the same answer  | 88%     |

## Table 11. Weights of the boosting-style vote (average over cases)

Weight = ln(accuracy / (1 - accuracy)) on the other clear-winner and trade-off cases; 0 = no better than chance. Similar weights mean the weighted vote behaves like a plain majority.

| agent             |   bank |   olist |
|:------------------|-------:|--------:|
| Finance (Llama)   |   2.05 |    3.71 |
| Finance (Qwen)    |   0.82 |    1.51 |
| Marketing (Llama) |   1.04 |    1.39 |
| Marketing (Qwen)  |   0.89 |    1.87 |
| Sales (Llama)     |   0.61 |    0.61 |
| Sales (Qwen)      |   0.41 |    0.02 |

## Table 12. Money at stake when the card order or the names change

Money at stake per 100 decisions = 100 x flip rate x average expected-value gap of the flipped cases.

| dataset   | bias                  | condition                                               | flipped cases   | average money at stake per flip   | money at stake per 100 decisions   |
|:----------|:----------------------|:--------------------------------------------------------|:----------------|:----------------------------------|:-----------------------------------|
| olist     | Position (order swap) | C1 One AI (Qwen)                                        | 52 of 170       | R$30                              | R$915                              |
| olist     | Position (order swap) | C2 One AI, 3 votes (Qwen)                               | 54 of 170       | R$31                              | R$999                              |
| olist     | Position (order swap) | C2-Jury: one answer each from Qwen + Llama              | 37 of 153       | R$27                              | R$649                              |
| olist     | Position (order swap) | C3 Team of 3 (Qwen), after discussion                   | 72 of 170       | R$47                              | R$1,986                            |
| olist     | Position (order swap) | C3-3x3 Team of 6 (2 models x 3 roles), after discussion | 72 of 150       | R$37                              | R$1,772                            |
| olist     | Letter (name swap)    | C1 One AI (Qwen)                                        | 46 of 170       | R$37                              | R$988                              |
| olist     | Letter (name swap)    | C2 One AI, 3 votes (Qwen)                               | 49 of 170       | R$39                              | R$1,113                            |
| olist     | Letter (name swap)    | C2-Jury: one answer each from Qwen + Llama              | 30 of 150       | R$38                              | R$770                              |
| olist     | Letter (name swap)    | C3 Team of 3 (Qwen), after discussion                   | 48 of 170       | R$48                              | R$1,365                            |
| olist     | Letter (name swap)    | C3-3x3 Team of 6 (2 models x 3 roles), after discussion | 8 of 146        | R$50                              | R$273                              |
| bank      | Position (order swap) | C1 One AI (Qwen)                                        | 56 of 170       | €60                               | €1,962                             |
| bank      | Position (order swap) | C2 One AI, 3 votes (Qwen)                               | 57 of 170       | €49                               | €1,646                             |
| bank      | Position (order swap) | C2-Jury: one answer each from Qwen + Llama              | 52 of 156       | €70                               | €2,325                             |
| bank      | Position (order swap) | C3 Team of 3 (Qwen), after discussion                   | 52 of 170       | €175                              | €5,361                             |
| bank      | Position (order swap) | C3-3x3 Team of 6 (2 models x 3 roles), after discussion | 48 of 154       | €76                               | €2,382                             |
| bank      | Letter (name swap)    | C1 One AI (Qwen)                                        | 15 of 170       | €147                              | €1,294                             |
| bank      | Letter (name swap)    | C2 One AI, 3 votes (Qwen)                               | 16 of 170       | €140                              | €1,322                             |
| bank      | Letter (name swap)    | C2-Jury: one answer each from Qwen + Llama              | 2 of 149        | €1                                | €1                                 |
| bank      | Letter (name swap)    | C3 Team of 3 (Qwen), after discussion                   | 42 of 170       | €105                              | €2,593                             |
| bank      | Letter (name swap)    | C3-3x3 Team of 6 (2 models x 3 roles), after discussion | 19 of 151       | €87                               | €1,091                             |

## Files in this folder

| File | What is in it |
|---|---|
| `table*.csv` | the tables of this report, ready for the written report |
| `evidence_models.csv` | Table 1: logistic regression vs bagging vs boosting |
| `decisions.csv` | one row per decision: dataset, case, version, repeat, way of deciding |
| `round1_votes.csv`, `agent_votes.csv` | every agent's vote (round 1, round 2) |
| `peer_pressure.csv` | every Finance answer in the peer-pressure test, per model |
| `bias_results.csv` | every bias indicator with its interval and verdict |
| `models/` | model check per model, with every answer, and one example answer |
| `<dataset>/cases.json` | the fresh cases |
| `<dataset>/round1/`, `<dataset>/round2/` | every raw AI answer, per case and model |
