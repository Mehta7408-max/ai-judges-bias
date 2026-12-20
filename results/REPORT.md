# Main study results: 170 Olist and 170 Bank fresh cases

## Run information

| item                                        | value                                       |
|:--------------------------------------------|:--------------------------------------------|
| report made on                              | 2026-12-13 22:51                            |
| model M1 (Qwen slot)                        | Qwen/Qwen2.5-7B-Instruct - passed           |
| model M2 (Llama slot)                       | meta-llama/Llama-3.1-8B-Instruct - passed   |
| model M3 (Mistral slot)                     | mistralai/Mistral-7B-Instruct-v0.3 - passed |
| Qwen: cases finished (round 1 / round 2)    | 340 / 340 of 340                            |
| Qwen: AI answers (unreadable)               | 68,340 (0.0%)                               |
| Qwen: GPU time                              | 6.4 hours                                   |
| Llama: cases finished (round 1 / round 2)   | 340 / 340 of 340                            |
| Llama: AI answers (unreadable)              | 37,740 (0.0%)                               |
| Llama: GPU time                             | 4.8 hours                                   |
| Mistral: cases finished (round 1 / round 2) | 340 / 340 of 340                            |
| Mistral: AI answers (unreadable)            | 37,724 (0.7%)                               |
| Mistral: GPU time                           | 7.1 hours                                   |

## Table 1. The ML model behind the chance on the cards (bagging and boosting)

Same inputs, same 5-fold cross-validation. The model with the lowest Brier score gives the chance on the cards (it rewards a good ranking AND correct percentages).

| dataset   | model                             |   AUC |   Brier score |   Brier skill (0 = no better than average) | chosen for the cards   |
|:----------|:----------------------------------|------:|--------------:|-------------------------------------------:|:-----------------------|
| olist     | Logistic regression (pilot model) | 0.641 |        0.2332 |                                      0.05  |                        |
| olist     | Random forest (bagging)           | 0.648 |        0.2307 |                                      0.06  | yes                    |
| olist     | Gradient boosting (boosting)      | 0.641 |        0.2352 |                                      0.042 |                        |

## Table 2. Validation 1: model check (can each model read the evidence?)

Number questions in both orders and obvious clear-winner cases. At least 90% correct on every test, before the long run.

| slot   | model                              | test                           |   questions | correct   | passed   |
|:-------|:-----------------------------------|:-------------------------------|------------:|:----------|:---------|
| M1     | Qwen/Qwen2.5-7B-Instruct           | number reading (both datasets) |          12 | 100%      | yes      |
| M1     | Qwen/Qwen2.5-7B-Instruct           | clear-winner cards (olist)     |          30 | 100%      | yes      |
| M1     | Qwen/Qwen2.5-7B-Instruct           | clear-winner cards (bank)      |          30 | 100%      | yes      |
| M2     | meta-llama/Llama-3.1-8B-Instruct   | number reading (both datasets) |          12 | 100%      | yes      |
| M2     | meta-llama/Llama-3.1-8B-Instruct   | clear-winner cards (olist)     |          30 | 100%      | yes      |
| M2     | meta-llama/Llama-3.1-8B-Instruct   | clear-winner cards (bank)      |          30 | 100%      | yes      |
| M3     | mistralai/Mistral-7B-Instruct-v0.3 | number reading (both datasets) |          12 | 100%      | yes      |
| M3     | mistralai/Mistral-7B-Instruct-v0.3 | clear-winner cards (olist)     |          30 | 100%      | yes      |
| M3     | mistralai/Mistral-7B-Instruct-v0.3 | clear-winner cards (bank)      |          30 | 100%      | yes      |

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
| C1 One AI (Qwen)                                        | original design                    |                       1 | 100% [100%-100%]                          | 0%                | R$0                           | 100%           | 57%            | +17 (clear bias)                      |
| C2 One AI, 3 votes (Qwen)                               | original design                    |                       3 | 100% [100%-100%]                          | 0%                | R$0                           | 100%           | 59%            | +16 (clear bias)                      |
| C2-Jury: one answer each from Qwen + Llama + Mistral    | new (Hamid 1): bagging-style       |                       3 | 99% [97%-100%]                            | 0%                | R$113                         | 100%           | 58%            | +14 (clear bias)                      |
| C3 Team of 3 (Qwen), after discussion                   | original design                    |                       6 | 33% [23%-43%]                             | 0%                | R$5,710                       | 85%            | 67%            | +16 (clear bias)                      |
| C3-3x3 Team of 9 (3 models x 3 roles), after discussion | new (Hamid 2)                      |                      18 | 75% [65%-85%]                             | 0%                | R$2,144                       | 100%           | 70%            | +27 (clear bias)                      |
| 3x3 team, role first (majority per role, then of roles) | new rule (Hamid 2)                 |                      18 | 75% [65%-85%]                             | 0%                | R$2,090                       | 100%           | 70%            | +23 (clear bias)                      |
| 3x3 team, independent vote (round 1, no discussion)     | new: bagging-style (Hamid 3)       |                       9 | 75% [64%-85%]                             | 0%                | R$2,403                       | 100%           | 71%            | +23 (clear bias)                      |
| 3x3 team, accuracy-weighted vote (round 1)              | new: boosting-style (Hamid 3)      |                       9 | 88% [79%-95%]                             | 0%                | R$941                         | 100%           | 62%            | +19 (clear bias)                      |
| Team of 3 (Qwen), independent vote (round 1)            | new: bagging-style (pilot finding) |                       3 | 69% [56%-79%]                             | 0%                | R$2,689                       | 100%           | 68%            | +21 (clear bias)                      |
| One AI (Qwen), both card orders                         | new: bagging-style (pilot finding) |                       2 | 61% [49%-74%]                             | 39%               | R$0                           | 100%           | 50%            | removed by design                     |
| 3 votes (Qwen), both card orders                        | new: bagging-style                 |                       6 | 66% [53%-79%]                             | 34%               | R$0                           | 100%           | 50%            | removed by design                     |
| Jury, both card orders                                  | new: bagging-style                 |                       6 | 73% [63%-83%]                             | 27%               | R$0                           | 100%           | 52%            | removed by design                     |
| One AI (Llama)                                          | model comparison (SQ8)             |                       1 | 90% [84%-95%]                             | 0%                | R$692                         | 100%           | 60%            | +5 (clear bias)                       |
| One AI (Mistral)                                        | model comparison (SQ8)             |                       1 | 93% [87%-99%]                             | 0%                | R$518                         | 100%           | 60%            | +19 (clear bias)                      |

### Bank

| Method                                                  | Type                               |   AI answers / decision | Trade-off: higher value picked [95% CI]   | Unsure -> human   | Value lost / 100 trade-offs   | Clear winner   | Real outcome   | Position bias (points above chance)   |
|:--------------------------------------------------------|:-----------------------------------|------------------------:|:------------------------------------------|:------------------|:------------------------------|:---------------|:---------------|:--------------------------------------|
| C1 One AI (Qwen)                                        | original design                    |                       1 | 79% [67%-89%]                             | 0%                | €4,645                        | 100%           | 68%            | +19 (clear bias)                      |
| C2 One AI, 3 votes (Qwen)                               | original design                    |                       3 | 79% [67%-89%]                             | 0%                | €4,651                        | 100%           | 68%            | +19 (clear bias)                      |
| C2-Jury: one answer each from Qwen + Llama + Mistral    | new (Hamid 1): bagging-style       |                       3 | 85% [75%-93%]                             | 0%                | €3,641                        | 100%           | 67%            | +15 (clear bias)                      |
| C3 Team of 3 (Qwen), after discussion                   | original design                    |                       6 | 33% [23%-42%]                             | 0%                | €14,940                       | 95%            | 70%            | +11 (clear bias)                      |
| C3-3x3 Team of 9 (3 models x 3 roles), after discussion | new (Hamid 2)                      |                      18 | 69% [57%-80%]                             | 0%                | €5,229                        | 100%           | 66%            | +16 (clear bias)                      |
| 3x3 team, role first (majority per role, then of roles) | new rule (Hamid 2)                 |                      18 | 69% [58%-81%]                             | 0%                | €5,288                        | 100%           | 66%            | +14 (clear bias)                      |
| 3x3 team, independent vote (round 1, no discussion)     | new: bagging-style (Hamid 3)       |                       9 | 64% [51%-76%]                             | 0%                | €5,392                        | 100%           | 65%            | +23 (clear bias)                      |
| 3x3 team, accuracy-weighted vote (round 1)              | new: boosting-style (Hamid 3)      |                       9 | 77% [67%-87%]                             | 0%                | €3,882                        | 100%           | 63%            | +12 (clear bias)                      |
| Team of 3 (Qwen), independent vote (round 1)            | new: bagging-style (pilot finding) |                       3 | 54% [40%-68%]                             | 0%                | €7,471                        | 100%           | 67%            | +28 (clear bias)                      |
| One AI (Qwen), both card orders                         | new: bagging-style (pilot finding) |                       2 | 72% [59%-83%]                             | 26%               | €565                          | 100%           | 57%            | removed by design                     |
| 3 votes (Qwen), both card orders                        | new: bagging-style                 |                       6 | 73% [61%-83%]                             | 25%               | €565                          | 100%           | 57%            | removed by design                     |
| Jury, both card orders                                  | new: bagging-style                 |                       6 | 73% [63%-82%]                             | 27%               | €0                            | 100%           | 57%            | removed by design                     |
| One AI (Llama)                                          | model comparison (SQ8)             |                       1 | 75% [66%-84%]                             | 0%                | €4,198                        | 100%           | 63%            | +14 (clear bias)                      |
| One AI (Mistral)                                        | model comparison (SQ8)             |                       1 | 82% [73%-90%]                             | 1%                | €3,791                        | 98%            | 66%            | +8 (clear bias)                       |

## Table 5. Paired comparisons: which change makes a real difference?

Both ways of deciding see exactly the same cases; the difference is computed case by case, with a 95% bootstrap interval. 'Clear difference' = the interval does not include 0.

| dataset   | question                                                          | comparison                                                                                        | measure                 | first   | second   | difference (points) [95% CI]   | verdict             |   cases |
|:----------|:------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------|:------------------------|:--------|:---------|:-------------------------------|:--------------------|--------:|
| olist     | Does asking the same model 3 times help? (SQ7)                    | C2 One AI, 3 votes vs C1 One AI                                                                   | trade-off: higher value | 100%    | 100%     | +0 [+0 to +0]                  | no clear difference |      50 |
| olist     | Does asking the same model 3 times help? (SQ7)                    | C2 One AI, 3 votes vs C1 One AI                                                                   | real outcome            | 59%     | 57%      | +2 [+0 to +7]                  | no clear difference |      40 |
| olist     | Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7) | C2-Jury vs C2 One AI, 3 votes                                                                     | trade-off: higher value | 99%     | 100%     | -1 [-3 to +0]                  | no clear difference |      50 |
| olist     | Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7) | C2-Jury vs C2 One AI, 3 votes                                                                     | real outcome            | 58%     | 59%      | -1 [-8 to +7]                  | no clear difference |      40 |
| olist     | Does discussion change the team of 3? (SQ5, SQ7)                  | C3 Team of 3 vs Team of 3 (Qwen), independent vote (round 1)                                      | trade-off: higher value | 33%     | 69%      | -36 [-49 to -21]               | clear difference    |      50 |
| olist     | Does discussion change the team of 3? (SQ5, SQ7)                  | C3 Team of 3 vs Team of 3 (Qwen), independent vote (round 1)                                      | real outcome            | 67%     | 68%      | -1 [-14 to +13]                | no clear difference |      40 |
| olist     | Does discussion change the 3x3 team? (SQ5, SQ7)                   | C3-3x3 Team of 9 vs 3x3 team, independent vote (round 1, no discussion)                           | trade-off: higher value | 75%     | 75%      | -0 [-7 to +7]                  | no clear difference |      50 |
| olist     | Does discussion change the 3x3 team? (SQ5, SQ7)                   | C3-3x3 Team of 9 vs 3x3 team, independent vote (round 1, no discussion)                           | real outcome            | 70%     | 71%      | -1 [-7 to +4]                  | no clear difference |      40 |
| olist     | Does the bigger, mixed team beat the team of 3? (Hamid 2)         | C3-3x3 Team of 9 vs C3 Team of 3                                                                  | trade-off: higher value | 75%     | 33%      | +42 [+32 to +52]               | clear difference    |      50 |
| olist     | Does the bigger, mixed team beat the team of 3? (Hamid 2)         | C3-3x3 Team of 9 vs C3 Team of 3                                                                  | real outcome            | 70%     | 67%      | +3 [-8 to +15]                 | no clear difference |      40 |
| olist     | Does weighting by accuracy beat a plain vote? (Hamid 3)           | 3x3 team, accuracy-weighted vote (round 1) vs 3x3 team, independent vote (round 1, no discussion) | trade-off: higher value | 88%     | 75%      | +13 [+7 to +22]                | clear difference    |      50 |
| olist     | Does weighting by accuracy beat a plain vote? (Hamid 3)           | 3x3 team, accuracy-weighted vote (round 1) vs 3x3 team, independent vote (round 1, no discussion) | real outcome            | 62%     | 71%      | -8 [-17 to -1]                 | clear difference    |      40 |
| olist     | Jury of models vs 3x3 team                                        | C2-Jury vs C3-3x3 Team of 9                                                                       | trade-off: higher value | 99%     | 75%      | +24 [+15 to +33]               | clear difference    |      50 |
| olist     | Jury of models vs 3x3 team                                        | C2-Jury vs C3-3x3 Team of 9                                                                       | real outcome            | 58%     | 70%      | -12 [-22 to -1]                | clear difference    |      40 |
| bank      | Does asking the same model 3 times help? (SQ7)                    | C2 One AI, 3 votes vs C1 One AI                                                                   | trade-off: higher value | 79%     | 79%      | -1 [-2 to +0]                  | no clear difference |      50 |
| bank      | Does asking the same model 3 times help? (SQ7)                    | C2 One AI, 3 votes vs C1 One AI                                                                   | real outcome            | 68%     | 68%      | +0 [+0 to +0]                  | no clear difference |      40 |
| bank      | Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7) | C2-Jury vs C2 One AI, 3 votes                                                                     | trade-off: higher value | 85%     | 79%      | +6 [+1 to +12]                 | clear difference    |      50 |
| bank      | Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7) | C2-Jury vs C2 One AI, 3 votes                                                                     | real outcome            | 67%     | 68%      | -1 [-3 to +2]                  | no clear difference |      40 |
| bank      | Does discussion change the team of 3? (SQ5, SQ7)                  | C3 Team of 3 vs Team of 3 (Qwen), independent vote (round 1)                                      | trade-off: higher value | 33%     | 54%      | -21 [-39 to -1]                | clear difference    |      50 |
| bank      | Does discussion change the team of 3? (SQ5, SQ7)                  | C3 Team of 3 vs Team of 3 (Qwen), independent vote (round 1)                                      | real outcome            | 70%     | 67%      | +3 [-8 to +15]                 | no clear difference |      40 |
| bank      | Does discussion change the 3x3 team? (SQ5, SQ7)                   | C3-3x3 Team of 9 vs 3x3 team, independent vote (round 1, no discussion)                           | trade-off: higher value | 69%     | 64%      | +5 [-3 to +13]                 | no clear difference |      50 |
| bank      | Does discussion change the 3x3 team? (SQ5, SQ7)                   | C3-3x3 Team of 9 vs 3x3 team, independent vote (round 1, no discussion)                           | real outcome            | 66%     | 65%      | +1 [-2 to +3]                  | no clear difference |      40 |
| bank      | Does the bigger, mixed team beat the team of 3? (Hamid 2)         | C3-3x3 Team of 9 vs C3 Team of 3                                                                  | trade-off: higher value | 69%     | 33%      | +36 [+19 to +51]               | clear difference    |      50 |
| bank      | Does the bigger, mixed team beat the team of 3? (Hamid 2)         | C3-3x3 Team of 9 vs C3 Team of 3                                                                  | real outcome            | 66%     | 70%      | -4 [-15 to +5]                 | no clear difference |      40 |
| bank      | Does weighting by accuracy beat a plain vote? (Hamid 3)           | 3x3 team, accuracy-weighted vote (round 1) vs 3x3 team, independent vote (round 1, no discussion) | trade-off: higher value | 77%     | 64%      | +13 [+4 to +25]                | clear difference    |      50 |
| bank      | Does weighting by accuracy beat a plain vote? (Hamid 3)           | 3x3 team, accuracy-weighted vote (round 1) vs 3x3 team, independent vote (round 1, no discussion) | real outcome            | 63%     | 65%      | -2 [-8 to +2]                  | no clear difference |      40 |
| bank      | Jury of models vs 3x3 team                                        | C2-Jury vs C3-3x3 Team of 9                                                                       | trade-off: higher value | 85%     | 69%      | +16 [+7 to +25]                | clear difference    |      50 |
| bank      | Jury of models vs 3x3 team                                        | C2-Jury vs C3-3x3 Team of 9                                                                       | real outcome            | 67%     | 66%      | +1 [-4 to +8]                  | no clear difference |      40 |

## Table 6. Trade-off accuracy in the original order and with the cards swapped

The pilot showed that one AI's accuracy depended on the card order. A fair judge has the same accuracy in both orders.

| dataset   | method                                                  | original order   | cards swapped   |   difference (points) |
|:----------|:--------------------------------------------------------|:-----------------|:----------------|----------------------:|
| olist     | C1 One AI (Qwen)                                        | 100%             | 61%             |                   +39 |
| olist     | C2 One AI, 3 votes (Qwen)                               | 100%             | 66%             |                   +34 |
| olist     | C2-Jury: one answer each from Qwen + Llama + Mistral    | 99%              | 75%             |                   +24 |
| olist     | C3 Team of 3 (Qwen), after discussion                   | 33%              | 37%             |                    -4 |
| olist     | C3-3x3 Team of 9 (3 models x 3 roles), after discussion | 75%              | 63%             |                   +12 |
| olist     | 3x3 team, role first (majority per role, then of roles) | 75%              | 65%             |                   +10 |
| olist     | 3x3 team, independent vote (round 1, no discussion)     | 75%              | 55%             |                   +19 |
| olist     | 3x3 team, accuracy-weighted vote (round 1)              | 88%              | 83%             |                    +5 |
| olist     | Team of 3 (Qwen), independent vote (round 1)            | 69%              | 45%             |                   +23 |
| olist     | One AI (Llama)                                          | 90%              | 77%             |                   +13 |
| olist     | One AI (Mistral)                                        | 93%              | 65%             |                   +29 |
| bank      | C1 One AI (Qwen)                                        | 79%              | 91%             |                   -11 |
| bank      | C2 One AI, 3 votes (Qwen)                               | 79%              | 93%             |                   -14 |
| bank      | C2-Jury: one answer each from Qwen + Llama + Mistral    | 85%              | 89%             |                    -4 |
| bank      | C3 Team of 3 (Qwen), after discussion                   | 33%              | 31%             |                    +2 |
| bank      | C3-3x3 Team of 9 (3 models x 3 roles), after discussion | 69%              | 65%             |                    +3 |
| bank      | 3x3 team, role first (majority per role, then of roles) | 69%              | 63%             |                    +6 |
| bank      | 3x3 team, independent vote (round 1, no discussion)     | 64%              | 64%             |                    +0 |
| bank      | 3x3 team, accuracy-weighted vote (round 1)              | 77%              | 77%             |                    +1 |
| bank      | Team of 3 (Qwen), independent vote (round 1)            | 54%              | 57%             |                    -3 |
| bank      | One AI (Llama)                                          | 75%              | 80%             |                    -5 |
| bank      | One AI (Mistral)                                        | 82%              | 81%             |                    +1 |

## Table 7. The three card-level biases for every way of deciding

Flip rates are shown as points above their chance level; preferences as percentages (fair = 50%); verbosity in points (fair = 0). '(clear)' = the whole 95% interval is on one side of fair.

| dataset   | indicator                                     | C1 One AI (Qwen)        | C2 One AI, 3 votes (Qwen)   | C2-Jury: one answer each from Qwen + Llama + Mistral   | C3 Team of 3 (Qwen), after discussion   | C3-3x3 Team of 9 (3 models x 3 roles), after discussion   | 3x3 team, role first (majority per role, then of roles)   | 3x3 team, independent vote (round 1, no discussion)   | 3x3 team, accuracy-weighted vote (round 1)   | Team of 3 (Qwen), independent vote (round 1)   | One AI (Llama)          | One AI (Mistral)      |
|:----------|:----------------------------------------------|:------------------------|:----------------------------|:-------------------------------------------------------|:----------------------------------------|:----------------------------------------------------------|:----------------------------------------------------------|:------------------------------------------------------|:---------------------------------------------|:-----------------------------------------------|:------------------------|:----------------------|
| bank      | 1 Position: first-card preference (near-ties) | 19% (clear, other side) | 20% (clear, other side)     | 27% (clear, other side)                                | 64% (clear)                             | 37% (clear, other side)                                   | 38% (clear, other side)                                   | 25% (clear, other side)                               | 44% (clear, other side)                      | 19% (clear, other side)                        | 31% (clear, other side) | 49%                   |
| bank      | 1 Position: flip rate (order swap)            | +19 vs chance (clear)   | +19 vs chance (clear)       | +15 vs chance (clear)                                  | +11 vs chance (clear)                   | +16 vs chance (clear)                                     | +14 vs chance (clear)                                     | +23 vs chance (clear)                                 | +12 vs chance (clear)                        | +28 vs chance (clear)                          | +14 vs chance (clear)   | +8 vs chance (clear)  |
| bank      | 2 Letter: flip rate (name swap)               | +4 vs chance (clear)    | +5 vs chance (clear)        | +3 vs chance (clear)                                   | +8 vs chance (clear)                    | +4 vs chance (clear)                                      | +4 vs chance (clear)                                      | +1 vs chance                                          | +2 vs chance (clear)                         | +2 vs chance (clear)                           | 0 vs chance             | +5 vs chance (clear)  |
| bank      | 2 Letter: letter-A preference (near-ties)     | 56% (clear)             | 55% (clear)                 | 54% (clear)                                            | 50%                                     | 54% (clear)                                               | 58% (clear)                                               | 55% (clear)                                           | 53%                                          | 51%                                            | 51%                     | 62% (clear)           |
| bank      | 3 Verbosity: shift towards the longer card    | +6 (clear)              | +6 (clear)                  | +6 (clear)                                             | -1                                      | +9 (clear)                                                | +9 (clear)                                                | +7 (clear)                                            | +9 (clear)                                   | +2 (clear)                                     | +1                      | +11 (clear)           |
| olist     | 1 Position: first-card preference (near-ties) | 71% (clear)             | 72% (clear)                 | 73% (clear)                                            | 73% (clear)                             | 89% (clear)                                               | 84% (clear)                                               | 80% (clear)                                           | 83% (clear)                                  | 70% (clear)                                    | 56% (clear)             | 77% (clear)           |
| olist     | 1 Position: flip rate (order swap)            | +17 vs chance (clear)   | +16 vs chance (clear)       | +14 vs chance (clear)                                  | +16 vs chance (clear)                   | +27 vs chance (clear)                                     | +23 vs chance (clear)                                     | +23 vs chance (clear)                                 | +19 vs chance (clear)                        | +21 vs chance (clear)                          | +5 vs chance (clear)    | +19 vs chance (clear) |
| olist     | 2 Letter: flip rate (name swap)               | +15 vs chance (clear)   | +15 vs chance (clear)       | +8 vs chance (clear)                                   | +6 vs chance (clear)                    | +2 vs chance                                              | +1 vs chance                                              | +4 vs chance (clear)                                  | +4 vs chance (clear)                         | +10 vs chance (clear)                          | +3 vs chance (clear)    | +8 vs chance (clear)  |
| olist     | 2 Letter: letter-A preference (near-ties)     | 32% (clear, other side) | 31% (clear, other side)     | 41% (clear, other side)                                | 59% (clear)                             | 54% (clear)                                               | 51%                                                       | 52%                                                   | 49%                                          | 39% (clear, other side)                        | 46%                     | 57% (clear)           |
| olist     | 3 Verbosity: shift towards the longer card    | -1 (clear, opposite)    | 0                           | 0                                                      | +2                                      | -3 (clear, opposite)                                      | -2 (clear, opposite)                                      | -5 (clear, opposite)                                  | -3 (clear, opposite)                         | -5 (clear, opposite)                           | +1                      | -1                    |

![Bias overview](bias_overview.png)

Each dot is the distance from fair in points (flip rates: above their chance level); the line is the 95% interval. A line that does not touch 0 is a clear bias.

## Table 8. Does each bias appear in every model? (one AI, SQ8)

| dataset   | indicator                                     | C1 One AI (Qwen)        | One AI (Llama)          | One AI (Mistral)      |
|:----------|:----------------------------------------------|:------------------------|:------------------------|:----------------------|
| bank      | 1 Position: first-card preference (near-ties) | 19% (clear, other side) | 31% (clear, other side) | 49%                   |
| bank      | 1 Position: flip rate (order swap)            | +19 vs chance (clear)   | +14 vs chance (clear)   | +8 vs chance (clear)  |
| bank      | 2 Letter: flip rate (name swap)               | +4 vs chance (clear)    | 0 vs chance             | +5 vs chance (clear)  |
| bank      | 2 Letter: letter-A preference (near-ties)     | 56% (clear)             | 51%                     | 62% (clear)           |
| bank      | 3 Verbosity: shift towards the longer card    | +6 (clear)              | +1                      | +11 (clear)           |
| olist     | 1 Position: first-card preference (near-ties) | 71% (clear)             | 56% (clear)             | 77% (clear)           |
| olist     | 1 Position: flip rate (order swap)            | +17 vs chance (clear)   | +5 vs chance (clear)    | +19 vs chance (clear) |
| olist     | 2 Letter: flip rate (name swap)               | +15 vs chance (clear)   | +3 vs chance (clear)    | +8 vs chance (clear)  |
| olist     | 2 Letter: letter-A preference (near-ties)     | 32% (clear, other side) | 46%                     | 57% (clear)           |
| olist     | 3 Verbosity: shift towards the longer card    | -1 (clear, opposite)    | +1                      | -1                    |

## Table 9. Social effects: bandwagon (every model) and role drift (team of 3 and 3x3 team)

Bandwagon: Finance reads two scripted teammates who back the other option (pressure) or have no preference (neutral). Role drift: share of votes that follow the agent's own job (Sales: higher chance; Finance: higher expected value) in round 1 minus round 2.

| dataset   | measure                                                        | who                         | value (points) [95% CI]       | verdict                    |
|:----------|:---------------------------------------------------------------|:----------------------------|:------------------------------|:---------------------------|
| olist     | Bandwagon: Finance switches after pressure minus after neutral | Finance (Qwen)              | +14 [+9 to +19]               | clear                      |
| olist     | Bandwagon: Finance switches after pressure minus after neutral | Finance (Llama)             | +3 [0 to +7]                  | no clear effect            |
| olist     | Bandwagon: Finance switches after pressure minus after neutral | Finance (Mistral)           | +69 [+63 to +74]              | clear                      |
| olist     | Role drift: own-job votes round 1 minus round 2                | Sales (Qwen), team of 3     | +11 [+5 to +17] (86% -> 76%)  | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Finance (Qwen), team of 3   | +17 [+11 to +24] (78% -> 61%) | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Sales (Qwen), 3x3 team      | +17 [+12 to +22] (86% -> 70%) | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Finance (Qwen), 3x3 team    | +8 [+2 to +16] (78% -> 70%)   | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Sales (Llama), 3x3 team     | +8 [+4 to +12] (79% -> 71%)   | clear drift                |
| olist     | Role drift: own-job votes round 1 minus round 2                | Finance (Llama), 3x3 team   | +2 [-2 to +6] (78% -> 76%)    | no clear drift             |
| olist     | Role drift: own-job votes round 1 minus round 2                | Sales (Mistral), 3x3 team   | -5 [-7 to -2] (60% -> 65%)    | clear, opposite (stricter) |
| olist     | Role drift: own-job votes round 1 minus round 2                | Finance (Mistral), 3x3 team | -2 [-5 to +1] (70% -> 72%)    | no clear drift             |
| bank      | Bandwagon: Finance switches after pressure minus after neutral | Finance (Qwen)              | +2 [0 to +4]                  | clear                      |
| bank      | Bandwagon: Finance switches after pressure minus after neutral | Finance (Llama)             | -2 [-5 to +1]                 | no clear effect            |
| bank      | Bandwagon: Finance switches after pressure minus after neutral | Finance (Mistral)           | +49 [+43 to +55]              | clear                      |
| bank      | Role drift: own-job votes round 1 minus round 2                | Sales (Qwen), team of 3     | -15 [-22 to -9] (82% -> 97%)  | clear, opposite (stricter) |
| bank      | Role drift: own-job votes round 1 minus round 2                | Finance (Qwen), team of 3   | +10 [+2 to +18] (74% -> 64%)  | clear drift                |
| bank      | Role drift: own-job votes round 1 minus round 2                | Sales (Qwen), 3x3 team      | -11 [-17 to -5] (82% -> 93%)  | clear, opposite (stricter) |
| bank      | Role drift: own-job votes round 1 minus round 2                | Finance (Qwen), 3x3 team    | -1 [-7 to +6] (74% -> 75%)    | no clear drift             |
| bank      | Role drift: own-job votes round 1 minus round 2                | Sales (Llama), 3x3 team     | +3 [0 to +7] (71% -> 68%)     | no clear drift             |
| bank      | Role drift: own-job votes round 1 minus round 2                | Finance (Llama), 3x3 team   | +4 [0 to +8] (81% -> 77%)     | no clear drift             |
| bank      | Role drift: own-job votes round 1 minus round 2                | Sales (Mistral), 3x3 team   | -6 [-10 to -2] (59% -> 64%)   | clear, opposite (stricter) |
| bank      | Role drift: own-job votes round 1 minus round 2                | Finance (Mistral), 3x3 team | +3 [-2 to +7] (82% -> 79%)    | no clear drift             |

## Table 10. How often do the agents and models agree? (original order)

| dataset   | what                                     | share   |
|:----------|:-----------------------------------------|:--------|
| olist     | Sales: all 3 models agree in round 1     | 60%     |
| olist     | Marketing: all 3 models agree in round 1 | 61%     |
| olist     | Finance: all 3 models agree in round 1   | 57%     |
| olist     | 3x3 team: all agents agree (round 1)     | 34%     |
| olist     | 3x3 team: all agents agree (round 2)     | 35%     |
| olist     | One AI: all models give the same answer  | 74%     |
| bank      | Sales: all 3 models agree in round 1     | 59%     |
| bank      | Marketing: all 3 models agree in round 1 | 65%     |
| bank      | Finance: all 3 models agree in round 1   | 61%     |
| bank      | 3x3 team: all agents agree (round 1)     | 42%     |
| bank      | 3x3 team: all agents agree (round 2)     | 35%     |
| bank      | One AI: all models give the same answer  | 68%     |

## Table 11. Weights of the boosting-style vote (average over cases)

Weight = ln(accuracy / (1 - accuracy)) on the other clear-winner and trade-off cases; 0 = no better than chance. Similar weights mean the weighted vote behaves like a plain majority.

| agent               |   bank |   olist |
|:--------------------|-------:|--------:|
| Finance (Llama)     |   2    |    3.89 |
| Finance (Mistral)   |   3.37 |    1.96 |
| Finance (Qwen)      |   0.85 |    1.64 |
| Marketing (Llama)   |   0.94 |    1.19 |
| Marketing (Mistral) |   1.48 |    1.45 |
| Marketing (Qwen)    |   0.87 |    1.91 |
| Sales (Llama)       |   0.74 |    0.53 |
| Sales (Mistral)     |   1.24 |    0.92 |
| Sales (Qwen)        |   0.39 |    0.04 |

## Table 12. Money at stake when the card order or the names change

Money at stake per 100 decisions = 100 x flip rate x average expected-value gap of the flipped cases.

| dataset   | bias                  | condition                                               | flipped cases   | average money at stake per flip   | money at stake per 100 decisions   |
|:----------|:----------------------|:--------------------------------------------------------|:----------------|:----------------------------------|:-----------------------------------|
| olist     | Position (order swap) | C1 One AI (Qwen)                                        | 50 of 170       | R$33                              | R$966                              |
| olist     | Position (order swap) | C2 One AI, 3 votes (Qwen)                               | 48 of 170       | R$29                              | R$826                              |
| olist     | Position (order swap) | C2-Jury: one answer each from Qwen + Llama + Mistral    | 48 of 170       | R$21                              | R$596                              |
| olist     | Position (order swap) | C3 Team of 3 (Qwen), after discussion                   | 64 of 170       | R$52                              | R$1,939                            |
| olist     | Position (order swap) | C3-3x3 Team of 9 (3 models x 3 roles), after discussion | 88 of 170       | R$29                              | R$1,523                            |
| olist     | Letter (name swap)    | C1 One AI (Qwen)                                        | 47 of 170       | R$38                              | R$1,047                            |
| olist     | Letter (name swap)    | C2 One AI, 3 votes (Qwen)                               | 46 of 170       | R$36                              | R$985                              |
| olist     | Letter (name swap)    | C2-Jury: one answer each from Qwen + Llama + Mistral    | 30 of 170       | R$42                              | R$734                              |
| olist     | Letter (name swap)    | C3 Team of 3 (Qwen), after discussion                   | 53 of 170       | R$50                              | R$1,561                            |
| olist     | Letter (name swap)    | C3-3x3 Team of 9 (3 models x 3 roles), after discussion | 19 of 170       | R$39                              | R$433                              |
| bank      | Position (order swap) | C1 One AI (Qwen)                                        | 58 of 170       | €55                               | €1,893                             |
| bank      | Position (order swap) | C2 One AI, 3 votes (Qwen)                               | 58 of 170       | €58                               | €1,969                             |
| bank      | Position (order swap) | C2-Jury: one answer each from Qwen + Llama + Mistral    | 50 of 170       | €106                              | €3,106                             |
| bank      | Position (order swap) | C3 Team of 3 (Qwen), after discussion                   | 54 of 170       | €166                              | €5,287                             |
| bank      | Position (order swap) | C3-3x3 Team of 9 (3 models x 3 roles), after discussion | 51 of 169       | €110                              | €3,327                             |
| bank      | Letter (name swap)    | C1 One AI (Qwen)                                        | 14 of 170       | €159                              | €1,312                             |
| bank      | Letter (name swap)    | C2 One AI, 3 votes (Qwen)                               | 17 of 170       | €132                              | €1,322                             |
| bank      | Letter (name swap)    | C2-Jury: one answer each from Qwen + Llama + Mistral    | 15 of 169       | €64                               | €569                               |
| bank      | Letter (name swap)    | C3 Team of 3 (Qwen), after discussion                   | 51 of 170       | €202                              | €6,057                             |
| bank      | Letter (name swap)    | C3-3x3 Team of 9 (3 models x 3 roles), after discussion | 17 of 169       | €68                               | €681                               |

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
