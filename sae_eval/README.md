# SAE building and evaluation for GPT2 (IOI)

## Introduction
SAEs are used to learn the feature directions of a model, but the quality of those dictionaries has remained a black box. The main reason is that there is no ground truth to evaluate them against. Makelov et al. proposed a framework to evaluate a feature dictionary for a specific task, where the attributes of the task are known beforehand (like IOI).

Supervised feature dictionary: a ground truth dictionary built using the known attributes of the task. For IOI the attributes are IO (indirect object), S (the repeated name) and Pos (position of the IO: ABB or BAB). The dictionary has one feature direction for each value of an attribute (for example, one direction for each IO name). Since it is built from labels, it can be used as the ceiling to compare an SAE against.

The dictionaries are compared along three directions:
1. **Approximation:** How well the reconstruction of the dictionary preserves the task relevant information.
2. **Controllability:** How well the dictionary disentangles the task relevant features, i.e. the degree to which it can be used to control the model's behaviour. It has two parts:
   - the number of features that need to be changed to change the output (changing 200 features would trivially change the behaviour, a good dictionary needs only a few),
   - the magnitude of the edit, i.e. how much activation weight the edit removes (removing a feature with a huge weight is the same as replacing the entire activation, a good dictionary needs less weight to be patched).
3. **Interpretability:** How well the dictionary can be used to represent the model's behaviour on the task, i.e. whether the features found are relevant to the behaviour itself.

All of this is done on the S-inhibition heads found in [`circuit_discovery`](../circuit_discovery/). The code and outputs are in [`sae_building_and_evaluation.ipynb`](sae_building_and_evaluation.ipynb).

I chose the S-inhibition heads because of the steering experiment that follows this one. S-inhibition heads write to the queries of the name mover heads and tell them not to attend to S1 and S2. So if the features of an S-inhibition head can be controlled to inhibit IO instead of S, the change will pass on to the name mover heads and change the output (steering the model towards the subject's name). Before steering, I needed to know whether the SAEs of these heads can be trusted, which is what this evaluation is for.

## Setup
- **Heads:** The four S-inhibition heads 7.9, 7.3, 8.6 and 8.10.
- **Activation:** The output of the head before the output projection (o_proj), at the END token (the last token, where the model predicts the name). It is a 64 dimensional vector.
- **Data:** The 20k train prompts are used to build the supervised dictionary and to train the SAEs. The 5k test prompts are used for evaluation. Details of the dataset are in the [`circuit_discovery`](../circuit_discovery/) README.

## Supervised dictionary creation
The dictionary only needs the prompts, their labels (IO, S, Pos) and the head activations. For each head:

1. Collect the head's activation at END for all 20k train prompts.
2. Take the mean activation over all prompts, `E_a`. It captures the common part (grammar and syntax), while the part that changes with the task gets averaged out.
3. For each value of each attribute, take the mean activation of the prompts having that value and subtract `E_a`:

   `u_IO_Catherine = (avg activation over prompts with Catherine as IO) - (avg activation over all prompts)`

   This is done for IO (108 names), S (108 names) and Pos (ABB, BAB).
4. The reconstruction of a prompt is `E_a + u_IO + u_S + u_Pos` (the vectors of that prompt's IO, S and Pos).

How the dictionary looks:

```python
sup_dict = {
    "mean": E_a,                          # one vector, [d_head]
    "IO":  {"Catherine": u_IO_Catherine,  # one vector per name
            "Thomas":    u_IO_Thomas,
            ...},
    "S":   {"Catherine": u_S_Catherine,
            "Thomas":    u_S_Thomas,
            ...},
    "Pos": {"ABB": u_Pos_ABB,
            "BAB": u_Pos_BAB},
}
```

The reconstruction will not give exactly the same activation as the head output, there is always some leftover. To check how much, the fraction of variance unexplained (FVU) was calculated over the train prompts, `FVU = sum ||a - a_hat||^2 / sum ||a - E_a||^2`:

| Head | FVU | Variance explained |
|---|---|---|
| 7.9 | 0.124 | 88% |
| 7.3 | 0.436 | 56% |
| 8.6 | 0.121 | 88% |
| 8.10 | 0.136 | 86% |

The dictionaries of 7.9, 8.6 and 8.10 explain around 87% of the activation, which is acceptable. The dictionary of 7.3 explains only 56%, so it is a weaker ground truth than the others.

## SAEs being evaluated
Task specific SAEs were trained on the IOI distribution following Appendix A.11 of Makelov et al., one for each head.

- Architecture: a ReLU SAE with 1024 features (16 x 64), unit norm decoder, inputs scaled so that the activations have an l2 norm of 1 on average.
- Training: 16k of the train prompts, Adam (lr 1e-3), batch size 1024, 3000 epochs, dead features re-initialised every 500 epochs. The l1 coefficient was swept over 0.01, 0.05, 0.1, 0.3.
- Selection: a checkpoint was evaluated every 500 epochs. The best one per head was picked on the test split: fewer than 25 active features (L0) per example, then the highest logit difference recovered. If no checkpoint has fewer than 25 active features, the one with the highest logit difference recovered is taken (this happened for 7.3).

| Head | l1 coef | Epoch | Test L0 | Test logit diff recovered | Test FVU |
|---|---|---|---|---|---|
| 7.9 | 0.1 | 3000 | 22.6 | 0.908 | 0.981 |
| 7.3 | 0.1 | 1500 | 81.6 | 0.810 | 16.137 |
| 8.6 | 0.1 | 2000 | 10.5 | 0.952 | 0.386 |
| 8.10 | 0.3 | 3000 | 14.6 | 0.935 | 0.423 |

The test prompts use a template that the SAEs did not see in training, so the test FVU is much higher than on the held-out train prompts (for 7.3: 16.1 on test against 0.07). The SAE of 7.3 is the weakest: it keeps 81% of the logit difference but needs about 82 active features per example.

The trained SAEs are saved in `saes/` next to the notebook (not committed).

## Approximation
Both tests are run on the 5k test prompts, at the END token of the four heads. The score is the logit difference (logit(IO) - logit(S)), as a percentage of the original logit difference (3.379).

1. **Sufficiency:** Replace the activation of all four heads with the reconstruction (SAE or supervised dictionary) and check how much of the logit difference is kept.
2. **Necessity:** Replace the activation `A` of one head at a time with `mean + (A - A_cap)`, where `A_cap` is the reconstruction and `mean` is the mean activation of the head over the prompts of that template. The mean keeps the common part and averages out the task part, so what is left to the model is the common part plus whatever the dictionary did not capture. If the dictionary captured the task relevant information, the leftover has nothing useful and the logit difference should drop. If the model still performs well, the dictionary missed task relevant features.

Results (% of the original logit difference):

| Test | SAE | Supervised dictionary |
|---|---|---|
| Sufficiency (all four heads) | 98.7 | 100 |
| Necessity, 7.9 | 91.5 | 89.9 |
| Necessity, 7.3 | 84.8 | 86.7 |
| Necessity, 8.6 | 99.2 | 100 |
| Necessity, 8.10 | 92.2 | 92.9 |

Values above 100 are shown as 100 (the raw values are 113.3 for the supervised sufficiency and 100.2 for the supervised necessity of 8.6).

The reconstruction of both dictionaries is sufficient to keep the logit difference. In necessity the drop is small for every head, even for the supervised dictionary. This is because a single head is only a part of the circuit: replacing the head with its mean over the train prompts also keeps 90% (7.9), 96% (7.3), 83% (8.6) and 79% (8.10) of the logit difference.

## Controllability
The test is agnostic to feature labels, which are subjective and may not be useful as the model might interpret an attribute differently from humans. It is run for each attribute (S and Pos) and for each K = 2, 4, 6, where K is the maximum number of feature changes per head.

**Pairs:** Prompt pairs `(p_s, p_t)` that differ only in the attribute being edited. `p_s` is a test prompt (ABB) and `p_t` is its counterfactual:
- Pos: the two names of the first clause are swapped (ABB to BAB).
- S: the subject is replaced with another name (`name_C`) in both S slots.

**Algorithm** (pseudocode, the full code is in the notebook):

```text
for each attribute in (S, Pos) and each K in (2, 4, 6):
    for each pair (p_s, p_t):

        truth <- model's top prediction on p_s, with the END activation of the four
                 heads replaced by their values from p_t        # ground truth

        for each head in (7.9, 7.3, 8.6, 8.10):
            a_s, a_t <- END activation of the head on p_s and p_t
            z_s, z_t <- SAE features of a_s and a_t

            moves <- REMOVE feature i:  -z_s[i] * u_i    for every active i in z_s
                     ADD feature j:     +z_t[j] * u_j    for every active j in z_t
                     (u_i is the decoder direction of feature i)

            a_cur <- a_s
            repeat up to K times:
                gap   <- a_t - a_cur
                best  <- unused move c with the highest score = 2 (gap . c) - |c|^2
                stop if score(best) <= 0        # no move gets closer to a_t
                a_cur <- a_cur + best

            edited[head] <- a_cur
            weight[head] <- activation weight of the removed features, measured on
                            the SAE reconstruction of a_s

        prediction <- model's top prediction on p_s with edited[head] put back in all four heads
        correct    <- (prediction == truth)

    accuracy     <- average of correct
    avg_features <- average number of moves made per head
    avg_weight   <- average of weight over heads and pairs
```

**Baselines** (same pairs):
- No intervention (the floor): just run `p_s`.
- Supervised edit (the ceiling): swap one feature of the supervised dictionary, `a - u_old + u_new`. Its weight `w_supervised` is the weight of `u_old` in the supervised reconstruction. For this test the supervised dictionary is rebuilt on the activations of the pairs.

**Scores:**
- Edit success = `(accuracy - acc_none) / (acc_supervised - acc_none)`: 0 is the no-intervention floor and 1 is the supervised edit.
- Edit magnitude = `(avg_weight - w_supervised) / (1 - w_supervised)`: 0 is the cost of the supervised edit and 1 is replacing everything.

Results on 5000 test pairs:

*Position (ABB vs BAB):* no intervention accuracy 0.269, supervised accuracy 0.716, supervised weight 0.321

| K | Avg features | Avg weight | Accuracy | Edit success | Edit magnitude |
|---|---|---|---|---|---|
| 2 | 2.00 | 0.366 | 0.403 | 0.300 | 0.067 |
| 4 | 4.00 | 0.463 | 0.545 | 0.618 | 0.209 |
| 6 | 5.99 | 0.502 | 0.626 | 0.799 | 0.268 |

*Subject name (S):* no intervention accuracy 0.937, supervised accuracy 0.978, supervised weight 0.932

| K | Avg features | Avg weight | Accuracy | Edit success | Edit magnitude |
|---|---|---|---|---|---|
| 2 | 2.00 | 0.424 | 0.962 | 0.615 | -7.534 |
| 4 | 4.00 | 0.512 | 0.971 | 0.832 | -6.219 |
| 6 | 5.99 | 0.541 | 0.975 | 0.923 | -5.789 |

For Pos, editing 6 features per head reaches about 80% of the supervised edit's gain, at about a quarter of the way between the supervised cost and replacing everything. For S the floor is already high (0.937), so there is little to gain, and the SAE edits reach 62% to 92% of the supervised edit's gain. The edit magnitudes of S are negative because the SAE edits remove less weight than the supervised edit (0.42 to 0.54 against 0.932). They are also very large because `1 - w_supervised` is only 0.068, so they should not be compared with the paper's numbers.

## Interpretability
To be added.
