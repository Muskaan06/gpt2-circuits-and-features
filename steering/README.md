# Steering GPT2 through feature clamping

## Introduction
The model's beliefs are represented by features, so changing the activation of a feature can change what the model generates. This idea comes from Anthropic's Scaling Monosemanticity work, where clamping the feature that represents the Golden Gate Bridge made the model bring up the Golden Gate Bridge in almost any answer.

In this experiment the same idea is used on the IOI task. On a prompt like "Then, Hugh and Ivan were working at the temple. Ivan decided to give a bag to" the model usually answers the indirect object (Hugh). The aim is to steer the model to answer the subject's name (Ivan) instead, by clamping the features of the S-inhibition heads.

S-inhibition heads were chosen because they sit right before the name mover heads. They write to the queries of the name movers and tell them not to attend to S1 and S2. If an S-inhibition head is made to inhibit IO instead of S, the name movers will move S and the output changes. The SAEs of these heads (trained and evaluated in [`sae_eval`](../sae_eval/)) are used to find and clamp the features. The code and outputs are in [`steering_through_feature_clamping.ipynb`](steering_through_feature_clamping.ipynb).

## Setup
- **Heads:** The four S-inhibition heads 7.9, 7.3, 8.6 and 8.10, each with its own SAE (64 dimensional input at the END token, 1024 features). S features are searched in all four, but only 7.9 and 8.10 are clamped (see below).
- **Feature search:** on the 20k train prompts.
- **Steering and results:** on the 5k test prompts.

## Algorithm
The idea is to find the features that fire when the model sees the repeated name (S) and clamp them.

### Finding the S features
1. For every train prompt, make a counterfactual that changes only the second mention of S (the subject), by replacing it with another name (`name_C`). This is the same as the corrupted prompt of the dataset.
   - Clean: "Then, Joshua and Heather had a long and really crazy argument. Afterwards, Heather said to"
   - Counterfactual: "Then, Joshua and Heather had a long and really crazy argument. Afterwards, Diane said to"
2. Run both prompts and collect the activation of each head at END. Pass them through the head's SAE to get the features.
3. For every feature, take its mean activation on the clean prompts where it is active, and the mean activation of the same feature on the counterfactuals of those prompts.
4. A feature is an S feature if it goes from high (mean >= 0.1) on the clean prompt to low (mean <= 0.01) on the counterfactual. All inputs are in the SAE's normalised units.
5. The top 7 features of every head, by the size of the drop, are the ones to clamp.

| Head | S features found | Top 7 | Clamped |
|---|---|---|---|
| 7.9 | 296 | 985, 523, 630, 595, 778, 66, 480 | yes |
| 7.3 | 206 | 20, 797, 798, 198, 248, 657, 594 | no |
| 8.6 | 198 | 371, 586, 787, 380, 508, 596, 20 | no |
| 8.10 | 192 | 929, 838, 345, 587, 932, 860, 419 | yes |

### Clamping
For a test prompt and a head:
1. Take the head's activation `x` at END (normalised) and encode it with the SAE: `latents = encoder(x)`.
2. Keep what the SAE does not reconstruct: `error = x - decoder(latents)`.
3. Set each of the 7 S features to `-unit * max_active`, where `max_active` is the maximum activation of that feature over the train prompts. All other latents are left as they are.
4. Put the activation back into the model: `x_new = decoder(latents_new) + b_dec + error`.

The final run clamps heads 7.9 and 8.10, with unit = -0.25 for 7.9 and unit = 1.35 for 8.10. So the features of 7.9 are set to +0.25 times their max activation, and those of 8.10 to -1.35 times their max activation. The units were found by trying values for each head alone and then together. On average 7 S features were clamped per prompt in each head.

## Results
The prediction of the model (top token) was compared with the IO and the S name on the 5000 test prompts:

| Model answer | IO | S | Other |
|---|---|---|---|
| Before clamping | 86.6% | 0.0% | 13.4% |
| After clamping | 0.3% | 26.9% | 72.9% |

Clamping almost removes the IO answer (86.6% to 0.3%), but only 26.9% of the prompts (1343 of 5000) change to the subject's name. Most of the prompts (72.9%) end up with some other token. So the steering pushes the model away from IO, but it does not reliably point it at S.

Examples of prompts where the model answers S after clamping:

| Before clamping | After clamping |
|---|---|
| Then, Hugh and Ivan were working at the temple. Ivan decided to give a bag to **Hugh** | Then, Hugh and Ivan were working at the temple. Ivan decided to give a bag to **Ivan** |
| Then, Danielle and Samuel were working at the gym. Samuel decided to give a balloon to **Danielle** | Then, Danielle and Samuel were working at the gym. Samuel decided to give a balloon to **Samuel** |
| Then, Gavin and Eugene were working at the office. Eugene decided to give a magnet to **Gavin** | Then, Gavin and Eugene were working at the office. Eugene decided to give a magnet to **Eugene** |
