# Circuit Discovery of GPT2 for IOI

## Introduction
IOI task: Ability to identify/infer the intdirect object from the given sentence.
Eg: “When Mary and John went to the store, John gave a drink to”
should be completed with “Mary”.

Circuit Discovery: is a process of finding a subgraph from the computation graph of a model dedicated towards performing a certain task (like IOI). This subgraph is discovered in a way that it is necessary and sufficient for performing the task of interest. 

Above the discovered circuit, each component (attention heads) in this subgraph plays a very specific role in the task. For instance, in IOI, the following human-
interpretable algorithm suffices to perform this task:
1. Identify all previous names in the sentence (Mary, John, John).
2. Remove all names that are duplicated (in the example above: John).
3. Output the remaining name.
Similarly, the components of a model was found to perform these functionalities too. The aim of this experiment is to find these functionalities in attention heads of GPT2.

## Classes of Heads
The circuit contains three major classes of heads, corresponding to the three steps of the algorithm above:
• Duplicate Token Heads identify tokens that have already appeared in the sentence. They are active at the S2 token, attend primarily to the S1 token, and signal that token duplication has occurred by writing the position of the duplicate token.
• S-Inhibition Heads remove duplicate tokens from Name Mover Heads’attention. They are active at the END token, attend to the S2 token, and write in the query of the Name Mover Heads, inhibiting their attention to S1 and S2 tokens.
• Name Mover Heads output the remaining name. They are active at END, attend to previous names in the sentence, and copy the names they attend to. Due to the S-Inhibition Heads, they attend to the IO token over the S1 and S2 tokens.

These are linked to one another in form of chain, directly affecting each others performance. The following diagram illustrates this chain:
![Circuit for IOI in GPT-2 small, from Wang et al.](../images/circuit_discovery.png)

## Dataset
The IOI task has specific template for data. Each template consists of 3 attributes: Indirect Object (IO), Subject-the repeating name (S) and Pos-position in which IOI and S appears (Can be in format of ABB or BAB).
The experiment uses thre template formats:
"Then, {A} and {B} had a long and really crazy argument. Afterwards, {S2} said to",
"Then, {A} and {B} had lots of fun at the {place}. Afterwards, {S2} gave a {object} to",
"Then, {A} and {B} were working at the {place}. {S2} decided to give a {object} to".
where S2 is the repeated name (S). The order of the two names in the first clause gives ABB or BAB, and the corrupted prompt replaces S2 with a third name C.

216 unique single-token names, 144 objects and 75 places were sampled and split 1:1 between train and test (108 names, 72 objects and about 37 places each), with 20k train and 5k test examples. Train uses the first two templates (both ABB and BAB), test uses the third template (ABB only), and every test name, object and place also appears in train.

## Algorithm
Each type of classes were dicovered by tracing back the information flow starting from the heads affect the logits to heads afeecting the previous discovered heads (all runs use the first 100 train prompts; the clean prompts have a mean logit(IO) - logit(S) of 3.64). This was facilitated through a process called path patching. The entire process is discussed from start to finish below.

### Finding Name Mover Heads (NMH)
These are the heads that write directly to the logits, making it the first class of heads to be discovered. The following algorithm was used to find NMH:

1. Collect clean and corrupt actives of all attention heads.
   Clean and corrupt prompt example (the corrupt prompt replaces S2 with a third name C):
   - Clean: "Then, Joshua and Heather had a long and really crazy argument. Afterwards, Heather said to" (IO = Joshua, S = Heather)
   - Corrupt: "Then, Joshua and Heather had a long and really crazy argument. Afterwards, Diane said to" (C = Diane)
2. Patch each head active and freeze everything.
3. Only recompute the MLP active.
4. Measure the drop in logit(IO) − logit(S).

Top 10 and bottom 10 heads by logit difference (the clean logit(IO) - logit(S) is 3.640 on average):

| Head | Patched logit diff | Drop | Drop % |
|---|---|---|---|
| 9.9 | 2.014 | 1.626 | 44.7% |
| 9.6 | 2.838 | 0.803 | 22.0% |
| 10.0 | 2.997 | 0.643 | 17.7% |
| 10.10 | 3.246 | 0.394 | 10.8% |
| 10.6 | 3.365 | 0.275 | 7.6% |
| 8.10 | 3.414 | 0.227 | 6.2% |
| 7.9 | 3.456 | 0.185 | 5.1% |
| 10.1 | 3.475 | 0.165 | 4.5% |
| 9.7 | 3.491 | 0.149 | 4.1% |
| 7.3 | 3.552 | 0.089 | 2.4% |
| ... | ... | ... | ... |
| 7.5 | 3.649 | -0.009 | -0.3% |
| 6.0 | 3.650 | -0.010 | -0.3% |
| 8.8 | 3.672 | -0.032 | -0.9% |
| 8.11 | 3.675 | -0.035 | -1.0% |
| 8.2 | 3.676 | -0.036 | -1.0% |
| 11.6 | 3.684 | -0.044 | -1.2% |
| 9.8 | 3.765 | -0.125 | -3.4% |
| 11.2 | 3.984 | -0.343 | -9.4% |
| 11.10 | 4.241 | -0.601 | -16.5% |
| 10.7 | 4.773 | -1.133 | -31.1% |


Discovered heads: 

- Name mover heads: 9.9, 9.6, 10.0, 10.10 (the largest drops; they attend from END to IO, 0.37-0.61 attention vs 0.04-0.22 on S1/S2, and copy names in their OV circuit: name in the top-5 for 72-100% of names).
- Negative name mover heads: 10.7, 11.10 (logit difference rises the most when they are patched).

### Finding S-Inhibitor Head (SI)
These heads attend to S2 token informing NMH to inhibit S tokens by writing to its query. Therefore, SI heads are the class of attention heads that affect the NMH. To discovery this head, we make use of the NMH found above as target (R) heads and tracks all the attention heads below the NMH layer. Following is the algorithm and visualization for the same:


1. Collect clean and corrupt actives of the source head.
   Clean and corrupt prompt example (the corrupt prompt replaces S2 with a third name C):
   - Clean: "Then, Joshua and Heather had a long and really crazy argument. Afterwards, Heather said to" (IO = Joshua, S = Heather)
   - Corrupt: "Then, Joshua and Heather had a long and really crazy argument. Afterwards, Diane said to" (C = Diane)
2. Patch source head active and freeze everything.
3. Only recompute the MLP active.
4. Record what R (the name movers' queries) receives in this run.
5. Run the clean prompt one last time, patching in only that new value of R. Everything else runs normally.
6. Measure the drop in logit(IO) − logit(S).

![Path patching diagram (panels A-D)](../images/path_patching.png)

Top 10 and bottom 10 senders in layers 0-8 by logit difference (clean: 3.640):

| Head | Logit diff | Change |
|---|---|---|
| 8.10 | 3.161 | -13.2% |
| 7.9 | 3.421 | -6.0% |
| 7.3 | 3.454 | -5.1% |
| 8.6 | 3.460 | -4.9% |
| 8.3 | 3.569 | -1.9% |
| 6.1 | 3.617 | -0.6% |
| 8.9 | 3.627 | -0.4% |
| 7.6 | 3.629 | -0.3% |
| 6.6 | 3.630 | -0.3% |
| 5.9 | 3.636 | -0.1% |
| ... | ... | ... |
| 8.8 | 3.643 | 0.1% |
| 7.0 | 3.643 | 0.1% |
| 6.0 | 3.644 | 0.1% |
| 6.7 | 3.645 | 0.1% |
| 7.11 | 3.646 | 0.2% |
| 7.7 | 3.646 | 0.2% |
| 8.2 | 3.647 | 0.2% |
| 7.5 | 3.649 | 0.2% |
| 7.8 | 3.653 | 0.4% |
| 8.5 | 3.660 | 0.5% |


Discovered heads:

- S-inhibition heads: 8.10, 7.9, 7.3, 8.6 (the four largest drops).

### Finding Duplicate Token Head
These heads inform the SI about dupplicate name tokens positions. It works together with Induction heads (that identify the pattern ABB and BAB). The process of finding them is similar to SI, except that the receivers (R) are the S-inhibition heads, and what is recorded in step 4 is their values at the S2 token (instead of the name movers' queries at END). The same corrupt prompt is used and the senders are the heads in layers 0-6.
Clean and corrupt prompt example (the corrupt prompt replaces S2 with a third name C):

- Clean: "Then, Joshua and Heather had a long and really crazy argument. Afterwards, Heather said to" (IO = Joshua, S = Heather)
- Corrupt: "Then, Joshua and Heather had a long and really crazy argument. Afterwards, Diane said to" (C = Diane)

Top 10 and bottom 10 senders in layers 0-6 by logit difference (clean: 3.640):

| Head | Logit diff | Change |
|---|---|---|
| 5.5 | 2.986 | -18.0% |
| 5.9 | 3.312 | -9.0% |
| 3.0 | 3.409 | -6.4% |
| 3.4 | 3.556 | -2.3% |
| 0.1 | 3.578 | -1.7% |
| 4.3 | 3.613 | -0.7% |
| 0.10 | 3.614 | -0.7% |
| 2.9 | 3.624 | -0.5% |
| 3.6 | 3.625 | -0.4% |
| 6.0 | 3.626 | -0.4% |
| ... | ... | ... |
| 5.3 | 3.647 | 0.2% |
| 0.5 | 3.648 | 0.2% |
| 1.5 | 3.650 | 0.3% |
| 5.0 | 3.650 | 0.3% |
| 6.6 | 3.651 | 0.3% |
| 6.11 | 3.653 | 0.4% |
| 5.10 | 3.656 | 0.4% |
| 4.4 | 3.662 | 0.6% |
| 5.8 | 3.665 | 0.7% |
| 6.3 | 3.673 | 0.9% |


Discovered heads:

- Duplicate token heads: 3.0, 0.1 (S2 attends mainly to S1: 0.78 and 0.50).
- Induction heads: 5.5, 5.9, 3.4 (5.5 attends from S2 to S1+1 with 0.86; 5.9 and 3.4 attend only weakly to either position).
