# Mechanistic interpretability of GPT-2: circuit discovery, SAE feature analysis and steering

The aim of this project was to get hands-on experience with activation patching, evaluating an interpretability tool, and steering a model with features. Each part is inspired by one of the following papers:

| Part | Inspired by |
|---|---|
| [Circuit discovery](#circuit-discovery-for-the-ioi-task) | [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593) (Wang et al.) |
| [SAE training and evaluation](#sae-training-and-evaluation) | [Towards Principled Evaluations of Sparse Autoencoders for Interpretability and Control](https://proceedings.iclr.cc/paper_files/paper/2025/hash/53356aebeea8ffd40a8ac3bb66243162-Abstract-Conference.html) (Makelov et al.) |
| [Steering with features](#steering-with-features) | [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/) (Anthropic) |

## Model

All experiments use GPT-2 small, loaded from Hugging Face as [`gpt2`](https://huggingface.co/openai-community/gpt2).

| Property | Value |
|---|---|
| Parameters | 124M |
| Layers | 12 |
| Attention heads per layer | 12 |
| Residual stream width (`d_model`) | 768 |
| Head dimension | 64 |
| MLP width | 3072 |
| Vocabulary size | 50,257 |
| Context length | 1,024 tokens |


## Circuit discovery for the IOI task

This experiment replicates Wang et al., who proposed that attention heads in GPT-2 small play specific roles in the indirect object identification (IOI) task. They identified 7 main classes of heads, 4 of which directly influence each other in form of chain, and discovered these roles through a method called path patching.

The details of the experiment and the method are in the [`circuit_discovery`](circuit_discovery/) folder.

Results of the replication:

| Head class | Paper (Wang et al.) | This replication |
|---|---|---|
| Name mover heads |9.9, 9.6, 10.0 |9.9, 9.6, 10.10, 10.0|
| Negative name mover heads |10.7, 11.10 |10.7, 11.10|
| S-inhibition heads |7.3, 7.9, 8.6, 8.10 |7.3, 7.9, 8.6, 8.10|
| Induction heads |5.5, 6.9 |5.5, 5.9, 3.4|
| Duplicate token heads |3.0, 0.1 |3.0, 0.1|

## SAE training and evaluation

Circuit discovery was followed by SAE training and evaluation, which replicates Makelov et al. The goal of this experiment was to learn how to evaluate feature dictionaries. SAEs are used to learn a model's feature directions, but the quality of the dictionaries they learn has remained a black box, mainly because there is no ground truth to evaluate them against. Makelov et al. introduced supervised dictionaries as a workaround, and evaluated along three directions: approximation, controllability and interpretability.

The details and methods are in the [`sae_eval`](sae_eval/) folder.

Results of the replication (for task specific-IOI SAE):

**Approximation** (% of the original logit difference retained; necessity is the average over the four heads, and values above 100 are shown as 100):

| Metric | Paper (Makelov et al.) | This replication (SAE) | Supervised dictionary |
|---|---|---|---|
| Sufficiency | 87 | 98.7 | 100 |
| Necessity | 90 | 91.9 | 92.4 |

**Controllability** (edit the S-inhibition heads' END-token activations from a source prompt towards a target prompt, changing at most K features per head; accuracy = how often the model's top prediction matches the one from fully patching the target activations):

*Position (ABB vs BAB)*

| Features changed | Accuracy (paper) | Accuracy (replication) | Edit size (paper) | Edit size (replication) |
|---|---|---|---|---|
| No intervention | ~0.27 | 0.269 | 0 removed | 0 removed |
| 2 | ~0.43 | 0.403 | ~-0.05 | 0.067 |
| 4 | ~0.57 | 0.545 | ~0.20 | 0.209 |
| 6 | ~0.67 | 0.626 | ~0.38 | 0.268 |
| Supervised (swap 1 feature) | ~0.80 | 0.716 | 0 (by definition) | 0 (by definition) |

*Subject name (S)*

| Features changed | Accuracy (paper) | Accuracy (replication) | Edit size (paper) | Edit size (replication) |
|---|---|---|---|---|
| No intervention | ~0.93 | 0.937 | 0 removed | 0 removed |
| 2 | ~0.95 | 0.962 | ~-0.35 | -7.534 |
| 4 | ~0.97 | 0.971 | ~0.10 | -6.219 |
| 6 | ~0.97 | 0.975 | ~0.30 | -5.789 |
| Supervised (swap 1 feature) | ~0.94 | 0.978 | 0 (by definition) | 0 (by definition) |

Edit size is the notebook's "edit magnitude", normalised so the supervised edit is 0. For S the supervised edit is almost as large as the full activation (weight 0.932), so the normalisation divides by a small number and the replication's S edit sizes blow up. They are not comparable to the paper's.


## Steering with features

The last experiment steers the model towards a particular belief. Features represent a model's beliefs, and tuning them can change what the model generates. This was inspired by Anthropic's Scaling Monosemanticity work, where clamping the feature representing the Golden Gate Bridge made the Golden Gate Bridge appear in almost any answer. I used this idea to steer the model towards generating the subject's name in the IOI task instead of the indirect object.

The method is described in the [`steering`](steering/) folder.

Results:

| Model answer | IO | S | Other |
|---|---|---|---|
| Before clamping | 86.6% | 0.0% | 13.4% |
| After clamping | 0.3% | 26.9% | 72.9% |

Examples (prompts where the model answers S after clamping):

| Before clamping | After clamping |
|---|---|
| Then, Hugh and Ivan were working at the temple. Ivan decided to give a bag to **Hugh** | Then, Hugh and Ivan were working at the temple. Ivan decided to give a bag to **Ivan** |
| Then, Danielle and Samuel were working at the gym. Samuel decided to give a balloon to **Danielle** | Then, Danielle and Samuel were working at the gym. Samuel decided to give a balloon to **Samuel** |
| Then, Gavin and Eugene were working at the office. Eugene decided to give a magnet to **Gavin** | Then, Gavin and Eugene were working at the office. Eugene decided to give a magnet to **Eugene** |
