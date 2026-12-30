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

This experiment replicates Wang et al., who proposed that attention heads in GPT-2 small play specific roles in the indirect object identification (IOI) task. They identified 7 main classes of heads, 4 of which contribute the most, and discovered these roles through a method called path patching.

The details of the experiment and the method are in the [`circuit_discovery`](circuit_discovery/) folder.

Results of the replication:

| Head class | Paper (Wang et al.) | This replication |
|---|---|---|
| Name mover heads | | |
| Negative name mover heads | | |
| Backup name mover heads | | |
| S-inhibition heads | | |
| Induction heads | | |
| Duplicate token heads | | |
| Previous token heads | | |

## SAE training and evaluation

Circuit discovery was followed by SAE training and evaluation, which replicates Makelov et al. The goal of this experiment was to learn how to evaluate feature dictionaries. SAEs are used to learn a model's feature directions, but the quality of the dictionaries they learn has remained a black box, mainly because there is no ground truth to evaluate them against. Makelov et al. introduced supervised dictionaries as a workaround, and evaluated along three directions: approximation, controllability and interpretability.

The details and methods are in the [`sae_eval`](sae_eval/) folder.

Results of the replication:

| Evaluation | Metric | Paper (Makelov et al.) | This replication |
|---|---|---|---|
| Approximation | | | |
| Controllability | | | |
| Interpretability | | | |

## Steering with features

The last experiment steers the model towards a particular belief. Features represent a model's beliefs, and tuning them can change what the model generates. This was inspired by Anthropic's Scaling Monosemanticity work, where clamping the feature representing the Golden Gate Bridge made the Golden Gate Bridge appear in almost any answer. I used this idea to steer the model towards generating the subject's name in the IOI task instead of the indirect object.

The method is described in the [`steering`](steering/) folder.

Results:

| Model answer | IO | S | Other |
|---|---|---|---|
| Before clamping | | | |
| After clamping | | | |
