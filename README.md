# Correcting best responses

This repository contains Python code for the paper
[Latafat, Tatarenko, Bemporad, *Correcting best responses: Decision-dependent proximal point methods for monotone games*, arXiv:2612.21003 (2026)](https://arxiv.org/abs/2612.21003).

The methods BRF, BR², and FastBR² are implemented [here](./src/gnep).

## Running experiments

Run the following from the repository root to set up the environment.

```sh
pip install -e .
```

The versions used for the paper are listed in `requirements.txt`.

Run the scripts from the subfolders of `experiments`, e.g.

```sh
python experiments/quadratic/runme.py run
python experiments/quadratic/runme.py plot
```

This will generate the plots in the same subfolder.
The folder `quadratic` gives Figures 1 to 3, `cournot` gives Figures 4 and 5, and `planted` gives Figure 6, where Figures 5 and 6 are in the arXiv version only.

## Acknowledgments

The Anderson acceleration code is taken from the code of Upadhyaya, Latafat, and Giselsson, *A Lyapunov analysis of Korpelevich's extragradient method with fast and flexible extensions*, Math. Program. (2026), which is also the source of the Cournot data, following Bigi and Passacantando, Decis. Econ. Finance 40 (2017).
The implementation of adaFRB is adapted from the code of Ou, Themelis, and Latafat, *An adaptive linesearch-free method for monotone variational inequalities under local Lipschitz continuity*, [arXiv:2609.15936](https://arxiv.org/abs/2609.15936) (2026).
