# Variational data assimilation with a learned inverse observation operator (PyTorch port)

Weather models need a full starting state, but instruments observe only part of it. 4D-Var data assimilation searches for the starting state that best fits the observations, and it often stops at a wrong answer when observations are sparse. Frerix et al. ([ICML 2021](https://arxiv.org/abs/2102.11192)) train a neural network to guess the full state from the observations and start the search there.

This fork is a PyTorch port of their JAX code. A five-person team built it for the AM 170B capstone and tested the method with noisy observations and repeated assimilation windows.

## Main result

![Analysis error on Lorenz-96 for four methods at three noise levels](paper/figures/L96_PaperFaithful__cell28__out00.png)

On the Lorenz-96 test system, with 10 of 40 points observed, starting from the network and using the two-stage ("hybrid") search gave the lowest mean error at all three noise levels. It is the last bar in each panel, and lower is better. Bars labeled "invobs" start from the network, and bars labeled "paper" start from the average state. At noise 0.5, the search that never uses the network ("paper + obs") had an error of 2.393, against 1.168. Most of that gain comes from the hybrid search, whose first stage fits the network's guess wherever it starts. Starting from the network as well adds little: a tie at noise 0.1, then 1.168 against 1.223 and 1.676 against 1.846. Error bars show one standard deviation over 16 trajectories, and they overlap.

## Start here

Open [`notebooks/PyTorch_InvObs_DA.ipynb`](notebooks/PyTorch_InvObs_DA.ipynb) first. Its outputs are saved, so you can read it without running anything. The full report is [`paper/main.pdf`](paper/main.pdf).

## What the team added to the paper

- A PyTorch version of the method, for the 1D Lorenz-96 model and 2D Kolmogorov flow.
- The full 4D-Var cost, `J = J_b + J_o`, with a background term and an explicit observation-error covariance. The paper uses a simpler cost that only measures the misfit to the observations.
- Noisy observations. The Lorenz-96 experiments add Gaussian noise with standard deviations of 0.1, 0.5, and 1.0 in the single-window sweep, and 0.0 and 0.5 in the cycling experiments. The reported Kolmogorov flow experiments use noise-free observations.
- Sliding-window (cycling) 4D-Var. The solver runs over successive windows, and each analysis becomes the background for the next window.
- An assimilation-window sweep with gradient diagnostics, and a comparison of a fixed-step RK4 integrator with an adaptive one.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/PyTorch_InvObs_DA.ipynb` | The first PyTorch port: Lorenz-96, the inverse-observation CNN, 4D-Var with a noise sweep, and Kolmogorov flow. |
| `notebooks/PyTorch_InvObs_DA_WindowSweep_Corrected.ipynb` | Assimilation-window sweep on Lorenz-96 with gradient diagnostics. It loads a cached CNN checkpoint. |
| `notebooks/PyTorch_InvObs_DA_v2_PaperFaithful.ipynb` | Trains a CNN that follows the paper's architecture, compares baseline initializations, and sweeps the background error `sigma_b`. |
| `notebooks/PyTorch_InvObs_DA_v2_Integrator.ipynb` | Fixed-step RK4 versus adaptive dopri5, and a Lyapunov-time estimate. |
| `notebooks/PyTorch_InvObs_DA_v2_Kolmogorov.ipynb` | Kolmogorov flow: data, inverse-observation CNN training, and evaluation. |
| `notebooks/SlidingWindow_PyTorch_final.ipynb` | Sliding-window 4D-Var on Lorenz-96. |
| `notebooks/SlidingWindow_Kolmogorov_PyTorch.ipynb` | Sliding-window 4D-Var on Kolmogorov flow. |
| `pytorch_invobs_lib.py`, `pytorch_paper_inverter.py`, `pytorch_kolmogorov.py` | Shared PyTorch code imported by the `v2` and Kolmogorov notebooks. |
| `notebook_setup.py` | Environment detection, package installation, cache directory, and device selection for the `v2` notebooks. |
| `plot_noise_distributions.py` | Draws the noise-distribution figure used in the report. |
| `tests/` | `pytest` tests for `pytorch_paper_inverter.py`. |
| `paper/` | LaTeX source of the report, its figures, and the compiled `main.pdf`. See [`paper/README.md`](paper/README.md). |
| `paper_scripts/`, `config_files/` | The original JAX pipeline from the upstream repository. See [`docs/jax-pipeline.md`](docs/jax-pipeline.md). |
| `figures/` | Figures that the notebooks and the original analysis save. |

## Set up and run

To run the notebooks, install PyTorch and the packages that the notebooks import: `numpy`, `matplotlib`, `pandas`, and `torchdiffeq`. `plot_noise_distributions.py` also needs `scipy`, and the tests need `pytest`. The `v2` notebooks install any missing package themselves through `notebook_setup.py`. Do not install `requirements.txt` for the PyTorch code. It pins the legacy JAX stack of `paper_scripts/` and adds `torchdiffeq`.

1. Clone the repository and start Jupyter from its root or from `notebooks/`. The notebooks that import root modules or save figures begin with a cell that changes to the repository root, so the imports and `figures/` resolve there.
2. Open `notebooks/PyTorch_InvObs_DA.ipynb` first. Its header says that the defaults run in a few minutes on a Colab GPU. Other notebooks use longer training, for example 500 epochs in `notebooks/PyTorch_InvObs_DA_v2_PaperFaithful.ipynb`.
3. Set the cache directory. The `v2` notebooks read the environment variable `INVOBS_CACHE_DIR` and fall back to `~/invobs_cache`. `notebooks/PyTorch_InvObs_DA.ipynb` and `notebooks/SlidingWindow_PyTorch_final.ipynb` hard-code `CACHE_DIR = '/content/drive/MyDrive/invobs_cache'`, a Google Drive path, so edit that line to run them locally. The repository stores no trained weights, so the first run trains the networks.
4. `notebooks/PyTorch_InvObs_DA_WindowSweep_Corrected.ipynb` raises an error unless the cache directory already holds `l96_inverter_sigma0.0_n32000_ep500.pt`. The repository does not say which run produces that file, so train it first or use a cache that has it.

To run the tests from the repository root:

```
pytest tests/test_paper_inverter.py -v
```

To rebuild the report:

```
cd paper
latexmk -pdf main.tex
```

The Kolmogorov solver uses `torch.fft.rfft2`, and the report states that the 2D experiments ran on the CPU only.

## Results in detail

All numbers below come from the report in `paper/`. The ensembles are small, so read the differences as tendencies.

### Lorenz-96, tuned full 4D-Var

The experiment sweeps `sigma_b` over {0.1, 0.3, 1.0, 3.0, 10.0}, with 10 of 40 grid points observed, N = 16 trajectories, and a window of T = 10 steps. The table lists the best analysis RMSE on the initial state, with the chosen `sigma_b` in parentheses. "paper" is the climatological-mean baseline initialization, and "invobs" is the learned-inverse initialization. "hybrid" optimizes in physics space first and in observation space second.

| Method | noise 0.1 | noise 0.5 | noise 1.0 |
|---|---|---|---|
| paper + obs | 2.466 (0.1) | 2.393 (0.3) | 2.708 (0.3) |
| paper + hybrid | 0.621 (3.0) | 1.223 (1.0) | 1.846 (1.0) |
| invobs + obs | 0.883 (0.3) | 1.550 (0.3) | 1.867 (1.0) |
| invobs + hybrid | **0.620** (10.0) | **1.168** (1.0) | **1.676** (1.0) |

The figure at the top of this page plots this table. Learned-inverse initialization with hybrid optimization has the lowest RMSE at every noise level. At noise 0.1 it ties with the baseline plus hybrid. Hybrid optimization roughly halves the baseline's error at noise 0.5, from 2.393 to 1.223.

### Lorenz-96, sliding window

The cycling experiments use N = 50 trajectories, a window of 8 steps, and noise 0.0 and 0.5. Cycling lowers the analysis error below the single-window reference once history accumulates. The effect is clearest at noise 0.5 with a long observation history (48 steps) and marginal at noise 0.0. Deep into the chaotic forecast all methods reach the same error. Cycling improves the analysis and the short-lead forecast, not long-range predictability.

![Sliding-window cycling against single-window 4D-Var on Lorenz-96](paper/figures/L96_SlidingWindow__cell34__out00.png)

### Kolmogorov flow

On the 64 by 64 grid with a 4 by 4 observation array, the learned-inverse initialization reached a final L-BFGS cost roughly 3 times lower than bicubic interpolation (56,385 and 45,760 for the two invobs combinations, 168,341 and 138,254 for the two baseline combinations). These runs are validation-scale, and the cycling scheme did not separate from a single well-initialized window at this scale.

![Kolmogorov flow, single 10-step window: RMSE over the window and forecast](paper/figures/KFlow_SlidingWindow__cell24__out00.png)

### Integrator check

The fixed-step RK4 integrator gives a fitted Lyapunov time of 0.442 model time units, shorter than the roughly 0.6 that the paper expects. The RK4 and dopri5 solutions diverge at a median of 7.70 time units across five starting states, well beyond the 1.0 time unit assimilation window.

## Known limitations

These come from the report's discussion section.

- The ensembles are small: N = 16 for the tuned Lorenz-96 sweep, N = 50 for Lorenz-96 cycling, and N = 8 for Kolmogorov cycling.
- The Kolmogorov runs are validation-scale. They use a small inverter trained on a few hundred trajectories for a few tens of epochs, one noise level, and the CPU only.
- The inverse observation operator is trained at one noise level, so it does not always match the noise it sees.
- Invobs plus hybrid did not choose a smaller `sigma_b` than the baseline, which the team had expected. Tuning `sigma_b` helped only marginally in most cells.
- All data are synthetic and come from a perfect model. The Lorenz-96 background covariance is one static matrix, and the Kolmogorov background covariance is the identity.
- The numbers above are copied from the report and the stored notebook outputs. The notebooks were not re-run when this README was written.

## Credits

The report authors are Eric Xu, Javier Sanchez, Jiayang Wu, Wilson Xie, and Edmund Xu. The git history of the team's work lists the author names Eric X, ezxu, Javier Sanchez, Javier, Javs56, Jiayang Wu, and wizwilzo.

The method, the JAX implementation in `paper_scripts/`, and the configuration files are the work of the original authors, Thomas Frerix, Dmitrii Kochkov, Jamie A. Smith, Daniel Cremers, Michael P. Brenner, and Stephan Hoyer. This repository is a fork of [googleinterns/invobs-data-assimilation](https://github.com/googleinterns/invobs-data-assimilation) and is not an official Google product. It keeps their [LICENSE](LICENSE) and [CONTRIBUTING.md](CONTRIBUTING.md). Please cite their paper:

```
@misc{invobs_da2021,
      title={Variational Data Assimilation with a Learned Inverse Observation Operator},
      author={
          Thomas Frerix
          and Dmitrii Kochkov
          and Jamie A. Smith
          and Daniel Cremers
          and Michael P. Brenner
          and Stephan Hoyer
      },
      year={2021},
      eprint={2102.11192},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
```
