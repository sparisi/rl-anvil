<p align="center">
  <img src="assets/logo.jpg" height="275" alt="Logo"> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/features.png" height="275" alt="Overview">
</p>

A small customizable codebase to train, sweep, and benchmark RL agents on
Gymnasium environments, locally or on SLURM, with plots, heatmaps, and videos of
what the agent learns. Branches:
- `pytorch` (main) for deep RL algorithms in PyTorch,
- `pytorch_gcrl` for GCRL (code for [SUN: Reaching for Novelty in RL](https://arxiv.org/abs/2609.08642)),
- `tabular` for tabular Q-Learning (useful to quickly prototype algorithms).

## Key Features
- **Sweep anything, locally or on SLURM.** The provided scripts launch any sweep, and
  YAML files customize sweeps and the plotting of their results. On SLURM,
  resubmitting a sweep skips runs that already finished or are still queued,
  `inspect_jobs.sh` reports on running jobs, and `detect_jobs_err.sh` reconstructs
  what happened to the ones that died.
- **Diagnostics at every checkpoint, not just returns.** Coverage and entropy of the
  visited state-action space, Q-value magnitude, gradient norms, eligibility-trace
  cuts, and optionally heatmaps of the Q-function, videos of the greedy policy, and
  the whole replay memory.
- **Evaluation that is comparable across checkpoints.** The greedy policy is tested at
  every checkpoint against episodes whose reset seeds are fixed for the whole run, so a
  change in the test curve is the policy changing and not a different draw of episodes.
- Compatible with any [Gymnasium](https://github.com/Farama-Foundation/Gymnasium/) environment.
- Minimal yet stable implementations of popular RL algorithms (Double DQN, DDPG, PPO, SAC),
  all easy to customize.
- Built on [Hydra](https://hydra.cc/docs/intro/) (configuration and sweeps),
  [Submitit](https://github.com/facebookincubator/submitit) (SLURM),
  [Pandas](https://pandas.pydata.org/) (processing sweep data),
  [W&B](https://wandb.ai/site/),
  [Rich](https://github.com/Textualize/rich/) (reports), and
  [Matplotlib](https://matplotlib.org/),
  [Seaborn](https://seaborn.pydata.org/),
  [Vega-Lite](https://vega.github.io/vega-lite/),
  [OpenCV](https://opencv.org/) (custom plots, heatmaps, and videos).

## Installation
Requires Python 3.10 or newer.
```
pip install -e .
```

Then set `SCRATCH`, the folder where temporary files (Hydra outputs, W&B files)
are written.
```
export SCRATCH=/scratch/$USER
setx SCRATCH "C:\scratch\%USERNAME%"  # on Windows
```

Only Gymnasium's default environments are installed with this package. Other
environment suites (e.g., Atari, Minigrid, MuJoCo) must be installed manually.  
[Gym-Gridworlds](https://github.com/sparisi/gym_gridworlds/) is not a dependency of this
package, but it is the suggested suite to start with: the environments are minimal, so
you can quickly try out all of the repo's features on them. They are also what the
default configuration and the example sweeps use. Install them with
```
pip install git+https://github.com/sparisi/gym_gridworlds.git
```

## Quick Demo
```
python main.py environment=gymnasium/pendulum_discrete algorithm=dqn_eps_greedy results.data_dir=data_demo results.save_videos=True results.save_heatmaps=True results.save_memory=True experiment.training_steps=30000 experiment.testing_points=25
python merge_media.py -f data_demo/557369b7 -n 10 --resize_videos=0.5 --gif --frameskip_videos=1
```

This will train Double DQN on the [Pendulum](https://gymnasium.farama.org/environments/classic_control/pendulum/)
environment, save heatmaps of the Q-function and (discretized) state visits,
videos of the greedy policies at testing checkpoints, and the whole replay memory.  
Here is what you will see printed on screen during training.

> `557369b7` is the ID the above configuration hashes to (see [`src/utils/id.py`](src/utils/id.py)).


```shell
💾 Data will be saved at data_demo\557369b7\0
🚀 Running configuration 557369b7 (seed 0)
💻 (Critic) Running PyTorch on CPU
steps | train (γ) |      train |  test (γ) |       test |   sa_% |   sa_h |    s_% |    s_h |   eps | entropy
10000 | -532.2273 | -1238.1306 | -548.9095 | -1275.8013 | 0.4662 | 0.9026 | 0.8137 | 0.9443 |     1 |       1
steps | train (γ) |      train |  test (γ) |       test |   sa_% |   sa_h |    s_% |    s_h |   eps | entropy | value_loss | value_grad_norm | value_mean | trace_cut_frac
12000 | -516.5663 | -1188.6494 | -548.9095 | -1275.8013 | 0.5156 | 0.9126 | 0.8181 | 0.9474 |     1 |       1 |     1.1577 |          7.5924 |   -10.4699 |         0.8766
15000 | -600.7841 | -1391.1027 | -548.9095 | -1275.8013 | 0.5668 | 0.9212 | 0.8187 | 0.9461 |     1 |       1 |     0.8265 |         14.7995 |   -24.7655 |         0.8766
18000 | -483.0709 | -1116.6493 | -548.9095 | -1275.8013 | 0.6214 | 0.9302 | 0.8237 |   0.95 |     1 |       1 |     0.8209 |         18.5866 |   -41.2064 |         0.8772
21000 | -465.0444 | -1079.5698 | -191.4576 |  -287.8655 | 0.6622 | 0.9376 | 0.8244 | 0.9537 | 0.905 |  0.9979 |      0.833 |         21.3202 |   -55.2376 |         0.8785
24000 | -446.7707 |  -949.3819 | -149.0709 |  -183.1581 | 0.6922 | 0.9427 | 0.8269 | 0.9561 |  0.62 |  0.9229 |     0.9383 |          27.789 |   -67.3977 |          0.869
27000 | -268.6627 |  -462.8547 | -141.3784 |  -169.9547 |  0.705 | 0.9384 | 0.8269 | 0.9491 | 0.335 |  0.6983 |     1.1272 |         40.5342 |   -74.2265 |         0.8496
30000 | -187.5983 |  -252.9842 | -142.3964 |  -171.3167 | 0.7078 | 0.9158 | 0.8269 | 0.9216 |  0.05 |  0.3684 |     1.3636 |         50.6825 |   -76.1439 |         0.8336
⠼ training ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╸ 100% • step 29999/30000 0:06:38 0:00:01
  testing  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% • step 200/200     0:00:41 0:00:00
... saving data ...
👍 Data saved
✅ Run over
```

- After `steps`, the next columns denote the expected return (both γ-discounted
  and not) of the training (exploration) and testing (greedy) policy.
- The next four are coverage and entropy of the state-action and state-only spaces.
- The next is the ε-value of the policy (linearly decaying in this example).
- Then there are algorithm-specific statistics, averaged over all updates since
  the last checkpoint: the critic loss, the norm of the gradient, the average
  Q-value (useful to detect overestimation), and the percentage of cuts within
  eligibility traces.
- You can change the way progress is reported with `results.progress_report`:
 `history_table` (as above), `live_table` (prints one row per statistic, but with
 only the latest value), `dict` (plain dictionary, the default of SLURM logs),
 or `null` (no report at all).

> `test` is the return of the **greedy** policy, evaluated separately at every
checkpoint, while `train` is the return of the **exploration** policy. Libraries that
report a single return during training usually report the latter, so their curves are
not directly comparable to the `test` ones.

The second command will merge the heatmaps and videos into one stream each.
Rendered frames are resized to 25% to save memory, since no setting controls the
render size in every environment.

<p align="center">
  <img src="assets/demo_heatmaps.gif" width="300" alt="Heatmaps Demo"> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/demo_videos.gif" width="300" alt="Video Demo">
</p>


## Data Structure
You can decide what to save via the `results` key (`results.data_dir`, `results.save_videos`, ...).
```
<data_dir>                # results.data_dir
├── <config_id>           # see src.utils.id
│   ├── cfg.yaml          # full configuration stripped of irrelevant keys, see src.utils.id
│   ├── <rng_seed>        # experiment.rng_seed
│   │   ├── data.npz      # arrays with training statistics and metadata (Git hash, ...)
│   │   ├── memory.npz    # the whole replay memory, if results.save_memory=True
│   │   ├── heatmaps      # if results.save_heatmaps=True
│   │   │   ├── 0.png     # heatmaps with value functions and visits at checkpoints
│   │   │   ├── 10000.png
│   │   │   └── ...
│   │   └── videos        # if results.save_videos=True
│   │       ├── 0.mp4     # videos of the greedy policy (one per testing episode, grouped into a grid)
│   │       ├── 10000.mp4
│   │       └── ...
│   ├── <rng_seed>
│   │   ...
│   ...
├── <config_id>
│   ...
...
```

> By default (`results.force_run=True`) a run overwrites
`<data_dir>/<config_id>/<rng_seed>/data.npz` if it already exists. Pass
`results.force_run=False` to stop the run instead.

## Code Structure

*IMPORTANT:* Every class reads its configuration through `**kwargs` and ignores
the keys it does not use. An unused key still changes the configuration ID:
`python main.py` and `python main.py ++agent.critic.whatever=99` run the same
experiment but write to two different data folders.

### 1. Configuration
Hyperparameters and other settings are defined in YAML files in the [`configs/`](configs/) folder.
For a complete overview of all configuration keys, refer to [`configs/full_config.yaml`](configs/full_config.yaml).
Default configurations are defined in [`configs/default.yaml`](configs/default.yaml).
Note that Hydra writes its `outputs/` and `multirun/` folders under `$SCRATCH`, and so do W&B files.
See [Installation](#installation) for how to set it.

> The defaults favor sample efficiency over wall-clock time: the critic is updated at
every environment step (`experiment.update_frequency: 1`) with TD(λ) (i.e., over
sequences of transitions instead of one-step transitions), and the target network is
soft-copied after every update. Raise `experiment.update_frequency` to trade sample
efficiency for speed.

Hydra composes the configuration from the `defaults` list of
[`configs/default.yaml`](configs/default.yaml), in this order: `algorithm`,
`environment`, `wandb`, `hydra`, and last `default.yaml` itself (`_self_`). A
file later in the list overrides the keys set by an earlier one, and
command-line overrides are applied after all of them. Every algorithm file
starts from [`configs/algorithm/default.yaml`](configs/algorithm/default.yaml),
the hyperparameters shared by all algorithms, and sets only what differs. The
`algorithm` and `environment` files are declared with `# @package _global_`, so
they can set keys anywhere in the configuration: an environment file can change
the agent and the experiment once more, e.g., the number of training steps for
that environment. An environment file sets the observation encoder as the
top-level key `encoder`, which the network of the critic and the network of the
actor both read.

The environment and the algorithm are the two most important groups, because
runs and plots are grouped by them. A run records the composed configuration,
not the names of the files it was composed from, so the plotting scripts match
each run back to the YAMLs that sweeps and plot configs name by their path under
[`configs/environment/`](configs/environment/) or
[`configs/algorithm/`](configs/algorithm/). We recommend
familiarizing yourself with the sweep and plot examples (see
[Launching Sweeps](#launching-sweeps) and
[Data Processing and Visualization](#data-processing-and-visualization)).

> An algorithm may need tuned hyperparameters depending on the environment.
> To define a customized set of (algorithm, environment) tunings, create a YAML
> config file, place it in [`configs/tunings/`](configs/tunings/), and pass it
> with the `++tuned=` override. For example, create `configs/tunings/eps_init.yaml`
> like
>
> ```yaml
> dqn_eps_greedy:
>   gymnasium/mountain_car: {agent.actor.distribution.eps.init_value: 0.5}
>   gym_gridworlds/four_rooms: {agent.actor.distribution.eps.init_value: 0.2}
> ```
>
> and pass
>
> ```
> python main.py algorithm=dqn_eps_greedy environment=gymnasium/mountain_car ++tuned=eps_init
> ```

### 2. Training and Testing + Reproducibility
The training routine is handled in [`src/experiment.py`](src/experiment.py).
It is a simple loop where the agent first fills the replay memory, then performs
`N` updates every `M` steps (that is, you can control the update-to-data ratio by
changing `N` and `M`).

By default, the agent acts randomly while the replay memory is not ready: every
actor starts with the exploration coefficient `ε = 1` and keeps it for the first
`experiment.warm_up` steps (during which the critic is not updated).
You can change this behavior by customizing the actor (see below).

```
while total steps < experiment.training_steps
  reset the environment
  until episode is done
    select an action
    do an environment step
    store data
    if replay memory is ready         # controlled by experiment.warm_up
      if time to checkpoint           # controlled by experiment.testing_points
        test the greedy policy
        store statistics
      if time to update               # controlled by experiment.update_frequency
        for 1 to experiment.updates_per_step
          update actor and critic
```

To isolate testing, copies of the models and the environment are used. To ensure
reproducibility, seeds are derived with
[NumPy SeedSequence](https://numpy.org/doc/stable/reference/random/bit_generators/generated/numpy.random.SeedSequence.html)
from `experiment.rng_seed` and the training/testing episode. Each training
episode gives the environment, the actor and the critic (which also samples the
replay memory) their own seed.
For example, consider an experiment where the agent is tested against 50 episodes:
these 50 episodes will have the **same** reset seed at every checkpoint throughout
**all** training steps, and they come from a separate stream from the training
seeds. This reduces noise within same-seed runs, and correlation between
training and testing.

### 3. The Agent
The main components are [`src/critic.py`](src/critic.py) and [`src/actor.py`](src/actor.py).
The former defines value functions and their losses; the latter handles exploration,
which it does by calling the critic.
Both the actor and the critic use function approximators ([`src/approximator.py`](src/approximator.py)),
either simple tables (used in the `tabular` branch) or neural networks.
Both also implement their own `post_step` and `post_update` functions: the former
is called after every environment step and it is used, for example, to decay
learning rates or other coefficients; the latter is called after every update
and it is used, for example, to copy target networks.

This repo implements critics with a generic TD(λ) loss, actors with simple exploration
strategies, and networks with a few customized modules (see [`src/utils/torch_nn.py`](src/utils/torch_nn.py)).
They are designed to be extended by subclassing. For example, the `pytorch_gcrl` branch implements
goal-conditioned networks, actors, and critics with a few simple changes.

Any key, the network included, can be overridden
```
python main.py agent.critic.approximator.hidden_size=128 agent.critic.approximator.maxout_layers=8
```
and swept. See [`encoders.yaml`](configs/sweeps/encoders.yaml), which sweeps a
no-encoder baseline and three encoder families, crossed with their kernels,
aggregation statistics, dropout rates, observation normalization, and three
environments, from a single file.

## Launching Sweeps
Sweeps are defined in [`configs/sweeps/`](configs/sweeps/). The commands below use
[`example.yaml`](configs/sweeps/example.yaml), while
[`encoders.yaml`](configs/sweeps/encoders.yaml) is a detailed sweep to read
as a reference. Sweeps can be launched in two ways.

**<ins>Joblib.</ins>** Launch parallel jobs locally (your computer or a single
cluster node).
```
python submit_jobs_joblib.py --sweep=example --data_dir=data_example --seeds=0-9 --with hydra.launcher.verbose=1000
```
The script uses Hydra multirun `-m` command with `hydra/launcher=joblib`. You
can edit it to support the `submitit_slurm` launcher, but we suggest using the
script below for SLURM jobs.

**<ins>SLURM.</ins>** Launch parallel jobs over cluster compute nodes.
```
python submit_jobs_slurm.py --sweep=example --data_dir=data_example --cluster=roihu --seeds=0-9 --seeds_per_chunk=5 --skip_duplicates
```

`--cluster` selects a settings file in `configs/slurm` (directories, modules, account, ...).

Each configuration's seeds are split into chunks, and each chunk runs on a
separate process within the same job via SLURM tasks. This script assigns unique
names to jobs and checks for existing queued/running configurations. With
`--skip_duplicates`, seeds that are already queued, running, or completed are not
submitted again.  
Run `bash inspect_jobs.sh` to print details about one or more running jobs, or
`bash inspect_jobs.sh --progress_only` to check the progress of each job, e.g.
```shell
Job        Steps                   Time
1492317    18000 / 300000 (6%)     40m26s / 1d11h (2%)  [slowest of 8 task(s), fastest at 21000]
1492318    18000 / 300000 (6%)     40m26s / 1d11h (2%)  [slowest of 8 task(s), fastest at 21000]
 ```
Run `bash detect_jobs_err.sh` to write a report summarizing jobs that ended
prematurely due to errors.

To list the runs a sweep or a plot config still misses in a data directory, run
```
python prepare_missing_runs.py --sweep example --folder data_example --n_seeds 10
```
It prints the missing seeds of every configuration and writes
`data_example/submit_missing_runs.py`, which relaunches them on SLURM.

## Data Processing and Visualization
After a sweep is complete (e.g., the example sweep above), run
```
python process_data.py -f data_example/
```
This converts all data to a Pandas DataFrame and saves it to `data_example/results.parquet` as
[a parquet file](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_parquet.html).
Then, there are two default scripts to visualize the results (both save files under
`data_example/plots/`).

**<ins>Interactive.</ins>** Generate interactive curve plots or heatmaps, where
you can select the statistic to display, the seeds, switch scale, zoom in/out, ...
```
python interactive_curves.py -f data_example --sweep=example -v --stats train test value_loss --with_seeds
python interactive_heatmaps.py -f data_example --sweep=example -v --progression_step=0.1 --rng_seed 0 1 2
```

<p align="center">
  <img src="assets/example_interactive_curves.gif" width="670" alt="Example Interactive Curves">
  <img src="assets/example_interactive_heatmaps.gif" width="670" alt="Example Interactive Heatmaps">
</p>

> These files grow with the size of the sweep and the number of statistics displayed,
especially with the `--with_seeds` option.

**<ins>Customized Plots.</ins>** Aggregate results with custom labels, axes limits,
colors, filtered configurations, ... Customizations are defined in [`configs/plots/`](configs/plots).
```
python plot_results.py -f data_example --plot=example -v --with_auc
python plot_heatmaps.py -f data_example --plot=example -v --progression_step=0.1 --shared_vmap=same_figure
python plot_violin.py -f data_example -p example -v
```

<p align="center">
  <img src="assets/train_gridworlds_curves.png" width="380" alt="Example Plots"> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/four_rooms.png" width="250" alt="Example Heatmaps"> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/train_gridworlds_violin.png" width="140" alt="Example Violins">
</p>

> All plotting scripts take optional arguments for further customization. For
example, both `interactive_curves.py` and `plot_results.py` can aggregate results
over environments with the metrics of [rliable](https://github.com/google-research/rliable):
interquartile mean, probability of improvement, and performance profiles,
all with stratified-bootstrap confidence intervals.
Refer to each script's docstring and `--help` for the full list of options.

## W&B Logging
All statistics are also uploaded to W&B if the run is configured with `wandb.mode=online`
or `wandb.mode=offline`.

However, launching too many parallel runs with `wandb.mode=online` (e.g., many
jobs for a sweep) may flood W&B and give you `ERROR retrying HTTP 500`. To prevent
that, run in offline mode and sync later with
```
wandb sync --sync-all
```

> W&B also supports parallel sync with `wandb beta sync -n`.

Another alternative, which also works with `wandb.mode=disabled`, is to upload
the runs saved in a data directory after training.
```
python process_data.py -f <data_dir>
python upload_wandb.py -f <data_dir> --project <project> --entity <entity> -j <n_jobs>
```
The script uploads every run in the parquet generated by `process_data.py`.
Again, too many parallel jobs may flood W&B and some runs may fail to upload.
Running the script again skips the runs already finished in W&B, resumes the
unfinished ones, and retries the failed ones.

## Roadmap
- PPO, SAC, DDPG.
- Easier network customization via YAML.
- Save intermediate models, then checkpoint and resume.
- Resubmit a job automatically with more memory if it fails due to OOM, and resubmit
  it if it times out (requires checkpoint and resume above).
- Branch for JAX and Gymnax.

## License
This project is licensed under the [MIT License](LICENSE).

## Citation
If you use this software, please cite it as below (see [CITATION.cff](CITATION.cff)).

```bibtex
@software{parisi2026rlanvil,
  author  = {Parisi, Simone},
  title   = {RL-Anvil},
  year    = {2026},
  url     = {https://github.com/sparisi/rl-anvil},
  version = {1.0},
  license = {MIT},
}
```
