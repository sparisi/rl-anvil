import numpy as np
import torch
from abc import ABC, abstractmethod
from omegaconf import DictConfig
import gymnasium

import src.approximator
import src.parameter


class Critic(ABC):
    @abstractmethod
    def __call__(self, **kwargs):
        pass

    @abstractmethod
    def __init__(self, **kwargs):
        pass

    @abstractmethod
    def update(self, **kwargs):
        pass

    @abstractmethod
    def reset(self, seed=None):
        pass

    @abstractmethod
    def copy_from(self, source):
        pass

    @abstractmethod
    def rng_generator(self, seed=None):
        pass

    def post_update(self, *args, **kwargs):
        pass

    def post_step(self, *args, **kwargs):
        pass

    def reset_episode(self, obs, rng_generator=None):
        pass


class NetworkCritic(Critic):
    """
    Generic class for critics with a neural network and a target network.
    It defines basic hyperparameters (learning rate, Polyak coefficient, ...)
    and functions (copy of the target network, ...).
    It also keeps visit counts that are updated by the data collection procedure.
    """

    def __init__(
        self,
        obs_space: gymnasium.spaces.Box,
        act_space: gymnasium.spaces.Space,
        lr: DictConfig,
        target_copy_frequency: int,
        tau: float,
        approximator: DictConfig,
        seed: int = None,
        **kwargs,
    ):
        """
        Args:
            obs_space (gymnasium.spaces.Box): observation space,
            act_space (gymnasium.spaces.Space): action space, Discrete or Box,
            lr (DictConfig): configuration to initialize the learning rate,
            target_copy_frequency (int): after how many updates the target
                network is updated (hard or Polyak copy of the network),
            tau (float): Polyak averaging coefficient,
            approximator (DictConfig): configuration to initialize the networks,
            seed (int): seed to initialize the networks for reproducibility,
        """

        self.lr = getattr(src.parameter, lr.id)(**lr)
        self.obs_shape = obs_space.shape
        self.act_space = act_space
        self.n_actions = getattr(act_space, "n", None)  # None for continuous actions

        # Subclasses set `n_outputs`, the number of outputs of the networks, and
        # optionally `input_shape`, the shape of their input (the shape of the
        # observations by default), before calling `NetworkCritic.__init__`.
        input_shape = getattr(self, "input_shape", obs_space.shape)
        self.net = getattr(src.approximator, approximator.id)(
            input_shape,
            self.n_outputs,
            **approximator,
            seed=seed,
        )
        self.net_target = getattr(src.approximator, approximator.id)(
            input_shape,
            self.n_outputs,
            **approximator,
            seed=seed,
        )

        self.target_copy_frequency = target_copy_frequency
        self.target_copy_counter = 0
        self.tau = tau
        self.n_updates = 0
        self.visit_count = None  # Will be set in the experiment
        NetworkCritic.reset(self, seed=seed)

    def __call__(self, obs, act=None, target=False, **kwargs):
        if target:
            return self.net_target(obs, act)
        return self.net(obs, act)

    def update(self, obs, target, act=None, weights=1.0, **kwargs):
        """
        Take one step on the network toward `target`, for the outputs of the
        actions `act` or for all outputs if `act` is None, and return a
        dictionary of statistics. `target` is a function that takes the critic
        and returns the array of targets. The loss in the statistics has the
        shape of the array.
        """

        self.n_updates += 1

        target = target(self)
        target_shape = np.shape(target)
        weights = np.broadcast_to(weights, target_shape)

        obs = np.reshape(obs, (-1, *self.obs_shape))
        n = obs.shape[0]
        if act is None:
            target = np.reshape(target, (n, -1))
            weights = self.lr.value * np.reshape(weights, (n, -1))
        else:
            act = np.reshape(act, n)
            target = np.reshape(target, n)
            weights = self.lr.value * np.reshape(weights, n)
        loss, gradient_norm, value = self.net.update(
            obs,
            act,
            target=target,
            weights=weights,
        )

        return {
            "value_loss": np.reshape(loss, target_shape),
            "value_grad_norm": gradient_norm,
            "value_mean": value.mean(),
        }

    def post_step(self, *args, **kwargs):
        self.lr.step()

    def reset(self, seed=None):
        self.lr.reset()
        self.net.reset(seed=seed)
        self.net_target.reset(seed=seed)
        self.target_copy_counter = 0

    def post_update(self):
        if self.n_updates > 0:
            self.target_copy_counter += 1
            if self.target_copy_counter % self.target_copy_frequency == 0:
                self.target_copy_counter = 0
                self.net_target.copy_from(self.net, self.tau)

    def copy_from(self, source):
        self.target_copy_frequency = source.target_copy_frequency
        self.target_copy_counter = source.target_copy_counter
        self.tau = source.tau
        self.n_updates = source.n_updates
        self.lr.copy_from(source.lr)
        self.net.copy_from(source.net)
        self.net_target.copy_from(source.net_target)

    def rng_generator(self, seed=None):
        return np.random.default_rng(seed=seed)


class Ensemble(Critic):
    """
    Ensemble of Q-critics. Each member has its own target network, i.e.,

        Q_1  Q_2  ...  Q_K
        ↓    ↓         ↓
        Q‾_1 Q‾_2 ...  Q‾_K

    Q‾_k denotes the target network of Q_k, and is updated from it.
    Each call to update() trains one member Q_i, chosen at random. The target
    function passed to update() is evaluated with the member's own networks,
    i.e.,

        Q_i(s_t, a_t) target: r + γ · Q‾_i(s_{t+1}, argmax_a Q_i(s_{t+1}, a)) with i random

    Members never bootstrap from each other's target networks, so each one
    remains an independent estimate and the spread of the ensemble measures
    their disagreement, as in Bootstrapped DQN (Osband et al., 2016) and
    SUNRISE (Lee et al., 2021).

    The attribute "aggregation" determines how the ensemble aggregates the values
    of the critics:
    - min: Q(s, a) = min_k Q_k(s, a)
    - max: Q(s, a) = max_k Q_k(s, a)
    - mean: Q(s, a) = mean Q_k(s, a)
    - ucb: Q(s, a) = mean_k Q_k(s, a) + kappa · std_k Q_k(s, a)
    - random: Q(s, a) = Q_k(s, a) with k random
    - episodic: Q(s, a) = Q_k(s, a) with k drawn by reset_episode at the start
      of the episode (store in self.episode_critic_idx), one per environment
      when the reset observation stacks several
    """

    def __init__(
        self,
        obs_space: gymnasium.spaces.Box,
        act_space: gymnasium.spaces.Discrete,
        n_critics: int,
        critics_id: str,
        aggregation: str = "min",
        kappa: float = 0.0,
        update_all: bool = False,
        seed: int = None,
        **kwargs,
    ):
        """
        Args:
            n_critics (int): number of members,
            critics_id (str): class of the members,
            aggregation (str): how the values of the members are aggregated,
            kappa (float): weight of the standard deviation of the members
                under the ucb aggregation,
            update_all (bool): if True, each call to update() trains every
                member on the batch, with its own networks. If False, it
                trains one member chosen at random,
            seed (int): seed from which the seeds of the members are drawn
                (see `_member_seeds`),
        """

        self.update_all = update_all
        self.n_critics = n_critics
        assert (
            aggregation in ("min", "max", "mean", "ucb", "random", "episodic")
        ), f"aggregation must be either min, max, mean, ucb, random, or episodic (got {aggregation})"
        self.aggregation = aggregation
        self.kappa = kappa
        self.obs_shape = obs_space.shape
        self.episode_critic_idx = None
        self.n_updates = 0  # Calls to update(), whatever members each call trains
        critic_cls = globals()[critics_id]
        self.critics = [
            critic_cls(
                obs_space,
                act_space,
                seed=member_seed,
                **kwargs,
            )
            for member_seed in self._member_seeds(seed)
        ]

    def __getattr__(self, name):
        # Proxy attribute lookups to the first critic so that callers can
        # access e.g. self.n_actions, self.visit_count transparently.
        #
        # __getattr__ is only called when normal lookup fails, so Ensemble's
        # own attributes (critics, n_critics) are never intercepted.
        #
        # Use object.__getattribute__ to access critics: if critics is not yet
        # set (e.g. during deepcopy reconstruction), this raises AttributeError
        # cleanly instead of recursing back into __getattr__.
        critics = object.__getattribute__(self, 'critics')
        return getattr(critics[0], name)

    def __call__(self, *args, rng_generator=None, **kwargs):
        if rng_generator is None:
            rng_generator = self.rng_generator()

        if self.aggregation == "random":
            i = rng_generator.integers(self.n_critics)
            return self.critics[i](*args, **kwargs)

        if self.aggregation == "episodic":
            idx = self.episode_critic_idx
            if idx is None:
                raise RuntimeError("The episodic aggregation needs reset_episode before the first call.")
            if np.ndim(idx) == 0:  # One environment: one member, call only that
                return self.critics[idx](*args, **kwargs)
            else:  # Parallel environments: call all members and ensure environment indexing is correct
                values = np.stack([c(*args, **kwargs) for c in self.critics], axis=0)
                if values.shape[1] != len(idx):
                    raise ValueError(
                        f"The episodic aggregation holds {len(idx)} environments, but the "
                        f"values have {values.shape[1]} rows along their leading axis."
                    )
                return values[idx, np.arange(len(idx))]

        values = torch.stack([torch.as_tensor(c(*args, **kwargs)) for c in self.critics])
        if self.aggregation == "min":
            values = values.min(dim=0).values
        elif self.aggregation == "max":
            values = values.max(dim=0).values
        elif self.aggregation == "mean":
            values = values.mean(dim=0)
        elif self.aggregation == "ucb":
            values = values.mean(dim=0) + self.kappa * values.std(dim=0, correction=0)
        return values if kwargs.get("with_gradient", False) else values.numpy()

    def update(self, obs, *args, rng_generator=None, **kwargs):
        """
        Update one member chosen at random, or every member with `update_all`,
        and return the statistics of the update (averaged over the members
        with `update_all`), with the standard deviation of the members' values
        of `obs` and of the actions `act` of the update ("q_std"), averaged
        over the batch.
        """

        if rng_generator is None:
            rng_generator = self.rng_generator()
        self.n_updates += 1

        # Each member is updated with its own target network.
        # Sharing target networks between members (e.g., randomly shuffling
        # targets or using the min-value of all targets) would pull them toward
        # the same function and shrink the spread of the ensemble.
        if self.update_all:
            member_stats = [c.update(obs, *args, **kwargs) for c in self.critics]
            stats = {k: np.mean([s[k] for s in member_stats], axis=0) for k in member_stats[0]}
        else:
            i = rng_generator.integers(self.n_critics)
            stats = self.critics[i].update(obs, *args, **kwargs)

        values = np.stack([c(obs, kwargs.get("act")) for c in self.critics], axis=0)
        return stats | {"q_std": values.std(axis=0).mean()}

    def post_update(self):
        for c in self.critics:
            c.post_update()

    def post_step(self, *args, **kwargs):
        for c in self.critics:
            c.post_step(*args, **kwargs)

    def reset_episode(self, obs, rng_generator=None):
        """Under the episodic aggregation, draw from `rng_generator` (a new
        unseeded one when None) the member that answers for the episode: one
        int when `obs` is the reset observation of one environment, one per
        environment when it stacks several along its leading axis. Other
        aggregations draw nothing."""

        if self.aggregation == "episodic":
            if rng_generator is None:
                rng_generator = self.rng_generator()
            n_envs = np.shape(obs)[0] if np.ndim(obs) > len(self.obs_shape) else None
            self.episode_critic_idx = rng_generator.integers(self.n_critics, size=n_envs)

    def _member_seeds(self, seed):
        """
        Return the seeds of the members, drawn from np.random.SeedSequence(seed),
        or None for every member if `seed` is None.
        """

        if seed is None:
            return [None] * self.n_critics
        return [int(s) for s in np.random.SeedSequence(seed).generate_state(self.n_critics)]

    def reset(self, seed=None):
        for c, member_seed in zip(self.critics, self._member_seeds(seed)):
            c.reset(seed=member_seed)

    def copy_from(self, source):
        self.n_critics = source.n_critics
        self.n_updates = source.n_updates
        self.kappa = source.kappa
        self.update_all = source.update_all
        for c, sc in zip(self.critics, source.critics):
            c.copy_from(sc)

    def rng_generator(self, seed=None):
        return np.random.default_rng(seed=seed)


class PessimisticEnsemble(Ensemble):
    """
    Ensemble of Q-critics trained toward one shared target. Calls return the
    element-wise minimum of the members' values. The target function passed to
    update() is evaluated once with the ensemble, so every value of the target
    networks it reads is min_k Q‾_k (‾ stands for "target"), as in clipped
    double Q-learning (Fujimoto et al., 2018) and Maxmin Q-learning (Lan et al., 2020).
    Every call to update() trains every member toward the resulting targets.
    """

    def __init__(self, obs_space, act_space, n_critics, critics_id, seed=None, **kwargs):
        """
        Build the ensemble with the "min" aggregation and `update_all`. Passing
        `aggregation` or `update_all` raises a TypeError.
        """

        Ensemble.__init__(
            self,
            obs_space,
            act_space,
            n_critics,
            critics_id,
            aggregation="min",
            update_all=True,
            seed=seed,
            **kwargs,
        )

    def update(self, obs, target, **kwargs):
        """
        Evaluate the target function `target` with the ensemble, then update
        every member toward the resulting array and return the statistics of
        the update averaged over the members.
        """

        self.n_updates += 1
        values = target(self)
        member_stats = [c.update(obs, lambda critic: values, **kwargs) for c in self.critics]
        return {k: np.mean([s[k] for s in member_stats], axis=0) for k in member_stats[0]}


class QNetwork(NetworkCritic):
    """
    Instance of NetworkCritic that uses neural network Q-functions.
    With discrete actions, the network has one output per action. With a box
    of continuous actions, the network has one output Q(s, a) on the
    concatenation of the flat observation and the action, and calls and
    updates must pass the actions.
    """

    def __init__(
        self,
        obs_space: gymnasium.spaces.Box,
        act_space: gymnasium.spaces.Space,
        **kwargs,
    ):
        self.continuous = isinstance(act_space, gymnasium.spaces.Box)
        if self.continuous:
            if len(obs_space.shape) != 1:
                raise ValueError(f"Continuous actions need flat observations, got shape {obs_space.shape}")
            self.n_outputs = 1
            self.input_shape = (obs_space.shape[0] + act_space.shape[0],)
        else:
            self.n_outputs = act_space.n
        NetworkCritic.__init__(self, obs_space, act_space, **kwargs)

    def _inputs(self, obs, act):
        """
        Return the tensor concatenating the observations and the actions, with
        their leading dimensions broadcast. The actions may be a tensor with
        gradient.
        """

        obs = torch.as_tensor(obs, dtype=torch.float, device=self.net.device)
        act = torch.as_tensor(act, dtype=torch.float, device=self.net.device)
        batch_shape = torch.broadcast_shapes(obs.shape[:-1], act.shape[:-1])
        return torch.cat([obs.expand(*batch_shape, -1), act.expand(*batch_shape, -1)], dim=-1)

    def __call__(self, obs, act=None, target=False, with_gradient=False, **kwargs):
        """
        Return the values of the observations, or of the actions `act`. With
        continuous actions, `act` is required, and with `with_gradient` the
        values are a tensor differentiable in the parameters of the network
        and in the actions.
        """

        if not self.continuous:
            return NetworkCritic.__call__(self, obs, act, target=target)
        if act is None:
            raise ValueError("A Q-network over continuous actions needs the actions.")
        net = self.net_target if target else self.net
        return net(self._inputs(obs, act), with_gradient=with_gradient)[..., 0]

    def update(self, obs, target, act=None, weights=1.0, **kwargs):
        """
        Take one step on the network toward `target` and return a dictionary
        of statistics, as NetworkCritic.update. With continuous actions,
        `act` is required.
        """

        if not self.continuous:
            return NetworkCritic.update(self, obs, target, act=act, weights=weights, **kwargs)

        self.n_updates += 1

        target = target(self)
        target_shape = np.shape(target)
        weights = np.broadcast_to(weights, target_shape)

        x = self._inputs(obs, act).reshape(-1, self.input_shape[0])
        n = x.shape[0]
        loss, gradient_norm, value = self.net.update(
            x,
            target=np.reshape(target, (n, 1)),
            weights=self.lr.value * np.reshape(weights, (n, 1)),
        )

        return {
            "value_loss": np.reshape(loss, target_shape),
            "value_grad_norm": gradient_norm,
            "value_mean": value.mean(),
        }


class VNetwork(NetworkCritic):
    """
    Instance of NetworkCritic that uses neural network V-functions.
    """

    def __init__(self, *args, **kwargs):
        self.n_outputs = 1
        NetworkCritic.__init__(self, *args, **kwargs)
