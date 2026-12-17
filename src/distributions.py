"""
Distributions over actions, parameterized by the values x of a state, whose
last dimension holds the parameters of one state. All methods are vectorized
over the leading dimensions of x and return np.arrays, except `rsample`, which
returns tensors, and `log_prob` with `with_gradient`, which returns tensors
differentiable in x.

The expectation E_π[fn(a, log π(a))] of a function fn is computed by
`expectation`, exactly over all the actions or estimated from drawn actions,
and the entropy of a distribution is -E_π[log π(a)] / `entropy_scale`,
computed with `expectation`.
"""

import gymnasium
import numpy as np
import torch
from abc import ABC, abstractmethod
from omegaconf import DictConfig
from torch import nn

import src.parameter
from src.utils.misc import random_argmax, random_choice


class Distribution(ABC):

    @abstractmethod
    def n_outputs(self, act_space):
        """
        Return the number of values x of a state for the action space `act_space`.
        """

    @abstractmethod
    def entropy_scale(self, act_space):
        """
        Return the constant by which the entropy divides -E_π[log π(a)] for
        the action space `act_space`.
        """

    @abstractmethod
    def expectation(self, x, fn, rng_generator):
        """
        Return E_π[fn(a, log π(a))], where fn(act, log_p) maps actions and their
        log-probabilities log_p (np.arrays) to values.
        """

    def rsample(self, x, eps):
        """
        Return the actions drawn from the distribution with the noise `eps`,
        differentiable in x.
        """

        raise NotImplementedError(f"{type(self).__name__} has no reparameterized sampling.")

    @abstractmethod
    def log_prob(self, x, act=None, with_gradient=False):
        """
        Return the log-probabilities of the actions `act`, as np.arrays, or as
        tensors differentiable in x if `with_gradient`.
        """

    @abstractmethod
    def sample(self, x, rng_generator):
        """
        Return one action drawn from the distribution.
        """

    @abstractmethod
    def mode(self, x, rng_generator):
        """
        Return the most probable action.
        """

    def stats(self, x):
        """
        Return a dictionary of statistics of the values x.
        """

        return {}

    def step(self):
        pass

    def reset(self, seed=None):
        pass

    def copy_from(self, source):
        pass

    def info(self):
        return {}


class Categorical(Distribution):
    """
    Categorical distribution over the entries of the last dimension of x, whose
    log-probabilities are given by `_log_probs`. Ties of the mode are broken
    randomly, and the entropy is normalized by the log of the number of entries.
    Expectations are exact: Σ_a π(a) · fn(a, log π(a)), with fn called once
    with `act` = None and the log-probabilities of all the entries, for the
    values of all the entries. Entries with π(a) = 0 contribute 0, whatever
    fn gives for log π(a) = -∞. The action space must be Discrete.
    """

    @abstractmethod
    def _log_probs(self, x):
        """
        Return the log-probabilities of all the entries.
        """

    def n_outputs(self, act_space):
        if not isinstance(act_space, gymnasium.spaces.Discrete):
            raise ValueError(f"{type(self).__name__} needs a Discrete action space, got {type(act_space).__name__}.")
        return act_space.n

    def entropy_scale(self, act_space):
        if not isinstance(act_space, gymnasium.spaces.Discrete):
            raise ValueError(f"{type(self).__name__} needs a Discrete action space, got {type(act_space).__name__}.")
        return np.log(act_space.n)

    def expectation(self, x, fn, rng_generator):
        log_p = self._log_probs(x).numpy()
        p = np.exp(log_p)
        with np.errstate(invalid="ignore"):
            values = p * fn(None, log_p)
        return np.where(p > 0.0, values, 0.0).sum(-1)

    def log_prob(self, x, act=None, with_gradient=False):
        """
        Return the log-probabilities of the actions `act`, or of all the
        entries if `act` is None, as np.arrays, or as tensors differentiable in
        x if `with_gradient`.
        """

        log_p = self._log_probs(x)
        if act is not None:
            act = torch.as_tensor(act, dtype=torch.long, device=log_p.device)
            log_p = torch.take_along_dim(log_p, act[..., None], dim=-1).squeeze(-1)
        return log_p if with_gradient else log_p.numpy()

    def sample(self, x, rng_generator):
        return random_choice(self._log_probs(x).exp().numpy(), rng_generator, axis=-1)

    def mode(self, x, rng_generator):
        return random_argmax(self._log_probs(x).numpy(), rng_generator, axis=-1)

    def stats(self, x):
        """
        Return the mean over the states of min_a π(a) (`min_prob`) and the
        maximum |x| (`max_abs_output`).
        """

        x = torch.as_tensor(x)
        return {
            "min_prob": self._log_probs(x).exp().min(-1).values.mean().item(),
            "max_abs_output": x.abs().max().item(),
        }


class EpsGreedy(Categorical):
    """
    ε-greedy distribution with ε = `eps`

        π(a) = (1 - ε) / |M| + ε / |A|     if a ∈ M
        π(a) = ε / |A|                     otherwise

    where |A| is the number of entries and M is the set of the maximal ones
    (ties are broken randomly).
    ε = 0 makes the distribution greedy, ε = 1 makes it uniform.
    """

    def __init__(self, eps: DictConfig, **kwargs):
        self.eps = getattr(src.parameter, eps.id)(**eps)

    def step(self):
        self.eps.step()

    def reset(self, seed=None):
        self.eps.reset()

    def copy_from(self, source):
        self.eps.copy_from(source.eps)

    def info(self):
        return {"eps": self.eps.value}

    def _log_probs(self, x):
        eps = self.eps.value
        x = torch.as_tensor(x)
        max_i = x == x.max(dim=-1, keepdim=True).values
        r = eps / x.shape[-1]
        return torch.log(torch.where(max_i, (1.0 - eps) / max_i.sum(dim=-1, keepdim=True) + r, r))


class Softmax(Categorical):
    """
    Softmax distribution with temperature ε = `eps`

        π(a) = exp(x_a / ε) / Σ_b exp(x_b / ε)

    ε → 0 makes the distribution greedy, ε → ∞ makes it uniform.
    """

    def __init__(self, eps: DictConfig, **kwargs):
        self.eps = getattr(src.parameter, eps.id)(**eps)

    def step(self):
        self.eps.step()

    def reset(self, seed=None):
        self.eps.reset()

    def copy_from(self, source):
        self.eps.copy_from(source.eps)

    def info(self):
        return {"eps": self.eps.value}

    def _log_probs(self, x):
        x = torch.as_tensor(x)
        return nn.functional.log_softmax(x / max(self.eps.value, 1e-12), dim=-1)


class Resmax(Categorical):
    """
    Resmax distribution (Miahi et al., 2023) with exploration coefficient
    ε = `eps`

        π(a) = 1 / (|A| + (max_b x_b - x_a) / ε)     if x_a < max_b x_b
        π(a) = (1 - Σ_{a' ∉ M} π(a')) / |M|          if a ∈ M

    where |A| is the number of entries and M is the set of the maximal ones.
    ε → 0 makes the distribution greedy, ε → ∞ makes it uniform.
    """

    def __init__(self, eps: DictConfig, **kwargs):
        self.eps = getattr(src.parameter, eps.id)(**eps)

    def step(self):
        self.eps.step()

    def reset(self, seed=None):
        self.eps.reset()

    def copy_from(self, source):
        self.eps.copy_from(source.eps)

    def info(self):
        return {"eps": self.eps.value}

    def _log_probs(self, x):
        eps = self.eps.value
        x = torch.as_tensor(x)
        x_max = x.max(dim=-1, keepdim=True).values
        max_i = x == x_max
        p_non_max = torch.where(max_i, 0.0, 1.0 / (x.shape[-1] + (x_max - x) / max(eps, 1e-12)))
        p_max = (1.0 - p_non_max.sum(dim=-1, keepdim=True)) / max_i.sum(dim=-1, keepdim=True)
        return torch.log(torch.where(max_i, p_max, p_non_max))


class Gaussian(Distribution):
    """
    Diagonal Gaussian distribution over continuous actions, whose mean μ is the
    first half of x and whose log-standard deviation log σ is the second half,
    clamped to [LOG_STD_MIN, LOG_STD_MAX]:

        π(a) = N(a; μ, diag(σ²))

    Log-probabilities are log-densities, and the entropy is the differential
    entropy (not normalized), estimated with `expectation`.
    `rsample` returns a = μ + σ · ε for the noise ε, differentiable in x.
    Expectations E_π[fn(a, log π(a))] are estimated by the mean of fn over
    `n_expectation` actions a drawn from π per state, with fn called once on
    actions with a leading dimension of size `n_expectation`. The action space
    must be a Box.
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, n_expectation: int = 1, **kwargs):
        """
        Args:
            n_expectation (int): number of actions drawn per state to estimate
                expectations,
        """

        self.n_expectation = n_expectation

    def n_outputs(self, act_space):
        if not isinstance(act_space, gymnasium.spaces.Box):
            raise ValueError(f"{type(self).__name__} needs a Box action space, got {type(act_space).__name__}.")
        return 2 * act_space.shape[0]

    def entropy_scale(self, act_space):
        if not isinstance(act_space, gymnasium.spaces.Box):
            raise ValueError(f"{type(self).__name__} needs a Box action space, got {type(act_space).__name__}.")
        return 1.0

    def expectation(self, x, fn, rng_generator):
        mean, _ = self._mean_log_std(x)
        eps = rng_generator.standard_normal((self.n_expectation, *mean.shape))
        act = self.rsample(x, eps).numpy()
        return fn(act, self.log_prob(x, act)).mean(0)

    def _mean_log_std(self, x):
        x = torch.as_tensor(x)
        d = x.shape[-1] // 2
        return x[..., :d], x[..., d:].clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)

    def log_prob(self, x, act=None, with_gradient=False):
        if act is None:
            raise ValueError("Continuous actions have no log-probabilities of all actions.")
        mean, log_std = self._mean_log_std(x)
        act = torch.as_tensor(act, dtype=mean.dtype, device=mean.device)
        log_p = (-0.5 * ((act - mean) / log_std.exp()) ** 2 - log_std - 0.5 * np.log(2.0 * np.pi)).sum(-1)
        return log_p if with_gradient else log_p.numpy()

    def rsample(self, x, eps):
        mean, log_std = self._mean_log_std(x)
        eps = torch.as_tensor(eps, dtype=mean.dtype, device=mean.device)
        return mean + log_std.exp() * eps

    def sample(self, x, rng_generator):
        mean, _ = self._mean_log_std(x)
        return self.rsample(x, rng_generator.standard_normal(mean.shape)).numpy()

    def mode(self, x, rng_generator):
        return self._mean_log_std(x)[0].numpy()

    def stats(self, x):
        """
        Return the mean log σ (`log_std_mean`) and the maximum |μ|
        (`max_abs_mean`).
        """

        mean, log_std = self._mean_log_std(x)
        return {
            "log_std_mean": log_std.mean().item(),
            "max_abs_mean": mean.abs().max().item(),
        }


class TanhGaussian(Gaussian):
    """
    Gaussian whose log-probabilities are the log-densities of tanh(u), for the
    Gaussian sample u:

        log π(u) = log N(u; μ, diag(σ²)) - Σ_i log(1 - tanh²(u_i))

    The actions are the samples u, which the environment squashes into its
    action space (see TanhSquashAction), so the log-probabilities are those of
    the executed actions, up to the constant of the affine map to the bounds
    of the action space. The entropy is that of the squashed actions.
    """

    def log_prob(self, x, act=None, with_gradient=False):
        log_p = Gaussian.log_prob(self, x, act, with_gradient=True)
        act = torch.as_tensor(act, dtype=log_p.dtype, device=log_p.device)
        # log(1 - tanh(u)²) = 2 (log 2 - u - softplus(-2 u))
        log_jac = (2.0 * (np.log(2.0) - act - nn.functional.softplus(-2.0 * act))).sum(-1)
        log_p = log_p - log_jac
        return log_p if with_gradient else log_p.numpy()
