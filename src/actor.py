import numpy as np
from omegaconf import DictConfig

import src.approximator
import src.distributions
from src.critic import Critic


class Actor:
    """
    Actor that draws actions from a distribution (see src.distributions)
    parameterized by some values `_x`.
    For example, a softmax actor draws discrete actions according to probabilities
        exp(x(s, a) / ε) / Σ_i exp(x(s, a_i) / ε)
    and a Gaussian actor draws actions from
        a ~ N(μ(s), σ(s)²)
    with the values x(s) holding the mean μ(s) and the log-standard deviation
    log σ(s).

    In this base class, the values are given by the critic (there is no learned
    actor).
    """

    def __init__(
        self,
        critic: Critic,
        distribution: DictConfig,
        seed: int = None,
        **kwargs,
    ):
        """
        Args:
            critic (Critic): the critic,
            distribution (DictConfig): configuration of the distribution,
            seed (int): seed for reproducibility,
        """

        self._critic = critic
        self._train = True
        self._distribution = getattr(src.distributions, distribution.id)(
            **distribution,
            act_space=critic.act_space,
        )
        # The constant by which the entropy of the distribution
        # divides -E_π[log π(a|s)] for the action space of the critic.
        self.entropy_scale = self._distribution.entropy_scale(critic.act_space)
        Actor.reset(self, seed=seed)

    def __call__(self, obs, rng_generator, **kwargs):
        """
        Draw one action in one state, and return it with its log-probability
        and the entropy of the distribution it was drawn from.
        Not vectorized in training mode, when the action comes from `explore`.
        In evaluation mode, the action comes from `greedy`, which is vectorized.
        """

        if self._train:
            self.t += 1
            return self.explore(obs, rng_generator, **kwargs)
        else:
            return self.greedy(obs, rng_generator, **kwargs)

    def _x(self, obs, target=False):
        """
        Return the estimates of the critic.
        """

        return self._critic(obs, target=target)

    def log_prob(self, obs, act=None, target=False):
        """
        Return the log-probabilities of the actions, or of all actions if none
        is given and the actions are discrete. Vectorized.
        """

        return self._distribution.log_prob(self._x(obs, target=target), act)

    def explore(self, obs, rng_generator, **kwargs):
        """
        Draw one action in one state from the policy, and return it with its
        log-probability and the entropy of the policy in the state (see
        `entropy`).
        """

        x = self._x(obs)
        act = self._distribution.sample(x, rng_generator)
        log_p = self._distribution.log_prob(x, act)
        entropy = -self._distribution.expectation(x, lambda act, log_p: log_p, rng_generator) / self.entropy_scale
        return act, log_p, entropy

    def greedy(self, obs, rng_generator, **kwargs):
        """
        Return the most probable action (ties of discrete actions are broken
        randomly). Its log-probability and entropy are zero. Vectorized.
        """

        x = self._x(obs)
        zeros = np.zeros(np.shape(x)[:-1])
        return self._distribution.mode(x, rng_generator), zeros, zeros

    def entropy(self, obs, rng_generator):
        """
        Return the entropy -E_π[log π(a|s)] / `entropy_scale` of the policy at
        the states `obs`, computed by the `expectation` of the distribution with
        the generator `rng_generator`: exactly over all the actions, or from
        drawn actions. Vectorized.
        """

        return -self._distribution.expectation(self._x(obs), lambda act, log_p: log_p, rng_generator) / self.entropy_scale

    def expectation(self, obs, fn, rng_generator):
        """
        Return E_π[fn(a, log π(a|s))] at the states `obs`, where fn(act, log_p)
        maps actions and their log-probabilities to values, computed by the
        distribution with the generator `rng_generator` for the actions it
        draws. Vectorized.
        """

        return self._distribution.expectation(self._x(obs), fn, rng_generator)

    def stats(self, obs):
        """
        Return the statistics of the distribution at the states `obs` (see
        the distribution).
        """

        return self._distribution.stats(self._x(obs))

    def info(self):
        return self._distribution.info()

    def rng_generator(self, seed=None):
        return np.random.default_rng(seed=seed)

    def update(self, *args, **kwargs):
        return {}

    def post_update(self, *args, **kwargs):
        pass

    def post_step(self, *args, **kwargs):
        self._distribution.step()

    def reset(self, seed=None):
        self.t = 0
        self._distribution.reset(seed)

    def reset_episode(self, obs, rng_generator=None):
        pass

    def eval(self):
        self._train = False

    def train(self):
        self._train = True

    def copy_from(self, source):
        self.t = source.t
        self._train = source._train
        self._distribution.copy_from(source._distribution)
        self._critic.copy_from(source._critic)


class NetworkActor(Actor):
    """
    Actor with its own network, updated following the actor-critic paradigm.
    The values `_x` are the outputs of the network.
    Similarly to NetworkCritic, it has a target policy (a soft or hard copy of
    the main policy network).
    """

    def __init__(
        self,
        critic: Critic,
        target_copy_frequency: int,
        tau: float,
        distribution: DictConfig,
        pi: DictConfig,
        seed: int = None,
        **kwargs,
    ):
        """
        Args:
            critic (Critic): the critic,
            target_copy_frequency (int): after how many updates the target
                network of the actor is updated (hard or Polyak copy of the
                network),
            tau (float): Polyak averaging coefficient of the target network,
            distribution (DictConfig): configuration of the distribution,
            pi (DictConfig): configuration of the network. With continuous
                actions, a loss other than nll_loss raises a ValueError,
            seed (int): seed to initialize the network for reproducibility,
        """

        Actor.__init__(self, critic, distribution, seed=seed, **kwargs)
        if critic.n_actions is None and pi.loss.id != "nll_loss":
            raise ValueError(f"{pi.loss.id} needs discrete actions: set agent.actor.pi.loss.id to nll_loss")
        self.target_copy_frequency = target_copy_frequency
        self.target_copy_counter = 0
        self.tau = tau
        n_outputs = self._distribution.n_outputs(critic.act_space)
        self._pi = getattr(src.approximator, pi.id)(
            critic.obs_shape,
            n_outputs,
            **pi,
            distribution=self._distribution,
            seed=seed,
        )
        self._pi_target = getattr(src.approximator, pi.id)(
            critic.obs_shape,
            n_outputs,
            **pi,
            distribution=self._distribution,
            seed=seed,
        )
        self._pi_target.copy_from(self._pi)

    def _x(self, obs, target=False):
        """
        Return the outputs of the network.
        """

        net = self._pi_target if target else self._pi
        return net(obs)

    def reparam_update(self, obs, loss_fn, rng_generator, weights=1.0):
        """
        Update using the reparameterization trick (Kingma and Welling, 2014).
        See PolicyNetwork.reparam_update for more details.
        """

        obs = np.asarray(obs, dtype=np.float32)
        eps = rng_generator.standard_normal((obs.shape[0], *self._critic.act_space.shape))
        weights = np.broadcast_to(weights, obs.shape[:1]).astype(np.float32)
        loss, gradient_norm = self._pi.reparam_update(obs, eps, loss_fn, weights)

        return {
            "policy_loss": loss.mean(),
            "policy_grad_norm": gradient_norm,
        }

    def update(
        self,
        obs,
        act,
        ratio,
        advantage,
        weight=None,
        loss_fn=None,
        loss_fn_weights=1.0,
        rng_generator=None,
        **kwargs,
    ):
        """
        Take one step on the network and return the mean loss and the gradient
        norm. Every sample is weighted by the product of the importance
        sampling ratio, the advantage, and the optional weight. With `loss_fn`,
        the loss of every sample also has the term `loss_fn` of an action drawn
        by reparameterization with the noise of `rng_generator`, weighted by
        `loss_fn_weights`. See PolicyNetwork.update for more details.
        """

        weighted_advantage = advantage if weight is None else advantage * weight
        weights = weighted_advantage * ratio
        eps = None
        if loss_fn is not None:
            eps = rng_generator.standard_normal((len(obs), *self._critic.act_space.shape))
            loss_fn_weights = np.broadcast_to(loss_fn_weights, len(obs)).astype(np.float32)
        loss, gradient_norm, _ = self._pi.update(
            obs,
            target=act,
            weights=weights,
            loss_fn=loss_fn,
            loss_fn_weights=loss_fn_weights,
            eps=eps,
        )

        return {
            "policy_loss": loss.mean(),
            "policy_grad_norm": gradient_norm,
        }

    def post_update(self, *args, **kwargs):
        """
        Update the target network.
        """

        Actor.post_update(self)
        self.target_copy_counter += 1
        if self.target_copy_counter % self.target_copy_frequency == 0:
            self.target_copy_counter = 0
            self._pi_target.copy_from(self._pi, self.tau)

    def post_step(self, *args, **kwargs):
        Actor.post_step(self)
        self._pi.post_step()

    def reset(self, seed=None):
        Actor.reset(self, seed=seed)
        self.target_copy_counter = 0
        self._pi.reset(seed=seed)
        self._pi_target.copy_from(self._pi)

    def copy_from(self, source):
        Actor.copy_from(self, source)
        self.target_copy_frequency = source.target_copy_frequency
        self.target_copy_counter = source.target_copy_counter
        self.tau = source.tau
        self._pi.copy_from(source._pi)
        self._pi_target.copy_from(source._pi_target)
