import numpy as np
from functools import partial

from src.actor import Actor
from src.critic import Critic
from src.utils.misc import random_argmax
from src.utils.running_stats import RunningStandardization

# Upper bound of the entropy coefficient α tuned by `target_entropy`. It keeps
# the α-scaled entropy samples of the actor within float32 range.
ALPHA_MAX = 1e6


# ------------------------------------------------------------------------------
# -------------------------------- TD TARGETS ----------------------------------
# ------------------------------------------------------------------------------

def is_act_greedy(
    q: np.array,
    act: np.array,
    axis: int,
    rtol: float = 0.0,
    atol: float = 0.0,
):
    """
    Returns an array of booleans where True denotes if the action is greedy given
    a Q-function, i.e., if max_a' Q(s, a') == Q(s, a) with some relative and
    absolute tolerance, Q(s, a) >= max_a' Q(s, a') - (atol + rtol |max_a' Q(s, a')|).
    """

    extra_nd = q.ndim - act.ndim - 1
    idx = act[(...,) + (None,) * (1 + extra_nd)]
    chosen_q = np.take_along_axis(q, idx, axis=axis).squeeze(axis=axis)
    q_max = q.max(axis=axis)
    return chosen_q >= q_max - (atol + np.abs(q_max) * rtol)


def td_target(
    rwd: np.array,
    term: np.array,
    trunc: np.array,
    is_next_act_greedy: np.array,
    next_value: np.array,
    gamma: float,
    lmbda: float,
):
    """
    Compute the TD(λ) n-step target of every step of a batch of sequences and
    return it, with shape (batch size, sequence length). Vectorized.

    Args:
        rwd (np.array): r_t,
        term (np.array): True if s_{t+1} is terminal (no bootstrap from it),
            False otherwise,
        trunc (np.array): True if the trace must not continue from step t to
            step t+1, because the episode was truncated after step t or because
            the sequence does not continue there. The one-step bootstrap from
            next_value still applies at t,
        is_next_act_greedy (np.array): True if a_{t+1} is greedy, False otherwise,
        next_value (np.array): value of the next state, i.e., max_a Q(s_{t+1}, a),
        gamma (float): discount factor,
        lmbda (float): eligibility trace factor,
    """

    bootstrap_val = next_value * (1.0 - term)
    lambda_returns = rwd + gamma * bootstrap_val
    T = rwd.shape[1]  # shape is (batch size, sequence length, ...)

    if lmbda == 0.0 or T == 1:
        return lambda_returns

    cut = np.logical_or(term, trunc)

    for t in range(T - 2, -1, -1):
        bellman_error = lambda_returns[:, t + 1] - bootstrap_val[:, t]
        current_lambda = lmbda * is_next_act_greedy[:, t]  # WATKIN'S CUT
        factor = gamma * current_lambda
        lambda_returns[:, t] += (1.0 - cut[:, t]) * factor * bellman_error

    return lambda_returns


def retrace_target(
    rwd: np.array,
    term: np.array,
    trunc: np.array,
    next_value: np.array,
    next_q: np.array,
    c: np.array,
    gamma: float,
    lmbda: float,
):
    """
    Compute the Retrace target (Munos et al., 2016) of every step of a batch of
    sequences and return it, with shape (batch size, sequence length). Vectorized.

        Q_ret(t) = r_t + γ · (V(s_{t+1}) + λ · c_{t+1} · (Q_ret(t+1) - Q(s_{t+1}, a_{t+1})))

    Args:
        rwd (np.array): r_t,
        term (np.array): True if s_{t+1} is terminal (no bootstrap from it),
            False otherwise,
        trunc (np.array): True if the trace must not continue from step t to
            step t+1, because the episode was truncated after step t or because
            the sequence does not continue there. The one-step bootstrap from
            next_value still applies at t,
        next_value (np.array): V(s_{t+1}) = Σ_a π(a|s_{t+1}) · Q(s_{t+1}, a), or
            its soft value Σ_a π(a|s_{t+1}) · (Q(s_{t+1}, a) - α · log π(a|s_{t+1}) / log|A|),
        next_q (np.array): Q(s_{t+1}, a_{t+1}), with shape (batch size,
            sequence length - 1),
        c (np.array): truncated importance ratio of a_{t+1} between the target
            policy π and the behaviour policy μ,
            min(1, π(a_{t+1}|s_{t+1}) / μ(a_{t+1}|s_{t+1})), with shape
            (batch size, sequence length - 1) (None for 1),
        gamma (float): discount factor,
        lmbda (float): eligibility trace factor,
    """

    bootstrap_val = next_value * (1.0 - term)
    target = rwd + gamma * bootstrap_val
    T = rwd.shape[1]  # shape is (batch size, sequence length, ...)

    if lmbda == 0.0 or T == 1:
        return target

    c = np.ones_like(next_q) if c is None else c
    cut = np.logical_or(term, trunc)

    for t in range(T - 2, -1, -1):
        target[:, t] += (1.0 - cut[:, t]) * gamma * lmbda * c[:, t] * (target[:, t + 1] - next_q[:, t])

    return target


def vtrace_target(
    rwd: np.array,
    term: np.array,
    trunc: np.array,
    value: np.array,
    next_value: np.array,
    gamma: float,
    lmbda: float,
    rho: np.array = None,
    c: np.array = None,
):
    """
    Compute the V-trace targets (Espeholt et al., 2018).
    With rho = c = 1 (on-policy), the targets are the λ-returns.

    Args:
        rwd (np.array): r_t,
        term (np.array): True if s_{t+1} is terminal (no bootstrap from it),
            False otherwise,
        trunc (np.array): True if the trace must not continue from step t to
            step t+1, because the episode was truncated after step t or because
            the sequence does not continue there. The one-step bootstrap from
            next_value still applies at t,
        value (np.array): V(s_t),
        next_value (np.array): V(s_{t+1}),
        gamma (float): discount factor,
        lmbda (float): eligibility trace factor,
        rho (np.array): truncated importance ratio of a_t weighting the TD error
            of step t (None for 1),
        c (np.array): truncated importance ratio of a_t weighting the trace from
            step t to step t+1 (None for 1),
    """

    rho = 1.0 if rho is None else rho
    c = np.ones_like(rwd) if c is None else c
    bootstrap_val = next_value * (1.0 - term)
    cut = np.logical_or(term, trunc)
    T = rwd.shape[1]  # shape is (batch size, sequence length, ...)

    # v_t - V(s_t) = ρ_t δ_t + γ λ c_t (v_{t+1} - V(s_{t+1}))
    correction = rho * (rwd + gamma * bootstrap_val - value)
    for t in range(T - 2, -1, -1):
        correction[:, t] += (1.0 - cut[:, t]) * gamma * lmbda * c[:, t] * correction[:, t + 1]

    return value + correction


# ------------------------------------------------------------------------------
# -------------------------------- ALGORITHMS ----------------------------------
# ------------------------------------------------------------------------------

class Algorithm:
    """
    Update rule of the actor and the critic from sequences sampled from the
    replay memory. The methods named by `update_critic` and `update_actor`
    update the critic and the actor, and the other keyword arguments are stored
    as attributes that parametrize them.

    Available critic updates: double_dqn_critic, vtrace_critic, retrace_critic.
    Each trains the critic toward its targets with trace factor `lmbda_critic`.
    Available actor updates: clip_actor (as in PPO), expected_actor (as in SAC
    with discrete actions), reparam_actor (as in SAC with continuous actions).
    If None, no update is performed.

    With `lmbda_actor` set, vtrace_critic and retrace_critic also store in the
    batch the advantages `adv` of the executed actions: the V-trace or Retrace
    target with trace factor `lmbda_actor` minus the baseline, computed from the
    critic before its step, since the actor step follows the critic step. With
    `lmbda_actor` None, they skip them. `lmbda_critic` and `lmbda_actor` are the
    trace factors of two different estimates: the target the critic is trained
    toward, and the advantage of the executed action. Only clip_actor reads
    the advantages, so it needs `lmbda_actor`: it takes a score-function step
    on the executed actions, weighted by their advantages and importance
    ratios. expected_actor and reparam_actor do not read them: they improve π
    against the critic, maximizing E_{a∼π}[Q(s, a) - α · log π(a|s)] at every
    state of the batch with the actions of π (all the actions, or actions drawn
    by reparameterization), so the executed actions and their returns reach
    them only through the critic, and they need no importance ratios. With
    `normalize_advantages`, every actor update normalizes the advantages of the
    actions it uses: clip_actor and expected_actor with `normalize_adv`, and
    reparam_actor by scaling its loss (see each method).

    The updates use the actor through `log_prob(obs, act)`, the
    log-probabilities of given actions, or of all actions if `act` is None;
    `expectation(obs, fn, rng_generator)`, the expectation
    E_π[fn(a, log π(a|s))] of a function fn of the actions and their
    log-probabilities, computed by the distribution of the actor with the
    generator of the actions it draws; `entropy(obs, rng_generator)` and
    `entropy_scale`; and `stats(obs)`. The entropy terms are
    α · log π(a|s) / `entropy_scale`. double_dqn_critic and expected_actor read
    the values or log-probabilities of all actions, which only distributions
    over discrete actions have. reparam_actor, and clip_actor with
    vtrace_critic, `alpha` > 0 and continuous actions, need a distribution with
    reparameterized sampling (see NetworkActor.reparam_update and
    NetworkActor.update).

    `UPDATE_KEYS` lists the keyword arguments that each update reads. The
    initialization raises a ValueError if a keyword argument that neither of
    the two updates reads is set, i.e., it is neither None nor False. A
    parameter of a feature that is switched off, such as `clip_eps` with
    `ratio_clip` False, raises no error.

    The initialization also raises a ValueError if clip_actor is used without
    `lmbda_actor` or with double_dqn_critic, which computes no advantages; if
    expected_actor is used with vtrace_critic, whose V-critic has no values of
    the actions, or with continuous actions; and if reparam_actor is used
    without retrace_critic or with discrete actions.
    """

    # Keyword arguments read by every actor update, and by the PPO clip
    ACTOR_KEYS = {"critic_warm_up", "alpha", "target_entropy", "alpha_lrate", "normalize_advantages"}
    CLIP_KEYS = {"ratio_clip", "clip_eps", "dual_clip"}

    # Keyword arguments read by each update
    UPDATE_KEYS = {
        None: set(),
        "double_dqn_critic": set(),
        "vtrace_critic": {"rho_max", "c_max"},
        "retrace_critic": {"c_max", "alpha"},
        "clip_actor": ACTOR_KEYS | CLIP_KEYS | {"lmbda_actor", "rho_max"},
        "expected_actor": ACTOR_KEYS | CLIP_KEYS,
        "reparam_actor": ACTOR_KEYS,
    }

    def __init__(
        self,
        actor: Actor,
        critic: Critic,
        gamma: float,
        lmbda_critic: float,
        clip_reward: bool,
        normalize_observation: bool,
        batch_size: int,
        sequence_length: int,
        update_critic: str,
        update_actor: str,
        **kwargs,
    ):
        """
        Args:
            actor (Actor): the actor,
            critic (Critic): the critic,
            gamma (float): discount factor,
            lmbda_critic (float): trace factor of the targets of the critic,
            clip_reward (bool): if True, rewards are clipped in [-1, 1],
            normalize_observation (bool): if True, observations are normalized
                using their running mean and standard deviation,
            batch_size (int): number of sequences per update,
            sequence_length (int): length of the sequences,
            update_critic (str): name of the method that updates the critic,
            update_actor (str): name of the method that updates the actor. If
                None, the actor is not updated,
            **kwargs: parameters of the update methods, stored as attributes. A
                parameter that is set and that neither update reads raises a
                ValueError (see the class),
        """

        self.actor = actor
        self.critic = critic
        self.gamma = gamma
        self.lmbda_critic = lmbda_critic
        self.clip_reward = clip_reward
        self.normalize_observation = normalize_observation
        self.running_obs = RunningStandardization(critic.obs_shape)
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        # Store algorithm-specific parameters passed as dictionary, e.g., PPO clip threshold ϵ
        for k, v in kwargs.items():
            setattr(self, k, v)
        read = {"id"} | self.UPDATE_KEYS[update_critic] | self.UPDATE_KEYS[update_actor]
        unread = [
            f"{k}={v}"
            for k, v in kwargs.items()
            if k not in read and v is not None and v is not False
        ]
        if unread:
            raise ValueError(
                f"update_critic={update_critic} and update_actor={update_actor} do not read {', '.join(unread)}: "
                "remove them, or set them to null or False"
            )
        if update_actor is not None and self.target_entropy is not None:
            assert self.alpha > 0.0, "target_entropy requires alpha > 0"
        continuous = critic.n_actions is None
        if update_actor == "clip_actor" and (update_critic == "double_dqn_critic" or self.lmbda_actor is None):
            raise ValueError("update_actor=clip_actor needs lmbda_actor and a critic update other than double_dqn_critic")
        if update_actor == "expected_actor" and (update_critic == "vtrace_critic" or continuous):
            raise ValueError("update_actor=expected_actor needs a Q-critic (not vtrace_critic) and discrete actions")
        if update_actor == "reparam_actor" and (update_critic != "retrace_critic" or not continuous):
            raise ValueError("update_actor=reparam_actor needs update_critic=retrace_critic and continuous actions")
        self._update_critic = getattr(self, update_critic)
        self._update_actor = None if update_actor is None else getattr(self, update_actor)

    def rng_generator(self, seed=None):
        return np.random.default_rng(seed=seed)

    def normalize_obs(self, obs):
        """
        Return the observations normalized by their running mean and standard
        deviation, or unchanged without normalization.
        """

        if self.normalize_observation:
            return self.running_obs.normalize(obs)
        return obs

    def normalize_adv(self, adv, prob=None):
        """
        Return the advantages normalized with `normalize_advantages`, or
        unchanged without it. Without `prob`, they are normalized to
        (A - mean(A)) / (std(A) + 1e-8). With `prob`, the probabilities of
        their actions under the policy, of the same shape with the actions on
        the last axis, they are divided by sqrt(mean_s Σ_a π(a|s) · A(s, a)²)
        + 1e-8, their root mean square under the policy, and not centered.
        """

        if not self.normalize_advantages:
            return adv
        if prob is None:
            return (adv - adv.mean()) / (adv.std() + 1e-8)
        return adv / (np.sqrt((prob * adv**2).sum(-1).mean()) + 1e-8)

    def ratio_clipped(self, adv, log_ratio):
        """
        Return True where the PPO clip is active, for actions with advantages A
        = `adv` and log-ratios log(r) = `log_ratio`, r = π / π_prox.

        PPO clip (Schulman et al., 2017): the gradient of
        min(r · A, clip(r, 1 - ε, 1 + ε) · A) is zero where r > 1 + ε with A > 0,
        or r < 1 - ε with A < 0.
        Dual clip (Ye et al., 2020), with `dual_clip` c: with A < 0 the objective
        is bounded below by c · A, so the gradient is zero where r > c.
        """

        clipped = np.logical_or(
            np.logical_and(adv > 0.0, log_ratio > np.log1p(self.clip_eps)),
            np.logical_and(adv < 0.0, log_ratio < np.log1p(-self.clip_eps)),
        )
        if self.dual_clip is not None:
            clipped = np.logical_or(
                clipped,
                np.logical_and(adv < 0.0, log_ratio > np.log(self.dual_clip)),
            )
        return clipped

    def state_value(self, obs, rng_generator):
        """
        Return the value of the online critic at the single normalized
        observation `obs` under the online actor: V(s) with vtrace_critic, and
        E_π[Q(s, a)] with a Q-critic, computed by `actor.expectation` with the
        generator `rng_generator`. The value has no entropy term at `obs`. A
        soft Q-critic (retrace_critic with `alpha` > 0) includes in Q(s, a)
        the entropy bonuses of the later states, while a V-critic trained by
        vtrace_critic and a Q-critic trained by double_dqn_critic include none.
        """

        obs = np.asarray(obs)[None]
        if self._update_critic == self.vtrace_critic:
            return float(np.asarray(self.critic(obs)).reshape(-1)[0])
        value = self.actor.expectation(obs, lambda act, log_p: self.critic(obs, act), rng_generator)
        return float(np.asarray(value).reshape(-1)[0])

    def post_step(self, obs, **kwargs):
        """
        Update the running mean and standard deviation of the observations.
        """

        self.running_obs.update(obs)

    def _sample(self, replay_memory, rng_generator):
        """
        Return a batch of sequences, with the observations normalized and the
        rewards clipped if enabled. `weights` holds the prioritized-replay
        weight of every transition, 1 without prioritized replay. The batch
        also holds the log-probabilities `log_prob_act` of the executed actions
        under the actor, and their log-ratios `log_ratio` = log(π / μ) and
        ratios `ratio` = π / μ to the behaviour policy μ.
        """

        batch = replay_memory.get(
            batch_size=self.batch_size,
            sequence_length=self.sequence_length,
            rng_generator=rng_generator,
            priority_key="td_err",
        )
        batch["obs"] = self.normalize_obs(batch["obs"])
        batch["next_obs"] = self.normalize_obs(batch["next_obs"])
        if self.clip_reward:
            batch["rwd"] = np.clip(batch["rwd"], -1.0, 1.0)
        batch["weights"] = np.broadcast_to(batch.get("weights", 1.0), batch["rwd"].shape)
        batch["log_prob_act"] = self.actor.log_prob(batch["obs"], batch["act"])
        batch["log_ratio"] = batch["log_prob_act"] - batch["log_prob"]
        batch["ratio"] = np.exp(batch["log_ratio"])
        return batch

    @staticmethod
    def _flatten(batch, *keys):
        """
        Return the arrays `keys` of the batch with one entry per transition,
        i.e., with the batch and the sequence dimensions merged.
        """

        return [batch[k].reshape(-1, *batch[k].shape[2:]) for k in keys]

    def _add_entropy_samples(self, obs, act, ratio, adv, weights, state_weights):
        """
        Return the samples of a step on a discrete actor, one per state in
        `obs`, followed by the samples of the entropy gradient: one sample per
        action with ratio π(a|s), advantage
        -α · (log π(a|s) - Σ_a π(a|s) · log π(a|s)) / `actor.entropy_scale`, and
        the weight of its state in `state_weights`. All weights are scaled by
        the ratio of the total number of samples to the number of states, so
        that the mean loss sums the policy gradient and the entropy gradient of
        each state.
        """

        log_probs = self.actor.log_prob(obs, None)
        prob = np.exp(log_probs)
        n, n_actions = log_probs.shape
        state_entropy = -(prob * log_probs).sum(-1, keepdims=True)
        ent_adv = -self.alpha / self.actor.entropy_scale * (log_probs + state_entropy)
        total = n + n * n_actions
        return (
            np.concatenate([obs, np.repeat(obs, n_actions, axis=0)]),
            np.concatenate([act, np.tile(np.arange(n_actions), n)]),
            np.concatenate([ratio, prob.reshape(-1)]),
            np.concatenate([adv, ent_adv.reshape(-1)]),
            np.concatenate([weights, np.repeat(state_weights, n_actions)]) * total / n,
        )

    def update(self, replay_memory, rng_generator=None, **kwargs):
        """
        Update the critic, then the actor if it has an update method and the
        critic has more than `critic_warm_up` updates, and return a dictionary
        of statistics. Before the step on the actor, the statistics include
        the statistics of the distribution of the actor at the states of the
        batch (see `actor.stats`).

        The entropy bonus is α times the entropy of the actor (see
        `actor.entropy`), whose term is -α · log π / `actor.entropy_scale`. The
        Retrace advantages, the advantages of `expected_actor` and the loss of
        `reparam_actor` contain this term, and with the V-trace critic
        `clip_actor` adds its gradient to the step. With `target_entropy`, an
        entropy per action dimension, α then takes one step of dual gradient
        descent on log α toward `target_entropy` times the number of action
        dimensions (the product of the shape of the action space), with the mean
        entropy of the actor after its step over the states of the batch, logged
        as `entropy_post`, and step size `alpha_lrate`, and is capped at
        ALPHA_MAX.
        """

        if rng_generator is None:
            rng_generator = self.rng_generator()

        batch = self._sample(replay_memory, rng_generator)

        stats = self._update_critic(batch, replay_memory, rng_generator)
        if self._update_actor is not None and self.critic.n_updates > self.critic_warm_up:
            stats |= self.actor.stats(batch["obs"])
            stats |= self._update_actor(batch, rng_generator)
            if self.target_entropy is not None:
                entropy = self.actor.entropy(batch["obs"], rng_generator).mean()
                target = self.target_entropy * np.prod(self.critic.act_space.shape)
                stats["entropy_post"] = entropy
                log_alpha = np.log(self.alpha) - self.alpha_lrate * (entropy - target)
                self.alpha = float(np.exp(min(log_alpha, np.log(ALPHA_MAX))))
            stats["alpha"] = self.alpha

        return stats

    # --------------------------------------------------------------------------
    # Critic updates. Each takes the batch, the replay memory and the random
    # generator, updates the priorities of the batch in the replay memory, and
    # returns the statistics.
    # --------------------------------------------------------------------------

    def double_dqn_critic(self, batch, replay_memory, rng_generator):
        """
        Take one step on a Q critic toward the double DQN TD(λ) targets with
        Watkins traces.
        """

        act = batch["act"]
        next_obs = batch["next_obs"]
        trace_cut_frac = np.nan

        def target(critic):
            nonlocal trace_cut_frac

            # The main network selects the next action and the target network evaluates it
            q_next = critic(next_obs)
            next_a_max = random_argmax(q_next, rng_generator=rng_generator, axis=-1)
            target_q_next = np.take_along_axis(
                critic(next_obs, target=True),
                next_a_max[..., None],
                axis=-1,
            ).squeeze(-1)

            is_next_act_greedy = None
            if self.lmbda_critic > 0.0 and self.sequence_length > 1:
                # Use the main Q, not the target Q
                is_next_act_greedy = is_act_greedy(q_next[:, :-1], act[:, 1:], axis=-1)
                trace_cut_frac = (1.0 - is_next_act_greedy).mean()

            return td_target(
                batch["rwd"],
                batch["term"],
                batch["trunc"],
                is_next_act_greedy,
                target_q_next,
                self.gamma,
                self.lmbda_critic,
            )

        stats = self.critic.update(
            batch["obs"],
            target,
            act=act,
            weights=batch["weights"],
            rng_generator=rng_generator,
        )

        # Update priorities in PER (no-op if no PER)
        replay_memory.post_sampling(
            batch["idx"],
            stats["value_loss"],
            batch["priority_key"],
        )

        return stats | {"trace_cut_frac": trace_cut_frac}

    def vtrace_critic(self, batch, replay_memory, rng_generator):
        """
        Store in the batch the V-trace advantages `adv` with trace factor
        `lmbda_actor` of a V-critic if `lmbda_actor` is not None, then take one
        step on the critic toward the V-trace targets (Espeholt et al., 2018)
        with trace factor `lmbda_critic` of its target network. The importance
        ratios π / μ of the targets are truncated at `rho_max` for the TD errors
        and at `c_max` for the traces, and are 1 (no importance sampling) where
        `rho_max` or `c_max` is None.

        The trace factor of the advantages trades the variance of the policy
        gradient against the bias from the errors of the critic: with λ = 0 the
        advantage is the TD error of the critic, and with λ = 1 it is the
        sampled return minus the baseline.

        The statistics include the batch mean of V‾(s) - V(s)
        `baseline_shift`, where V‾ is the target network and V the online
        critic that serves as the baseline of the advantages, and, with the
        advantages, their batch mean `adv_mean` and their self-normalized
        importance-weighted mean Σ_i r_i · A_i / Σ_i r_i `adv_mean_pi`, with
        r_i = π(a_i|s_i) / μ(a_i|s_i).
        The weights r_i are computed as exp(log r_i - max_j log r_j), which
        gives the same mean without overflow.
        """

        obs = batch["obs"]
        rho = None if self.rho_max is None else np.minimum(self.rho_max, batch["ratio"])
        c = None if self.c_max is None else np.minimum(self.c_max, batch["ratio"])
        value = self.critic(obs, target=True).squeeze(-1)
        next_value = self.critic(batch["next_obs"], target=True).squeeze(-1)

        # The target network of each critic is fixed during the update, so its
        # values of the states are computed once per critic.
        values = {id(self.critic): (value, next_value)}

        def target(critic, lmbda):
            if id(critic) not in values:
                values[id(critic)] = (
                    critic(obs, target=True).squeeze(-1),
                    critic(batch["next_obs"], target=True).squeeze(-1),
                )
            return vtrace_target(
                batch["rwd"],
                batch["term"],
                batch["trunc"],
                *values[id(critic)],
                self.gamma,
                lmbda,
                rho,
                c,
            )

        baseline = self.critic(obs).squeeze(-1)
        stats = {"baseline_shift": (value - baseline).mean()}

        if self.lmbda_actor is not None:
            # The advantage estimates Q(s_t, a_t) under π as r_t + γ v_{t+1}, where the
            # V-trace target v_{t+1} is the off-policy corrected value of s_{t+1}:
            #     A_t = r_t + γ (V_targ(s_{t+1}) + λ (v_{t+1} - V_targ(s_{t+1}))) - V(s_t)
            # V_targ is the target network and V the online critic. The ratio of a_t
            # weights the policy gradient instead.
            adv_target = target(self.critic, self.lmbda_actor)
            cut = np.logical_or(batch["term"], batch["trunc"])
            next_correction = np.zeros_like(adv_target)
            next_correction[:, :-1] = (1.0 - cut[:, :-1]) * (adv_target[:, 1:] - value[:, 1:])
            bootstrap_val = next_value * (1.0 - batch["term"])
            batch["adv"] = (
                batch["rwd"]
                + self.gamma * (bootstrap_val + self.lmbda_actor * next_correction)
                - baseline
            )
            is_weights = np.exp(batch["log_ratio"] - batch["log_ratio"].max())
            stats |= {
                "adv_mean": batch["adv"].mean(),
                "adv_mean_pi": (is_weights * batch["adv"]).sum() / is_weights.sum(),
            }

        targets = target(self.critic, self.lmbda_critic)

        # Update priorities in PER (no-op if no PER).
        replay_memory.post_sampling(batch["idx"], np.abs(targets - value), batch["priority_key"])
        stats["explained_var"] = 1.0 - np.var(targets - value) / (np.var(targets) + 1e-8)

        stats |= self.critic.update(
            obs,
            partial(target, lmbda=self.lmbda_critic),
            weights=batch["weights"],
            rng_generator=rng_generator,
        )
        value_post = self.critic(obs).squeeze(-1)
        stats["explained_var_post"] = 1.0 - np.var(targets - value_post) / (np.var(targets) + 1e-8)

        return stats

    def retrace_critic(self, batch, replay_memory, rng_generator):
        """
        Store in the batch the advantages `adv` of a Q-critic if `lmbda_actor`
        is not None, then take one step on the critic toward the soft Retrace
        targets (Munos et al., 2016) with trace factor `lmbda_critic` and the
        entropy bonus α · H(π(·|s)) (see `update`). The importance ratios π / μ
        of the traces are truncated at `c_max`, and are 1 (no importance
        sampling) with `c_max` None. The advantage of an executed action
        a is G(s, a) - α' · log π(a|s) - E_π[Q_α(s, a')], with
        α' = α / `actor.entropy_scale` and Q_α(s, a) = Q(s, a) - α' · log π(a|s),
        where G(s, a) is the Retrace target with trace factor `lmbda_actor`. The
        expectations over the actions of π are computed by
        `actor.expectation`. The statistics include the explained
        variance `explained_var` of the Retrace targets with trace factor
        `lmbda_critic` by the target network Q‾(s, a) of the executed actions
        before the step.
        """

        act = batch["act"]
        c = None if self.c_max is None else np.minimum(self.c_max, batch["ratio"][:, 1:])
        alpha = self.alpha / self.actor.entropy_scale

        # The target network of each critic is fixed during the update, so its
        # values of the next states are computed once per critic.
        next_values = {}

        def target(critic, lmbda):
            # Within a sequence, s_{t+1} is obs[:, t + 1] wherever the trace is not cut.
            if id(critic) not in next_values:
                next_values[id(critic)] = (
                    critic(batch["next_obs"][:, :-1], act[:, 1:], target=True),
                    self.actor.expectation(
                        batch["next_obs"],
                        lambda next_act, log_p: critic(batch["next_obs"], next_act, target=True) - alpha * log_p,
                        rng_generator,
                    ),
                )
            next_q_act, next_value = next_values[id(critic)]
            return retrace_target(
                batch["rwd"],
                batch["term"],
                batch["trunc"],
                next_value,
                next_q_act,
                c,
                self.gamma,
                lmbda,
            )

        if self.lmbda_actor is not None:
            baseline = self.actor.expectation(
                batch["obs"],
                lambda exp_act, log_p: self.critic(batch["obs"], exp_act) - alpha * log_p,
                rng_generator,
            )
            batch["adv"] = target(self.critic, self.lmbda_actor) - alpha * batch["log_prob_act"] - baseline

        targets = target(self.critic, self.lmbda_critic)
        q_act = self.critic(batch["obs"], act, target=True)
        explained_var = 1.0 - np.var(targets - q_act) / (np.var(targets) + 1e-8)

        stats = self.critic.update(
            batch["obs"],
            partial(target, lmbda=self.lmbda_critic),
            act=act,
            weights=batch["weights"],
            rng_generator=rng_generator,
        )

        # Update priorities in PER (no-op if no PER)
        replay_memory.post_sampling(batch["idx"], stats["value_loss"], batch["priority_key"])

        return stats | {"explained_var": explained_var}

    # --------------------------------------------------------------------------
    # Actor updates. Each takes the batch and the random generator, takes one
    # step on the actor, and returns the statistics.
    # --------------------------------------------------------------------------

    def clip_actor(self, batch, rng_generator):
        """
        Take one step on the actor with the decoupled PPO gradient of the
        advantages `adv` of the batch: the ratios of the samples are the ratios
        π / π_prox of the executed actions, and their weights are the
        prioritized-replay weights times min(ρ‾, π_prox / μ). Weights are zero
        where the clip is active, and ratios are zero there and where A = 0. The
        clip is evaluated on log-ratios. The advantages are stored by
        vtrace_critic or retrace_critic when `lmbda_actor` is set (see the
        class).

        Decoupled PPO (Hilton et al., 2022) separates the behaviour policy μ,
        used for importance sampling, from the proximal policy π_prox, used for
        the clip:

            min(ρ‾, π_prox / μ) · min(r · A, clip(r, 1 - ε, 1 + ε) · A),   r = π / π_prox

        The proximal policy is the target network of the actor; with a Polyak
        coefficient below 1 it is an exponential moving average of the weights of
        the actor (PPO-EWMA). The truncation at ρ‾ = `rho_max` follows V-trace
        (Espeholt et al., 2018). With `rho_max` None there is no importance
        sampling: the factor min(ρ‾, π_prox / μ) is 1. Without `ratio_clip`, the
        proximal policy is π itself: every ratio r is 1, and the step follows
        the V-trace policy gradient, with the advantages weighted by
        min(ρ‾, π / μ).

        The advantages are first passed through `normalize_adv`, and the clip,
        the samples and the statistics use its output.

        The Retrace advantages contain the entropy bonus. With the V-trace
        critic and `alpha` > 0, the step also includes the gradient of the
        entropy of every state, weighted by its prioritized-replay weight: with
        discrete actions, from one more sample per action (see
        `_add_entropy_samples`), and with continuous actions, from the loss term
        α · log π(a|s) with a drawn from π by reparameterization, as in
        `reparam_actor` (see NetworkActor.update).
        """

        obs, act, adv, log_pi_act, log_mu, state_weights = self._flatten(
            batch,
            "obs",
            "act",
            "adv",
            "log_prob_act",
            "log_prob",
            "weights",
        )
        adv = self.normalize_adv(adv)

        # Log-ratio log(π / π_prox) of the executed actions, with the target
        # network of the actor as the proximal policy (Hilton et al., 2022), or
        # π itself without the clip. The clip compares log-ratios.
        log_pi_prox_act = log_pi_act
        if self.ratio_clip:
            log_pi_prox_act = self.actor.log_prob(obs, act, target=True)
        log_ratio = log_pi_act - log_pi_prox_act
        clipped = np.zeros_like(adv, dtype=bool)
        if self.ratio_clip:
            clipped = self.ratio_clipped(adv, log_ratio)

        # Off-policy correction of the decoupled objective (Hilton et al., 2022):
        # π_prox / μ truncated at ρ‾ as in V-trace, computed from log-probabilities,
        # or 1 without importance sampling. Clipped transitions get weight zero,
        # and they and the transitions with A = 0 get ratio zero.
        beta = 1.0
        if self.rho_max is not None:
            beta = np.exp(np.minimum(np.log(self.rho_max), log_pi_prox_act - log_mu))
        weights = np.where(clipped, 0.0, state_weights * beta)
        kept = np.logical_not(np.logical_or(clipped, adv == 0.0))
        prox_ratio_act = np.exp(np.where(kept, log_ratio, -np.inf))
        stats = {
            "clip_frac": clipped.mean(),
            "adv_pos_frac": (adv > 0.0).mean(),
            "adv_abs_mean": np.abs(adv).mean(),
        }

        samples = (obs, act, prox_ratio_act, adv, weights)
        loss_fn = None
        if self.alpha > 0.0 and self._update_critic == self.vtrace_critic:
            if self.critic.n_actions is None:
                def loss_fn(act, log_p):
                    return self.alpha * log_p
            else:
                samples = self._add_entropy_samples(*samples, state_weights)

        return stats | self.actor.update(
            *samples,
            loss_fn=loss_fn,
            loss_fn_weights=state_weights,
            rng_generator=rng_generator,
        )

    def expected_actor(self, batch, rng_generator):
        """
        Take one step on the actor with the expected policy gradient
        Σ_a π(a|s) · A(s, a), with the soft advantages
        Q_α(s, a) - Σ_a π(a|s) · Q_α(s, a),
        Q_α(s, a) = Q(s, a) - α · log π(a|s) / `actor.entropy_scale`, of all
        actions of a Q critic: one sample per action, with ratio
        n_actions · π(a|s) and the prioritized-replay weight of its state.
        Discrete actions only. The advantages come from the critic for all the
        actions, so the advantages `adv` of the batch are not read (see the
        class). They are passed through `normalize_adv` with their
        probabilities under π: their π-weighted mean is already zero at every
        state, so they are only divided by their root mean square under π.

        With `ratio_clip`, the gradient is that of the PPO objective in
        expectation over the actions of the proximal policy π_prox, the target
        network of the actor (see clip_actor):

            Σ_a π_prox(a|s) · min(r_a · A, clip(r_a, 1 - ε, 1 + ε) · A),   r_a = π(a|s) / π_prox(a|s)

        Weights are zero where the clip is active. The clip uses the output of
        `normalize_adv`. The statistics include the fraction of the samples that
        the clip sets to zero.
        """

        obs, weights = self._flatten(batch, "obs", "weights")
        log_probs = self.actor.log_prob(obs, None)
        prob = np.exp(log_probs)
        n, n_actions = log_probs.shape
        q = self.critic(obs) - self.alpha * log_probs / self.actor.entropy_scale
        adv = self.normalize_adv(q - (prob * q).sum(-1, keepdims=True), prob=prob)
        clipped = np.zeros_like(adv, dtype=bool)
        if self.ratio_clip:
            clipped = self.ratio_clipped(adv, log_probs - self.actor.log_prob(obs, None, target=True))

        return {"clip_frac": clipped.mean()} | self.actor.update(
            np.repeat(obs, n_actions, axis=0),
            np.tile(np.arange(n_actions), n),
            n_actions * prob.reshape(-1),
            adv.reshape(-1),
            np.where(clipped, 0.0, weights[:, None]).reshape(-1),
        )

    def reparam_actor(self, batch, rng_generator):
        """
        Take one step on a continuous actor with the reparameterized loss
        mean(w · (α · log π(a|s) - Q(s, a))) over the states of the batch, with a
        drawn from π as a differentiable function of the parameters of the
        actor (`actor.reparam_update`), Q the values of the online critic,
        differentiable in a (called with `with_gradient`), log π the
        log-density, and w the prioritized-replay weights. The actions are
        drawn from π, so the advantages `adv` of the batch are not read (see
        the class).

        With `normalize_advantages`, the loss is divided by std(A) + 1e-8, the
        standard deviation over the batch of the soft advantages
        A(s, a) = Q(s, a) - α · log π(a|s) - E_π[Q(s, a') - α · log π(a'|s)] of
        the drawn actions, with the expectation computed by
        `actor.expectation`. The gradient of the loss is minus that of the
        advantages normalized as in `normalize_adv`, with the expectation, the
        mean and the standard deviation held constant.
        """

        obs, weights = self._flatten(batch, "obs", "weights")
        if self.normalize_advantages:
            baseline = self.actor.expectation(
                obs,
                lambda exp_act, log_p: self.critic(obs, exp_act) - self.alpha * log_p,
                rng_generator,
            )

        def loss_fn(act, log_p):
            loss = self.alpha * log_p - self.critic(obs, act, with_gradient=True)
            if self.normalize_advantages:
                adv = -loss.detach().cpu().numpy() - baseline
                loss = loss / float(adv.std() + 1e-8)
            return loss

        return self.actor.reparam_update(obs, loss_fn, rng_generator, weights)
