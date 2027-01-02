import numpy as np
from abc import ABC, abstractmethod
from functools import partial
from omegaconf import DictConfig
import torch
from torch import nn

import src.parameter
import src.utils.torch_nn
from src.utils.torch_nn import (
    FlattenBatch,
    LinearN,
    Aggregation,
    get_torch_device,
    xavier_init,
    sparse_init,
    almost_zero_init,
)


def get_layer(name):
    if name is None or name == "None":
        return nn.Identity
    if hasattr(src.utils.torch_nn, name):
        return getattr(src.utils.torch_nn, name)
    elif hasattr(nn, name):
        return getattr(nn, name)
    else:
        raise ValueError(f"unknown layer: {name}")


class FunctionApproximator(ABC):
    @abstractmethod
    def __init__(self, **kwargs):
        pass

    @abstractmethod
    def __call__(self, **kwargs):
        pass

    @abstractmethod
    def update(self, **kwargs):
        pass

    @abstractmethod
    def reset(self, seed=None):
        pass

    @abstractmethod
    def copy_from(self):
        pass


class Table(FunctionApproximator):
    """
    Multi-dimensional np.array for discrete inputs.
    When called, it expects inputs (such as states and actions) passed as either
    integers, list of integers, or np.array.
    For example, the following code initializes a Q-function for an MDP with
    9 states and 4 actions, and then asks for the value of three state-action pairs.

        >>> q_fun = Table(9, 4)
        >>> q_fun.shape
        (9, 4)
        >>> state = np.array([0, 1, 2])
        >>> value = q_fun(state)
        >>> value.shape
        (3, 4)
        >>> action = np.array([2, 3, 0])
        >>> value = q_fun(state, action)
        >>> value.shape
        (3,)

    This class also works with multi-dimensional states and actions. In the
    following example, both the state and the action are 2-dimensional, with 9x2
    and 4x2 states and actions, respectively.

        >>> q_fun = Table(9, 2, 4, 2)
        >>> q_fun.shape
        (9, 2, 4, 2)
        >>> state_env = np.array([3, 1, 2])
        >>> state_ext = np.array([0, 1, 0])
        >>> action_env = np.array([2, 3, 0])
        >>> action_ext = np.array([1, 0, 0])
        >>> value = q_fun(state_env, state_ext, action_env, action_ext)
        >>> value.shape
        (3,)
    """

    def __init__(
        self,
        *shape,
        init_value_min: float = 0.0,
        init_value_max: float = 0.0,
        map_shape: tuple = None,
        seed: int = None,
        **kwargs,
    ):
        """
        Args:
            shape (int...): a sequence of integers defining the shape of the table,
            init_value_min (float): the initial table is filled according to a
                uniform distribution in [init_value_min, init_value_max],
            init_value_max (float): see above,
            map_shape (tuple): optional 2D (or n-D) obs-side layout used only
                as a display hint (e.g. gridworld `(H, W)` for reshaping a
                flat `(n_obs,)` count into a heatmap). Not used by the table
                itself. None means no layout hint,
            seed (int): seed to initialize the table for reproducibility,
        """

        self.shape = shape
        self._map_shape = tuple(map_shape) if map_shape is not None else None
        assert init_value_min <= init_value_max, "invalid initialization"
        self._init_value_min = init_value_min
        self._init_value_max = init_value_max
        self.reset(seed=seed)

    def __call__(self, *args):
        if not args:
            return self._table.copy()
        not_none_args = [arg for arg in args if arg is not None]
        if len(not_none_args) == 0:
            return self._table.copy()
        return self._table[tuple(np.stack(not_none_args).astype(int))].copy()

    def update(self, *args, target=None, **kwargs):
        self._table[tuple(np.stack(args).astype(int))] = target

    def reset(self, seed=None):
        self._table = np.random.default_rng(seed=seed).uniform(
            self._init_value_min,
            self._init_value_max,
            self.shape,
        )

    def copy_from(self, source):
        self._table = source._table.copy()

    def randomize(self, rng_generator, std: float = 1.0):
        self._table += rng_generator.normal(size=self._table.shape) * std

    def rng_generator(self, seed=None):
        return np.random.default_rng(seed=seed)


class CountTable(Table):
    """
    The table counts input occurrences.
    Accepts one or many observations; duplicate indices increment correctly.
    """

    def update(self, *args, **kwargs):
        np.add.at(self._table, tuple(np.stack(args).astype(int)), 1)

    def reset(self, seed=None):
        self._table = np.zeros(self.shape, dtype=np.int32)


class RunningMeanTable(Table):
    """
    The table stores the running mean of an observed variable (such as the reward).
    It expects to receive one new observation at a time.
    """

    def __init__(self, *shape, **kwargs):
        Table.__init__(self, *shape, **kwargs)
        self._count = np.zeros(self.shape)

    def update(self, *args, target=None, **kwargs):
        input = tuple(np.stack(args))
        self._count[input] += 1
        n = self._count[input]
        old_mean = self._table[input]
        new_mean = old_mean * (n - 1) / n + target / n
        self._table[input] = new_mean

    def reset(self, seed=None):
        Table.reset(self, seed=seed)
        self._count.fill(0.0)

    def copy_from(self, source):
        Table.copy_from(self, source)
        self._count = source._count.copy()


class MSETable(Table):
    """
    It is updated using the MSE between the current table value (such as a Q-value)
    and a target (such as the TD target).
    """

    def update(self, *args, target=None, weights=1.0, **kwargs):
        """
        If there is more than one sample for the same input pair, the
        gradient is averaged. For example,

            >>> state = np.array([0, 0, 0])
            >>> action = np.array([2, 1, 2])
            >>> target = np.array([0.5, 0.2, 1.0])

        There are two samples for the state-action pair (0, 2), with targets
        0.5 and 1.0, respectively. The Q-value corresponding to this pair will
        be updated using the average of the gradient of those two samples.
        """

        input = np.stack(args).astype(int)
        prediction = self._table[tuple(input)]
        loss = 0.5 * (target - prediction) ** 2
        gradient = target - prediction
        gradient *= weights

        # accumulate gradients per unique key
        unique_input, inv = np.unique(input, axis=1, return_inverse=True)
        m = unique_input.shape[1]
        acc = np.zeros((m,) + gradient.shape[1:], dtype=gradient.dtype)
        np.add.at(acc, inv, gradient)

        counts = np.bincount(inv, minlength=m).astype(acc.dtype)
        counts = counts.reshape((m,) + (1,) * (acc.ndim - 1))
        avg_gradient = acc / counts
        self._table[tuple(unique_input)] += avg_gradient

        return loss, np.linalg.norm(gradient), prediction


# ------------------------------------------------------------------------------
# --------------------------------- ENCODERS -----------------------------------
# ------------------------------------------------------------------------------

class ConvEncoder(nn.Module):
    """Stacks Conv2d + GroupNorm + NonLinear blocks as encoder for image observations.
    Expects state_shape = (C, H, W). Layer geometry is fully
    specified by parallel lists in yaml; `conv_paddings` defaults to zeros,
    `conv_groups` defaults to max(1, channels // 8) per layer, and setting
    `adaptive_pool: True` inserts an AdaptiveAvgPool2d((1, 1)) before Flatten
    (useful for small spatial inputs)."""

    def __init__(
        self,
        state_shape,
        conv_channels,
        conv_kernels,
        conv_strides,
        conv_paddings = None,
        conv_groups = None,
        adaptive_pool = False,
        nonlinearity = "ReLU",
        bias = False,
        **kwargs,
    ):
        super().__init__()
        self.state_shape = state_shape
        self.conv_channels = list(conv_channels)
        self.conv_kernels = list(conv_kernels)
        self.conv_strides = list(conv_strides)
        self.conv_paddings = list(conv_paddings) if conv_paddings is not None else [0] * len(conv_channels)
        self.conv_groups = (
            list(conv_groups) if conv_groups is not None
            else [max(1, c // 8) for c in self.conv_channels]
        )
        self.adaptive_pool = adaptive_pool
        self.nonlinearity = get_layer(nonlinearity)

        layers = [FlattenBatch(self.state_shape)]
        in_ch = self.state_shape[-3]
        for out_ch, ks, st, pad, gr in zip(
            self.conv_channels, self.conv_kernels, self.conv_strides,
            self.conv_paddings, self.conv_groups,
        ):
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=ks, stride=st, padding=pad, bias=bias).apply(almost_zero_init),
                nn.GroupNorm(num_groups=gr, num_channels=out_ch),
                self.nonlinearity(),
            ]
            in_ch = out_ch
        if self.adaptive_pool:
            layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        layers.append(nn.Flatten())
        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.encoder(x)


class RawGridEncoder(nn.Module):
    """Flatten → Gaussian or Fuzzy Tiling."""

    def __init__(self, state_shape, grid_id, **kwargs):
        super().__init__()
        self.encoder = nn.Sequential(
            FlattenBatch(state_shape),
            get_layer(grid_id)(int(np.prod(state_shape)), **kwargs),
        )

    def forward(self, x):
        return self.encoder(x)


class MaxoutGridEncoder(nn.Module):
    """Flatten → LinearN → Max → Gaussian or Fuzzy Tiling."""

    def __init__(
        self,
        state_shape,
        grid_id,
        hidden_size,
        num_layers,
        normalization = None,
        bias = False,
        init = almost_zero_init,
        **kwargs,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            FlattenBatch(state_shape),
            LinearN(
                int(np.prod(state_shape)),
                hidden_size,
                num_layers,
                normalization=get_layer(normalization),
                bias=bias,
                init=init,
                **kwargs,
            ),
            Aggregation(["max"]),
            get_layer(grid_id)(hidden_size, **kwargs),
        )

    def forward(self, x):
        return self.encoder(x)


class GridAggregationEncoder(nn.Module):
    """Flatten → LinearN → Gaussian or Fuzzy Tiling → Aggregation.
    That is, multiple grid-like activations are computed in parallel and independently,
    and then aggregated.

    Note: computation can be expensive with large num_layers and num_centers."""

    def __init__(
        self,
        state_shape,
        grid_id,
        aggregation_stats,
        hidden_size,
        num_layers,
        normalization = None,
        bias = False,
        init = almost_zero_init,
        **kwargs,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            FlattenBatch(state_shape),
            LinearN(
                int(np.prod(state_shape)),
                hidden_size,
                num_layers,
                normalization=get_layer(normalization),
                bias=bias,
                init=init,
                **kwargs,
            ),
            get_layer(grid_id)(hidden_size, **kwargs),
            Aggregation(aggregation_stats),
        )

    def forward(self, x):
        return self.encoder(x)


class PassthroughEncoder(nn.Module):
    """Wraps an encoder for flat observations: features at `passthrough` indices
    (e.g., the binary leg contacts of LunarLander) skip the encoder, and are
    concatenated raw to its output. All other features go through `encoder_cls`.
    Shape: (..., state_dim) → (batch, encoder_dim + num_passthrough)."""

    def __init__(self, encoder_cls, state_shape, passthrough, **kwargs):
        super().__init__()
        assert len(state_shape) == 1, "passthrough requires a flat state_shape"
        self.state_dim = state_shape[0]
        mask = np.zeros(self.state_dim, dtype=bool)
        mask[list(passthrough)] = True
        # Python lists, not buffers: soft_reset blends buffers as floats.
        self.raw_idx = np.flatnonzero(mask).tolist()
        self.enc_idx = np.flatnonzero(~mask).tolist()
        self.encoder = encoder_cls((len(self.enc_idx),), **kwargs)

    def forward(self, x):
        x = x.reshape(-1, self.state_dim)
        return torch.cat([self.encoder(x[:, self.enc_idx]), x[:, self.raw_idx]], dim=-1)


# ------------------------------------------------------------------------------
# ------------------------------ MAIN NETWORK ----------------------------------
# ------------------------------------------------------------------------------

class DeepNetwork(FunctionApproximator, nn.Module):
    """
    Inputs are states. Outputs depend on the actual implementation (Q-values,
    V-values, outputs of a categorical distribution, ...).
    Subclasses define `update`, the function defining the step on the loss. The
    function always returns the loss of every sample, the gradient norm, and the
    outputs of the network for every sample.
    The network is in eval mode, except during `update`, which runs the forward
    pass with gradient and the step in train mode and then returns the network
    to eval mode.
    The bias of the output layer of `_action_head` is initialized to
    `output_bias`.
    The learning rate of the optimizer is `lrate`, while `lrate_schedule` is a
    multiplier to anneal (or increase) it with every `post_step` call
    (see src.parameter).
    
        >>> q_fun = DeepNetwork(
            state_shape=(9,),
            n_act=4,
            hidden_size=64,
            normalization="LayerNorm",
            nonlinearity="ReLU",
            lrate=0.001,
            lrate_schedule=DictConfig({"id": "Constant", "value": 1.0}),
            optimizer_id="Adam",
            bias=False,
            maxout_layers=4,
            dropout_p=0.1,
            max_grad_norm=1.0,
            device="cpu",
            seed=42,
        )
        >>> state = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0])
        >>> values = q_fun(state)
        >>> values.shape
        (4,)
        >>> action = np.array(0)
        >>> values = q_fun(state, action)
        >>> values.shape
        ()
        >>> values = q_fun(np.stack((state, state)))
        >>> values.shape
        (2, 4)
        >>> values = q_fun(np.stack((state, state)), np.stack((action, action)))
        >>> values.shape
        (2,)
    """

    def __init__(
        self,
        state_shape: tuple,
        n_act: int,
        hidden_size: int,
        normalization: str,
        nonlinearity: str,
        lrate: float,
        lrate_schedule: DictConfig,
        optimizer_id: str,
        bias: bool,
        maxout_layers: int,
        dropout_p: float,
        max_grad_norm: float = None,
        device: str = "cpu",
        encoder = None,
        output_bias: float = 0.0,
        seed: int = None,
        **kwargs,
    ):
        nn.Module.__init__(self)
        FunctionApproximator.__init__(self)

        self.state_shape = state_shape
        self.n_output = n_act
        self._output_bias = output_bias
        self._optimizer_id = optimizer_id
        self._lrate = lrate
        self._lrate_schedule = getattr(src.parameter, lrate_schedule.id)(**lrate_schedule)
        self._hidden_size = hidden_size
        self._maxout_layers = maxout_layers
        self._bias = bias
        self._dropout_p = dropout_p
        self.Linear = get_layer("Linear")
        self.Norm = get_layer(normalization)
        self.NonLinear = get_layer(nonlinearity)
        self._max_grad_norm = max_grad_norm
        self.device = get_torch_device(device)
        self._encoder_cfg = encoder
        self.to(self.device)
        self.reset(seed=seed)

    def to(self, device):  # Override `to` to keep track of the device
        self.device = torch.device(device)
        return super().to(device)

    # Do not override `__call__` since all hooks are associated to it.
    # Override `forward` and implement private `_forward` functions depending on
    # the network structure.

    def __call__(self, *args, **kwargs):
        return nn.Module.__call__(self, *args, **kwargs)

    def _forward(self, state):
        h = self._obs_encoder(state)
        h = self._body(h)
        return self._action_head(h)

    def forward(self, state, action=None, with_gradient=False, **kwargs):
        # Batch dimensions are always first, e.g., (batch, time sequence, features)
        # or (batch, time sequence, channels, height, width).
        # Then, action dimension comes next in the output, followed by extra dimensions,
        # e.g., (batch, time sequence, action, head).
        batch_shapes = state.shape[:-len(self.state_shape)]
        action_dim = len(batch_shapes)

        with torch.set_grad_enabled(with_gradient):
            # torch.as_tensor keeps a tensor in its graph, while torch.asarray detaches it
            out = self._forward(
                torch.as_tensor(state, dtype=torch.float, device=self.device),
            ).view(*batch_shapes, self.n_output)

        if action is not None:
            action = torch.asarray(action, device=self.device, dtype=torch.long)
            out = torch.take_along_dim(
                out,
                action.unsqueeze(action_dim),
                dim=action_dim,
            ).squeeze(action_dim)

        return out.detach().cpu().numpy() if not with_gradient else out

    def print_parameters(self):
        for name, param in self.named_parameters():
            if param.requires_grad:
                print(name)
                print(param.data)

    def update(self, *args, **kwargs):
        pass

    def post_step(self):
        self._lrate_schedule.step()

    def reset(self, seed=None):
        # Currently, PyTorch does not support passing generator to init functions.
        # For example, you cannot do `nn.Linear(..., rng_generator)`.
        # Either you call custom init function (like `almost_zero_init`) with the generator
        # for all layers (but some do not support it), or set the seed globally (as below).
        # Also, functions like Dropout do not support generators.
        if seed is not None:
            torch.manual_seed(seed)

        # Cannot use LazyLinear and also have custom init, unless you
        # make a custom Module and override reset_parameters().
        self._build_encoder()
        self._build_body()
        self._build_head()
        self.reset_optimizer()
        self._lrate_schedule.reset()
        self.eval()

    def _build_encoder(self):
        self._encoder_id = None if self._encoder_cfg is None else self._encoder_cfg.get('id')

        if self._encoder_id is None:
            self._obs_encoder = nn.Identity().to(self.device)
        else:
            encoder_kwargs = {k: v for k, v in self._encoder_cfg.items() if k not in ('id', 'passthrough')}
            encoder_cls = getattr(src.approximator, self._encoder_id)
            passthrough = self._encoder_cfg.get('passthrough')
            if passthrough is None:
                self._obs_encoder = encoder_cls(self.state_shape, **encoder_kwargs)
            else:
                self._obs_encoder = PassthroughEncoder(
                    encoder_cls, self.state_shape, passthrough, **encoder_kwargs,
                )
            self._obs_encoder.to(self.device)

        self._obs_encoder.eval()
        self._state_enc_dim = self._obs_encoder(
            torch.zeros((1,) + tuple(self.state_shape), device=self.device)
        ).shape[-1]

    def _build_body(self):
        self._body = nn.Sequential(
            self.Norm(self._state_enc_dim) if self._encoder_id is not None else nn.Identity(),
            # This is a Maxout block (Goodfellow et al., 2013)
            LinearN(
                self._state_enc_dim,
                self._hidden_size,
                self._maxout_layers,
                normalization=nn.Identity,
                bias=self._bias,
                init=almost_zero_init,
            ),
            Aggregation(["max"]),
            self.Norm(self._hidden_size),
            self.NonLinear(),
            nn.Dropout(self._dropout_p) if self._dropout_p > 0.0 else nn.Identity(),
        ).to(self.device)

    def _build_head(self):
        self._action_head = nn.Sequential(
            self.Linear(self._hidden_size, self._hidden_size, bias=self._bias).apply(almost_zero_init),
            self.Norm(self._hidden_size),
            self.NonLinear(),
            self.Linear(self._hidden_size, self.n_output).apply(almost_zero_init),
        ).to(self.device)
        self._action_head[-1].bias.data.fill_(self._output_bias)

    def reset_optimizer(self):
        self._optimizer = getattr(torch.optim, self._optimizer_id)(
            params=self.parameters(),
            lr=self._lrate,
        )

    def _step(self, loss):
        """
        Take one step of the optimizer on `loss` and return the gradient norm.
        Raise a FloatingPointError if the loss is not finite.
        """

        if not torch.isfinite(loss):
            raise FloatingPointError(f"The loss of {type(self).__name__} is {loss.item()}.")
        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self._max_grad_norm is None:
            gradient_norm = torch.nn.utils.get_total_norm(
                [p.grad for p in self.parameters() if p.grad is not None]
            ).item()
        else:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.parameters(), self._max_grad_norm,
            ).item()
        for group in self._optimizer.param_groups:
            group["lr"] = self._lrate * self._lrate_schedule.value
        self._optimizer.step()
        return gradient_norm

    def soft_reset(self, alpha: float, seed: int = None):
        src.utils.torch_nn.soft_reset(self, alpha, seed)

    def soft_reset_optimizer(self, alpha: float):
        src.utils.torch_nn.soft_reset_optimizer(self._optimizer, alpha)

    def randomize(self, std: float = 1.0, generator: torch.Generator = None):
        src.utils.torch_nn.add_noise_to_parameters(self, std, generator)

    def rng_generator(self, seed=None):
        generator = torch.Generator(device=self.device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        return generator

    def copy_from(self, source, tau: float = 1.0):
        self._encoder_cfg = source._encoder_cfg
        if tau == 1.0:  # hard copy
            self.load_state_dict(source.state_dict())
        else:  # soft copy
            # Floating-point buffers are averaged with the parameters, the others are copied.
            with torch.no_grad():
                buffers = list(zip(self.buffers(), source.buffers()))
                floats = [(t, s) for t, s in buffers if t.is_floating_point()]
                torch._foreach_lerp_(
                    list(self.parameters()) + [t for t, _ in floats],
                    list(source.parameters()) + [s for _, s in floats],
                    tau,
                )
                for t, s in buffers:
                    if not t.is_floating_point():
                        t.copy_(s)


# ------------------------------------------------------------------------------
# ----------------------------- NETWORK CLASSES --------------------------------
# ------------------------------------------------------------------------------

class RegressionNetwork(DeepNetwork):
    """
    The loss is a regression loss from `torch.nn.functional` between the targets
    and the predictions, computed per sample, such as `mse_loss` or `huber_loss`.
    """

    _target_dtype = torch.float

    def __init__(self, *args, loss: DictConfig, **kwargs):
        """
        Args:
            loss (DictConfig): configuration of the loss, where `id` is its name
                in `torch.nn.functional` and the other keys are its arguments,
        """

        DeepNetwork.__init__(self, *args, **kwargs)
        self._loss = partial(
            getattr(nn.functional, loss.id), **{k: v for k, v in loss.items() if k != "id"}
        )

    def update(self, *args, target=None, weights=1.0, **kwargs):
        self.train()
        prediction = self(*args, with_gradient=True)
        loss = self._loss(
            input=prediction,
            target=torch.asarray(target, device=self.device, dtype=self._target_dtype),
            reduction="none",
        )
        mean_loss = (loss * torch.asarray(weights, device=self.device, dtype=loss.dtype)).mean()
        gradient_norm = self._step(mean_loss)
        self.eval()
        return loss.detach().cpu().numpy(), gradient_norm, prediction.detach().cpu().numpy()


class DuelingRegressionNetwork(RegressionNetwork):
    """
    RegressionNetwork with separate advantage and state-value heads, combined
    into Q-values (Wang et al., 2016, https://arxiv.org/abs/1511.06581).
    """

    def _build_head(self):
        super()._build_head()
        self._state_head = nn.Sequential(
            self.Linear(self._hidden_size, self._hidden_size, bias=self._bias).apply(almost_zero_init),
            self.Norm(self._hidden_size),
            self.NonLinear(),
            self.Linear(self._hidden_size, 1).apply(almost_zero_init),
        ).to(self.device)

    def _forward(self, state):
        h = self._obs_encoder(state)
        h = self._body(h)
        return self._action_head(h), self._state_head(h)

    def forward(self, state, action=None, with_gradient=False, **kwargs):
        batch_shapes = state.shape[:-len(self.state_shape)]
        action_dim = len(batch_shapes)

        with torch.set_grad_enabled(with_gradient):
            # torch.as_tensor keeps a tensor in its graph, while torch.asarray detaches it
            a, v = self._forward(
                torch.as_tensor(state, dtype=torch.float, device=self.device),
            )
            a = a.view(*batch_shapes, self.n_output)
            v = v.view(*batch_shapes, 1)
            q = v + (a - a.mean(dim=-1, keepdim=True))

        if action is not None:
            action = torch.asarray(action, device=self.device, dtype=torch.long)
            q = torch.take_along_dim(
                q,
                action.unsqueeze(action_dim),
                dim=action_dim,
            ).squeeze(action_dim)

        return q.detach().cpu().numpy() if not with_gradient else q


class PolicyNetwork(DeepNetwork):
    """
    The outputs x(s) of the network are the values of the distribution over
    actions given at initialization (see src.distributions), and the
    log-probabilities log π(a|s) are those of the distribution.

    The update loss is the static method of the class named by `loss.id`
    (given when the network is built), computed per sample from the outputs
    x(s), the given target a, its log-probability log π(a|s) and the weights w.
    """

    def __init__(self, *args, loss: DictConfig, distribution, **kwargs):
        """
        Args:
            loss (DictConfig): configuration of the loss, where `id` is the
                name of a loss method of the class,
            distribution (Distribution): the distribution parameterized by the
                outputs,
        """

        self._loss = getattr(self, loss.id)
        self._distribution = distribution
        DeepNetwork.__init__(self, *args, **kwargs)

    @staticmethod
    def _output(x, act):
        """
        Return the outputs `x` of the network for the discrete actions `act`,
        or for all the actions if `act` is None.
        """

        if act is None:
            return x
        act = torch.as_tensor(act, device=x.device)
        return torch.take_along_dim(x, act[..., None], dim=-1).squeeze(-1)

    @staticmethod
    def nll_loss(x, act, log_p, w):
        """
        Return -w · log π(a|s). The network is updated by weighted
        maximum-likelihood, i.e., by maximizing the log-probabilities of given
        targets (e.g., target actions), each weighted by its entry of
        `weights`. A negative weight lowers the log-probability of its target.
        """

        return -w * log_p

    @staticmethod
    def logit_loss(x, act, log_p, w):
        """
        Return -w · y, where y = x(s)[a] is the output of the network for the
        discrete action a.
        The loss moves only the output of the target action, and does not depend
        on the distribution. With the softmax distribution, the step of every
        sample moves only the logit of its target action, along w · ∇x (Garg et
        al., 2022).
        """

        return -w * PolicyNetwork._output(x, act)

    @staticmethod
    def log_sigmoid_loss(x, act, log_p, w):
        """
        Return -w · log σ(y), where σ is the logistic function and y = x(s)[a] is
        the output of the network for the discrete action a.
        The loss moves only the output of the target action, and does not depend
        on the distribution.
        """

        return -w * nn.functional.logsigmoid(PolicyNetwork._output(x, act))

    @staticmethod
    def sigmoid_loss(x, act, log_p, w):
        """
        Return -w · σ(y), where σ is the logistic function and y = x(s)[a] is the
        output of the network for the discrete action a.
        The loss moves only the output of the target action, and does not depend
        on the distribution.
        """

        return -w * torch.sigmoid(PolicyNetwork._output(x, act))

    @staticmethod
    def bce_loss(x, act, log_p, w):
        """
        Return |w| · BCE(σ(y), 1[w > 0]), where σ is the logistic function and
        y = x(s)[a] is the output of the network for the discrete action a. It
        is the binary cross-entropy of σ(y) with the label given by the sign of
        the weight `w`, weighted by its magnitude. The negative gradient with
        respect to y has the sign of w: it is |w| · (1 - σ(y)) where w > 0, and
        -|w| · σ(y) where w < 0. The loss is non-negative, moves only the output
        of the target action, and does not depend on the distribution.
        """

        return w.abs() * nn.functional.binary_cross_entropy_with_logits(
            PolicyNetwork._output(x, act),
            (w > 0.0).to(x.dtype),
            reduction="none",
        )

    def _reparam_loss(self, outputs, eps, loss_fn, weights):
        """
        Return the loss w · loss_fn(a, log π(a|s)) of every state, with a
        computed by the `rsample` method of the distribution from the outputs
        x(s) and the noise `eps` (see `reparam_update`).
        """

        act = self._distribution.rsample(outputs, eps)
        log_p = self._distribution.log_prob(outputs, act, with_gradient=True, eps=eps)
        weights = torch.asarray(weights, device=self.device, dtype=log_p.dtype).expand_as(log_p)
        return weights * loss_fn(act, log_p)

    def update(
        self,
        state,
        target=None,
        weights=1.0,
        entropy_weights=None,
        rng_generator=None,
        **kwargs,
    ):
        """
        Take one step on the mean over the samples of the loss named by
        `loss.id`, with targets `target` and weights `weights`. With `target`
        None, the weights are those of all the actions of every state, and the
        loss of a state is the sum of the losses of its actions. With
        `entropy_weights`, the loss of every sample also has the term
        -v · H(π(·|s)), with v its entry of `entropy_weights` and H the entropy
        -E_π[log π(a|s)], computed by the `expectation` of the distribution
        with the generator `rng_generator`. Return the loss of every sample,
        the gradient norm and the outputs.
        """

        self.train()
        outputs = self(state, with_gradient=True)
        log_p = self._distribution.log_prob(outputs, target, with_gradient=True)
        weights = torch.asarray(weights, device=self.device, dtype=log_p.dtype).expand_as(log_p)
        loss = self._loss(outputs, target, log_p, weights)
        if target is None:
            loss = loss.sum(-1)
        if entropy_weights is not None:
            entropy = -self._distribution.expectation(
                outputs,
                lambda act, log_p: log_p,
                rng_generator,
                with_gradient=True,
            )
            entropy_weights = torch.asarray(entropy_weights, device=self.device, dtype=loss.dtype)
            loss = loss - entropy_weights * entropy
        gradient_norm = self._step(loss.mean())
        self.eval()
        return loss.detach().cpu().numpy(), gradient_norm, outputs.detach().cpu().numpy()

    def reparam_update(self, state, eps, loss_fn, weights=1.0):
        """
        Take one step on the gradient of the mean over the states of
        w · E_π[loss_fn(a, log π(a|s))], estimated with the reparameterization
        trick (Kingma and Welling, 2014): the actions are computed by the
        `rsample` method of the distribution from the outputs x(s) and the
        noise `eps`, so that a and log π(a|s) are differentiable in the
        parameters of the network. w are the weights of the states, and
        `loss_fn` maps the tensors of the actions and of their
        log-probabilities to a tensor of losses, differentiable in both.
        Return the loss of every state and the gradient norm.
        """

        self.train()
        outputs = self(state, with_gradient=True)
        loss = self._reparam_loss(outputs, eps, loss_fn, weights)
        gradient_norm = self._step(loss.mean())
        self.eval()
        return loss.detach().cpu().numpy(), gradient_norm
