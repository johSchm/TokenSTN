import torch
import torch.nn.functional as F
import torchvision
from enum import Enum
import torch
import torch.nn as nn
import numpy as np
from src.config import config


# grid_sample_gradfix.py
import torch

def grid_sample(input, grid):
    """Drop-in for F.grid_sample that supports higher-order gradients (e.g. for jvp)."""
    return _GridSample2dForward.apply(input, grid)


class _GridSample2dForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, grid):
        assert input.ndim == 4 and grid.ndim == 4
        output = torch.nn.functional.grid_sample(
            input=input, grid=grid,
            mode='bilinear', padding_mode='zeros', align_corners=False
        )
        ctx.save_for_backward(input, grid)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, grid = ctx.saved_tensors
        grad_input, grad_grid = _GridSample2dBackward.apply(grad_output, input, grid)
        return grad_input, grad_grid


class _GridSample2dBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_output, input, grid):
        # PyTorch >= 2.0 changed the signature — output_mask is now required
        grad_input, grad_grid = torch.ops.aten.grid_sampler_2d_backward(
            grad_output, input, grid,
            interpolation_mode=0,   # bilinear
            padding_mode=0,         # zeros
            align_corners=False,
            output_mask=[True, True]
        )
        ctx.save_for_backward(grid)
        return grad_input, grad_grid

    @staticmethod
    def backward(ctx, grad2_grad_input, grad2_grad_grid):
        grid, = ctx.saved_tensors
        # Second-order: d(grad_input)/d(grad_output) is just another forward sample
        grad2_grad_output = (
            _GridSample2dForward.apply(grad2_grad_input, grid)
            if ctx.needs_input_grad[0] else None
        )
        # grad w.r.t. input and grid are not needed / not differentiable here
        return grad2_grad_output, None, None
    

class TIdentity(nn.Module):
    def forward(self, batch_size=1, device='cuda', truncate=False):
        if type(batch_size) is tuple:
            i = torch.eye(3).to(device)
            for size in batch_size:
                i = i.unsqueeze(0).expand(size, *i.shape)
        else:
            i = torch.eye(3)[None].expand(batch_size, 3, 3).to(device)
        if truncate:
            return i[:, :2, :2]
        return i


class TTranslation(nn.Module):
    def __init__(self):
        super().__init__()

        self._t_identity = TIdentity()

    def forward(self, T, translation):
        """ translation by 1 is shift by half as this is the relative coordinate system
        """
        if isinstance(translation, (float, int)):
            translation = [translation, translation]
        if type(translation) is not torch.Tensor:
            translation = torch.tensor(translation, dtype=torch.float32)
        if translation.ndim != 2:
            translation = translation.view(1, 2)
        # clone required as otherwise raises: `unsupported operation:
        # more than one element of the written-to tensor refers to a single memory location.`
        translation_matrix = self._t_identity(batch_size=translation.shape[0], device=translation.device).clone()
        # clone is essential as otherwise copy by reference and then translation_matrix = T at return
        T = T if T is not None else translation_matrix.clone()
        translation_matrix[:, 0, -1] = translation[:, 0]
        translation_matrix[:, 1, -1] = translation[:, 1]
        # this is the correct order as starting with translation, the translation bias
        # is with this version not altered after multiplication
        return T @ translation_matrix


class TScaling(nn.Module):
    def __init__(self):
        super().__init__()

        self._t_identity = TIdentity()

    def forward(self, T, scaling):
        if isinstance(scaling, (float, int)):
            scaling = [scaling, scaling]
        if type(scaling) is not torch.Tensor:
            scaling = torch.tensor(scaling, dtype=torch.float32)
        if scaling.ndim != 2:
            scaling = scaling[:, None].repeat(1, 2)
        scaling_matrix = self._t_identity(batch_size=scaling.shape[0], device=scaling.device).clone()
        T = T if T is not None else scaling_matrix.clone()
        scaling_matrix[:, 0, 0] += scaling[:, 0]
        scaling_matrix[:, 1, 1] += scaling[:, 1]
        return T @ scaling_matrix


class TShearing(nn.Module):
    def __init__(self):
        super().__init__()

        self._t_identity = TIdentity()

    def forward(self, T, shearing):
        batch_size = shearing.shape[0]
        device = shearing.device

        shearing_matrix = self._t_identity(batch_size=batch_size, device=device).clone()
        T = T if T is not None else shearing_matrix.clone()

        shearing_matrix[:, 0, 1] += shearing
        
        return T @ shearing_matrix


class TRotation(nn.Module):
    def __init__(self):
        super().__init__()

        self._t_identity = TIdentity()

    def forward(self, T, angle):
        if isinstance(angle, (float, int, np.ndarray)):
            angle = torch.tensor(angle, dtype=torch.float32)
        if angle.ndim != 1:
            angle = angle.view(-1, 1)
        rotation_matrix = self._t_identity(batch_size=angle.shape[0], device=angle.device).clone()
        T = T if T is not None else rotation_matrix.clone()
        rotation_matrix[:, 0, 0] = torch.cos(angle).squeeze(-1)
        rotation_matrix[:, 0, 1] = -torch.sin(angle).squeeze(-1)
        rotation_matrix[:, 1, 0] = torch.sin(angle).squeeze(-1)
        rotation_matrix[:, 1, 1] = torch.cos(angle).squeeze(-1)
        return T @ rotation_matrix


class TReflection(nn.Module):
    def __init__(self):
        super().__init__()

        self._t_identity = TIdentity()

    def forward(self, T, reflection):
        """reflection: (B,) or (B, 1) tensor of ±1 values.
        +1 → identity (no flip); -1 → horizontal flip (negate x-axis).
        """
        reflection = reflection.squeeze(-1)   # (B,)
        reflection_matrix = self._t_identity(batch_size=reflection.shape[0], device=reflection.device).clone()
        T = T if T is not None else reflection_matrix.clone()
        reflection_matrix[:, 0, 0] = reflection   # ±1 per sample, overwrites the 1 from identity
        return T @ reflection_matrix


class TComposition(nn.Module):
    def __init__(self):
        super().__init__()

        self._t_translation = TTranslation()
        self._t_reflection = TReflection()
        self._t_rotation = TRotation()
        self._t_shearing = TShearing()
        self._t_scaling = TScaling()
    
    def forward(self, translation=None, scaling=None, rotation=None, shearing=None, reflection=None):
        T = None
        # first translate then scale for instance -> should be more robust
        # non abelian, hence order matters
        if translation is not None:
            T = self._t_translation(T, translation.squeeze(-1))
        if reflection is not None:
            T = self._t_reflection(T, reflection.squeeze(-1))
        if rotation is not None:
            T = self._t_rotation(T, rotation.squeeze(-1))
        if shearing is not None:
            T = self._t_shearing(T, shearing.squeeze(-1))
        if scaling is not None:
            T = self._t_scaling(T, scaling.squeeze(-1))
        return T


class Resampling(nn.Module):
    def forward(self, x, T, cropping=False, double_diff=False):
        """
        :param x: input image
        :param cropping: todo does not work for MNIST!
        :return: transformed output image of same shape
        """
        # remove the last row of the matrix due to torch conventions (it will be always (0, 0, 1)
        affine_transform_mat = T[:, :2, :].to(x.device)
        # transform the affine grid according to the transformation matrix and resample
        x = x if x.dim() == 4 else x[None, ...]
        if affine_transform_mat.shape[0] != x.shape[0]:
            affine_transform_mat = affine_transform_mat.repeat(x.shape[0], 1, 1)
        # padding_const = x[:, :, -1, -1]
        grid = F.affine_grid(affine_transform_mat, x.size(), align_corners=False).type(x.dtype).to(x.device)
        # reflection, zeros, border
        if double_diff:
            x = grid_sample(x, grid)
        else:
            x = F.grid_sample(x, grid, mode='bilinear', align_corners=False, padding_mode=config.padding_mode)
        # TODO bicubic tested with [0,1] and [-1,1] but still the colors are off
        # x = torch.clamp(x, 0, 1) # bicubic might cause intensities to fall outside of [0,1]
        # x = torchvision.transforms.functional.normalize(x, 0.1307, 0.3081)
        # x = torch.where(x == 0, x.min(), x)
        # requires zero padding
        if cropping:
            # detect zero pixels (padding)
            padding_mask = x.to(x.device) == torch.zeros((1, x.shape[1], 1, 1)).to(x.device)
            # count zero pixel along a center line through the image (mean over channels)
            crop_size = padding_mask[:, :, int(x.shape[-2] / 2), :].sum(axis=(1, -1)) / x.shape[1]
            crop_size = x.shape[2] - crop_size
            resize = torchvision.transforms.Resize(x.shape[-2])
            for b in range(x.shape[0]):
                if int(crop_size[b]) > 0:
                    x[b] = resize(torchvision.transforms.functional.center_crop(
                        x[b], (int(crop_size[b]), int(crop_size[b]))))
            # x = torch.where(padding_mask, padding_const[..., None, None], x)
        return x


def get_rotation_param(n, domain=None, n_samples=16):
    """ Creates the discrete sample space on the orbit according to `n_samples`
    and selects the sample at the `n` position.
    :param n: if int: a single sample is returned
              if (batch, ): multiple samples are returned
    :param domain: (float) parameters are generated within [-domain, +domain]
    :param n_samples: int
    :return:
    """
    domain = torch.tensor(torch.pi) if domain is None else domain
    array = torch.linspace(-domain, domain, n_samples)
    if type(n) is int or n.shape[0] == 1:
        return array
    array = array[None].tile(n.shape[0], 1).to(n.device)
    return array[torch.arange(n.shape[0], device=n.device), n]


def get_rotation_param_orbit(n_samples=16, domain=None, extend=0, shift=1):
    """ Returns a list of parameters to construct an orbit.
    :param n_samples: int
    :param extend: (int) extends over the orbit by `extend`-many increment steps to the left and the right
    :param shift: (int) shifts the parameters by n increments
                        might be used to center the canonical form in the middle of the list
    :param domain: (float) parameters are generated within [-domain, +domain]
    :return: list of radii - for consistency reasons [B, 1]
    """
    domain = torch.tensor(torch.pi) if domain is None else domain
    orbit = torch.linspace(-domain, domain, n_samples)
    if extend > 0:
        left_extend = orbit[0] + torch.tensor([(-2*domain / n_samples) * i for i in torch.arange(1, extend + 1)])
        right_extend = orbit[-1] + torch.tensor([(2*domain / n_samples) * i for i in torch.arange(1, extend + 1)])
        orbit = torch.concat([left_extend, orbit, right_extend], dim=0)
    return orbit[:, None] + shift * (2*domain / n_samples)


def get_translation_hor_param(n, n_samples=16, domain=None):
    """ Creates the discrete sample space on the orbit according to `n_samples`
    and selects the sample at the `n` position.
    :param n: if int: a single sample is returned
              if (batch, ): multiple samples are returned
    :param n_samples: int
    :param domain: (float) parameters are generated within [-domain, +domain]
    :return:
    """
    n = n[:, None]
    domain = 0.5 if domain is None else domain
    param = torch.linspace(-domain, domain, n_samples)
    param = param.to(n.device)[n]
    return torch.concat([param, torch.zeros_like(param)], dim=-1)


def get_translation_hor_param_orbit(n_samples=16, domain=None, extend=0, shift=0):
    """ Returns a list of parameters to construct an orbit.
    :param n_samples: int
    :param extend: (int) extends over the orbit
    :param shift: (int) shifts the parameters by n increments
                        might be used to center the canonical form in the middle of the list
    :param domain: (float) parameters are generated within [-domain, +domain]
    :return: parameter list
    """
    domain = 0.5 if domain is None else domain
    orbit = torch.linspace(-domain, domain, n_samples)
    if extend > 0:
        left_extend = orbit[0] + torch.tensor([(-2*domain / n_samples) * i for i in torch.arange(1, extend + 1)])
        right_extend = orbit[-1] + torch.tensor([(2*domain / n_samples) * i for i in torch.arange(1, extend + 1)])
        orbit = torch.concat([left_extend, orbit, right_extend], dim=0)
    orbit = orbit[:, None] + shift * (2*domain / n_samples)
    return torch.concat([orbit, torch.zeros_like(orbit)], dim=-1)


def get_translation_ver_param(n, n_samples=16, domain=None):
    """ Creates the discrete sample space on the orbit according to `n_samples`
    and selects the sample at the `n` position.
    :param n: if int: a single sample is returned
              if (batch, ): multiple samples are returned
    :param domain: (float) parameters are generated within [-domain, +domain]
    :param n_samples: int
    :return:
    """
    n = n[:, None]
    domain = 0.5 if domain is None else domain
    param = torch.linspace(-domain, domain, n_samples)
    param = param.to(n.device)[n]
    return torch.concat([torch.zeros_like(param), param], dim=-1)


def get_translation_ver_param_orbit(n_samples=16, domain=None, extend=0, shift=0):
    """ Returns a list of parameters to construct an orbit.
    :param n_samples: int
    :param extend: (int) extends over the orbit
    :param shift: (int) shifts the parameters by n increments
                        might be used to center the canonical form in the middle of the list
    :param domain: (float) parameters are generated within [-domain, +domain]
    :return: parameter list
    """
    domain = 0.5 if domain is None else domain
    orbit = torch.linspace(-domain, domain, n_samples)
    if extend > 0:
        left_extend = orbit[0] + torch.tensor([(-2*domain / n_samples) * i for i in torch.arange(1, extend + 1)])
        right_extend = orbit[-1] + torch.tensor([(2*domain / n_samples) * i for i in torch.arange(1, extend + 1)])
        orbit = torch.concat([left_extend, orbit, right_extend], dim=0)
    orbit = orbit[:, None] + shift * (2*domain / n_samples)
    return torch.concat([torch.zeros_like(orbit), orbit], dim=-1)


def get_scaling_param(n, n_samples=16, domain=None):
    """ Creates the discrete sample space on the orbit according to `n_samples`
    and selects the sample at the `n` position.
    :param n: if int: a single sample is returned
              if (batch, ): multiple samples are returned
    :param domain: (float) parameters are generated within [-domain, +domain]
                   (tuple/list) parameters are generated within [domain[0], domain[1]]
    :param n_samples: int
    :return:
    """
    n = n[:, None]
    
    if isinstance(domain, (tuple, list)) and len(domain) == 2:
        param = torch.linspace(domain[0], domain[1], n_samples)
    else:
        domain = 0.5 if domain is None else domain
        param = torch.linspace(-domain, domain, n_samples)
    
    param = param.to(n.device)[n]
    return torch.concat([param, param], dim=-1)


def get_scaling_param_orbit(n_samples=16, domain=None, extend=0, shift=0):
    """ Returns a list of parameters to construct an orbit.
    :param n_samples: int
    :param extend: (int) extends over the orbit
    :param shift: (int) shifts the parameters by n increments
                        might be used to center the canonical form in the middle of the list
    :param domain: (float) parameters are generated within [-domain, +domain]
                   (tuple/list) parameters are generated within [domain[0], domain[1]]
    :return: parameter list
    """
    if isinstance(domain, (tuple, list)) and len(domain) == 2:
        orbit = torch.linspace(domain[0], domain[1], n_samples)
        domain_range = domain[1] - domain[0]
    else:
        domain = 0.25 if domain is None else domain
        orbit = torch.linspace(-domain, domain, n_samples)
        domain_range = 2 * domain
    
    if extend > 0:
        step_size = domain_range / n_samples
        left_extend = orbit[0] + torch.tensor([(-step_size) * i for i in torch.arange(1, extend + 1)])
        right_extend = orbit[-1] + torch.tensor([(step_size) * i for i in torch.arange(1, extend + 1)])
        orbit = torch.concat([left_extend, orbit, right_extend], dim=0)
    
    orbit = orbit[:, None] + shift * (domain_range / n_samples)
    return torch.concat([orbit, orbit], dim=-1)


def get_shearing_param(n, n_samples=16, domain=None):
    """ Creates the discrete sample space on the orbit according to `n_samples`
    and selects the sample at the `n` position.
    :param n: if int: a single sample is returned
              if (batch, ): multiple samples are returned
    :param domain: (float) parameters are generated within [-domain, +domain]
    :param n_samples: int
    :return:
    """
    n = n[:, None]
    domain = 0.2 if domain is None else domain
    param = torch.linspace(-domain, domain, n_samples)
    param = param.to(n.device)[n]
    return torch.concat([param, param], dim=-1)


def get_shearing_param_orbit(n_samples=16, domain=None, extend=0, shift=0):
    """ Returns a list of parameters to construct an orbit.
    :param n_samples: int
    :param extend: (int) extends over the orbit
    :param shift: (int) shifts the parameters by n increments
                        might be used to center the canonical form in the middle of the list
    :param domain: (float) parameters are generated within [-domain, +domain]
    :return: parameter list
    """
    domain = 0.2 if domain is None else domain
    orbit = torch.linspace(-domain, domain, n_samples)
    if extend > 0:
        left_extend = orbit[0] + torch.tensor([(-2*domain / n_samples) * i for i in torch.arange(1, extend + 1)])
        right_extend = orbit[-1] + torch.tensor([(2*domain / n_samples) * i for i in torch.arange(1, extend + 1)])
        orbit = torch.concat([left_extend, orbit, right_extend], dim=0)
    orbit = orbit[:, None] + shift * (2*domain / n_samples)
    return torch.concat([orbit, torch.zeros_like(orbit)], dim=-1)


def get_reflection_param(n, n_samples=2, domain=None):
    """Select a reflection state from the discrete Z/2Z orbit {-1, +1}.

    :param n: int or (B,) tensor of indices into {0, 1}
              0 → no flip (+1), 1 → horizontal flip (-1)
    :param n_samples: ignored (orbit always has exactly 2 elements); kept for API consistency
    :param domain: ignored for reflection
    :return: (B,) or scalar tensor of ±1 values
    """
    space = torch.tensor([-1.0, 1.0])
    if isinstance(n, int):
        return space[n]
    return space[n.long().cpu()].to(n.device)   # (B,)


def get_reflection_param_orbit(n_samples=2, domain=None, extend=0, shift=0):
    """Full orbit for reflection: the two elements of Z/2Z, {-1, +1}.

    :param n_samples: ignored (orbit always has exactly 2 elements)
    :param extend/shift/domain: ignored; kept for API consistency with other orbit functions
    :return: (2, 1) tensor [[-1.], [+1.]]
    """
    return torch.tensor([[-1.0], [1.0]])


class AffineTransformation(Enum):
    """
    Example: The following calls the `get_translation_hor_param` method with `n=7`:
             AffineTransformation.TRANSLATION.value['param'][0](7)
    """
    TRANSLATION_HOR = {
       "matrix": TTranslation(),
       "param": (get_translation_hor_param, ),
       "orbit": (get_translation_hor_param_orbit, )
    }
    TRANSLATION_VER = {
       "matrix": TTranslation(),
       "param": (get_translation_ver_param, ),
       "orbit": (get_translation_ver_param_orbit, )
    }
    ROTATION = {
       "matrix": TRotation(),
       "param": (get_rotation_param, ),
       "orbit": (get_rotation_param_orbit, )
    }
    SCALING = {
       "matrix": TScaling(),
       "param": (get_scaling_param, ),
       "orbit": (get_scaling_param_orbit, )
    }
    SHEARING = {
       "matrix": TShearing(),
       "param": (get_shearing_param, ),
       "orbit": (get_shearing_param_orbit, )
    }
    REFLECTION = {
       "matrix": TReflection(),
       "param": (get_reflection_param, ),
       "orbit": (get_reflection_param_orbit, )
    }


def multi_transform(x: torch.Tensor, trans_func: list, n: torch.Tensor,
                    domain=None, n_samples=16) -> (torch.Tensor, torch.Tensor):
    """ This method transforms the given input signal (assumed image)
    according to the specified list of transformations and the number of samples on each orbit.
    The resulting transformation matrix is a composition of these transformations
    with samples along their orbits. This can be used during training and/or testing.
    The order the transformations are applied are always constant following `transformations`
    with a strict following of `n`.
    :param: x: vanilla signal (batch x channel x height x width)
    :param trans_func: list of `AffineTransformation` values
    :param n: sample index along orbits (batch x len(transformations))
    :param domain: (len(trans_func), ) parameters are generated within [-domain, +domain]
    :return: transformed signal (batch x channel x height x width) and transformation (batch x 3 x 3)
    """
    domain = [None for _ in range(len(trans_func))] if domain is None else domain
    T = [TIdentity()(x.shape[0], x.device, truncate=False) for _ in range(len(trans_func))]
    T_composed = TIdentity()(x.shape[0], x.device, truncate=False)
    # loop over transformation functions
    for t, func in enumerate(trans_func):
        # this is a real loop for ver and hor translation for instance
        for o, param_func in enumerate(func['param']):
            if domain[t][o] != 0.:
                param = param_func(n[:, t], n_samples=n_samples, domain=domain[t][o])
                T[t] = func['matrix'](T[t], param)
                T_composed = func['matrix'](T_composed, param)
    return Resampling()(x, T_composed), T, T_composed


def ensure_homogeneous(T: torch.Tensor) -> torch.Tensor:
    """
    Ensure input matrix (any_dims x H x W) is a homogeneous transformation matrix.
    
    - If input is [..., 2, 2] → output [..., 3, 3]
    - If input is [..., 2, 3] → output [..., 3, 3]
    - If input is [..., 3, 3] → returned as is
    """
    *batch, H, W = T.shape

    if (H, W) == (2, 2):
        # Expand to 3x3: [R | 0; 0 0 1]
        bottom = torch.tensor([0, 0, 1], device=T.device, dtype=T.dtype).expand(*batch, 1, 3)
        right = torch.zeros(*batch, 2, 1, device=T.device, dtype=T.dtype)
        T_h = torch.cat([torch.cat([T, right], dim=-1), bottom], dim=-2)
        return T_h

    elif (H, W) == (2, 3):
        # Expand to 3x3: [A; 0 0 1]
        bottom = torch.tensor([0, 0, 1], device=T.device, dtype=T.dtype).expand(*batch, 1, 3)
        T_h = torch.cat([T, bottom], dim=-2)
        return T_h

    elif (H, W) == (3, 3):
        return T

    else:
        raise ValueError(f"Unsupported matrix shape {H}x{W}. Expected 2x2, 2x3, or 3x3.")


def orbit_sampling(x, trans_func, n_samples=16, T=None, domain=None, extend=1):
    """ Returns the orbit samples given a signal x along its orbits.
    :param x: (batch x channel x width x height)
    :param trans_func: (batch x orbits) with the latter being `AffineTransformation` values
    :param n_samples: (int) for all batches
    :param T: if None: the identity is used as a base matrix len(trans_func) x (batch x samples x 3 x 3)
              else T is used instead
    :param domain: (len(trans_func), ) parameters are generated within [-domain, +domain]
    :return: orbit samples (batch x orbits x samples x channel x width x height)
             transformation matrices (batch x samples x 3 x 3) for len(trans_func)
    """
    if type(trans_func) is not list:
        trans_func = [trans_func, ]
    B, O = x.shape[0], len(trans_func)
    domain = [None for _ in range(len(trans_func))] if domain is None else domain
    T = [TIdentity()((B, n_samples + 2 * extend), x.device, truncate=False)
         if T is None else T for _ in range(len(trans_func))]
    for t, func in enumerate(trans_func):
        for o, param_func in enumerate(func['orbit']):
            if domain[t][o] != 0.:
                T[t] = T[t].flatten(end_dim=1)
                param = param_func(n_samples, domain=domain[t][o], extend=extend, shift=0)#, shift=int(n_samples/2))
                param = param.tile((int(T[t].shape[0] / param.shape[0]), 1))
                T[t] = func['matrix'](T[t], param.to(T[t].device))
                T[t] = T[t].unflatten(0, (x.shape[0], n_samples + 2 * extend))
    # (orbits x batch x samples x channel x width x height) -> (orbits * batch * samples x channel x width x height)
    x = x[None, :, None].expand((len(trans_func), -1, n_samples + 2 * extend, -1, -1, -1)).flatten(end_dim=2)
    Tx = Resampling()(x, torch.stack(T).flatten(end_dim=2))
    # (orbits * batch * samples x channel x width x height) -> (batch x orbits x samples x channel x width x height)
    return Tx.unflatten(0, (O, B, n_samples + 2 * extend)).swapaxes(0, 1), T


def get_n(n_transformations, _max=16, batch_size=128, device='cuda'):
    if _max > 0:
        n = torch.randint(0, _max, size=(batch_size, n_transformations))#.cuda()
    else:
        n = torch.zeros((batch_size, n_transformations), dtype=int)#.cuda()
    return n.to(device)


def semidirect_product(x, trans_func_A, trans_func_B,
                       n_samples_A=16, n_samples_B=16,
                       T=None, domain=None, extend=1, order='AB'):
    """
    Semidirect product / outer-product sampling between two groups of orbits.

    :param x: (B, C, H, W)
    :param trans_func_A: single AffineTransformation or list of them (first group)
    :param trans_func_B: single AffineTransformation or list of them (second group)
    :param n_samples_A: number of samples along each orbit in A (int)
    :param n_samples_B: number of samples along each orbit in B (int)
    :param T: optional base transforms. If provided, should be a tuple (T_A, T_B) where
              T_A is list of tensors shaped (B, n_samples_A + 2*extend, 3,3) for each orbit in A
              and similarly for T_B. If None, identity used as in orbit_sampling.
    :param domain: tuple/list (domain_A, domain_B) where each is a list (len matching
                   trans_func_A / trans_func_B) of domain values or None.
                   If None, default domains are used (same behavior as orbit_sampling).
    :param extend: orbit extension (same role as in orbit_sampling)
    :param order: 'AB' (apply A then B -> result = B @ A) or 'BA' (apply B then A)
    :return:
        samples: (B, O_A, O_B, S_A, S_B, C, H, W)
        T_A_list: list len O_A, each (B, S_A, 3, 3)
        T_B_list: list len O_B, each (B, S_B, 3, 3)
        T_combined_nested: nested list [i][j] -> (B, S_A, S_B, 3, 3)
    """
    # normalize inputs
    if type(trans_func_A) is not list:
        trans_func_A = [trans_func_A]
    if type(trans_func_B) is not list:
        trans_func_B = [trans_func_B]

    O_A = len(trans_func_A)
    O_B = len(trans_func_B)
    B = x.shape[0]

    # domain handling
    if domain is None:
        domain_A = [None for _ in range(O_A)]
        domain_B = [None for _ in range(O_B)]
    else:
        # Expect domain to be (domain_A, domain_B)
        domain_A, domain_B = domain

        domain_A = [None for _ in range(O_A)] if domain_A is None else domain_A
        domain_B = [None for _ in range(O_B)] if domain_B is None else domain_B

    # prepare base T placeholders if user didn't supply T
    if T is None:
        T_A_bases = [TIdentity()((B, n_samples_A + 2 * extend), x.device, truncate=False)
                     for _ in range(O_A)]
        T_B_bases = [TIdentity()((B, n_samples_B + 2 * extend), x.device, truncate=False)
                     for _ in range(O_B)]
    else:
        # Expect T to be a tuple/list (T_A, T_B)
        T_A_bases, T_B_bases = T

    # Build orbit matrices for A and B using same logic as orbit_sampling
    T_A_list = []
    for i, func in enumerate(trans_func_A):
        # start from base T or identity shaped (B, samples, 3,3)
        Ta = T_A_bases[i] if T_A_bases is not None else TIdentity()((B, n_samples_A + 2 * extend), x.device, truncate=False)
        if Ta.shape[0] != B:
            # allow Ta to be already flattened (like in orbit_sampling) - try to reshape
            # but for simplicity assume Ta is (B, samples, 3,3)
            pass
        # apply each param/orbit entry
        for o, param_func in enumerate(func['orbit']):
            if domain_A[i][o] != 0.:
                # flatten, compute param list, tile, then apply matrix
                Ta = Ta.flatten(end_dim=1)
                param = param_func(n_samples_A, domain=domain_A[i][o], extend=extend, shift=0)
                param = param.tile((int(Ta.shape[0] / param.shape[0]), 1))
                Ta = func['matrix'](Ta, param.to(Ta.device))
                Ta = Ta.unflatten(0, (B, n_samples_A + 2 * extend))
        # final shape expected: (B, n_samples_A + 2*extend, 3,3)
        # we collapse the extend to produce exactly n_samples_A (same as orbit_sampling behavior)
        Ta = Ta[:, :n_samples_A, :, :]  # ensure S_A
        T_A_list.append(Ta)

    T_B_list = []
    for j, func in enumerate(trans_func_B):
        Tb = T_B_bases[j] if T_B_bases is not None else TIdentity()((B, n_samples_B + 2 * extend), x.device, truncate=False)
        for o, param_func in enumerate(func['orbit']):
            if domain_B[j][o] != 0.:
                Tb = Tb.flatten(end_dim=1)
                param = param_func(n_samples_B, domain=domain_B[j][o], extend=extend, shift=0)
                param = param.tile((int(Tb.shape[0] / param.shape[0]), 1))
                Tb = func['matrix'](Tb, param.to(Tb.device))
                Tb = Tb.unflatten(0, (B, n_samples_B + 2 * extend))
        Tb = Tb[:, :n_samples_B, :, :]
        T_B_list.append(Tb)

    # Now form all pairwise combinations T_combined for each (i,j)
    # T_A_list[i]: (B, S_A, 3, 3)
    # T_B_list[j]: (B, S_B, 3, 3)
    T_combined_nested = [[None for _ in range(O_B)] for _ in range(O_A)]
    # Also prepare a list of flattened combined matrices and a corresponding expanded x for resampling
    combined_mats = []
    reps_for_x = []  # list of (Oi_idx, Oj_idx, B, S_A, S_B) to reconstruct later (not strictly necessary)
    for i in range(O_A):
        for j in range(O_B):
            Ta = T_A_list[i]  # (B, S_A, 3,3)
            Tb = T_B_list[j]  # (B, S_B, 3,3)

            # expand to pairwise grid (B, S_A, S_B, 3,3)
            Ta_e = Ta[:, :, None, :, :].expand(-1, -1, Tb.shape[1], -1, -1)   # (B, S_A, S_B, 3,3)
            Tb_e = Tb[:, None, :, :, :].expand(-1, Ta.shape[1], -1, -1, -1)   # (B, S_A, S_B, 3,3)

            if order == 'AB':
                Tcomb = torch.matmul(Tb_e, Ta_e)  # apply A then B -> B @ A
            else:
                Tcomb = torch.matmul(Ta_e, Tb_e)  # apply B then A -> A @ B

            T_combined_nested[i][j] = Tcomb  # (B, S_A, S_B, 3,3)

            # flatten for resampling: (B * S_A * S_B, 3,3)
            combined_mats.append(Tcomb.reshape(-1, 3, 3))
            reps_for_x.append((i, j, Ta.shape[1], Tb.shape[1]))

    # Build the big x tensor repeated to match combined_mats
    # combined_mats_count = sum(B * S_A * S_B across all pairs) = (O_A * O_B * B * S_A * S_B)
    # We'll stack per-pair to avoid building a monstrous expand if memory limited; but here we'll vectorize:
    # Create x_expanded shaped (O_A, O_B, B, S_A, S_B, C, H, W)
    C, H, W = x.shape[1], x.shape[2], x.shape[3]
    # prepare an output container: fill later
    # Flatten approach: create full expanded x and full stacked mats
    # create list of x blocks matching each pair
    x_blocks = []
    for (i, j, S_A, S_B) in reps_for_x:
        # x shape (B, C, H, W) -> want (B * S_A * S_B, C, H, W)
        # Do repeat via unsqueeze and expand then flatten
        x_block = x[:, None, None].expand(B, S_A, S_B, C, H, W).reshape(-1, C, H, W)
        x_blocks.append(x_block)

    # concatenate all x_blocks and mats
    x_big = torch.cat(x_blocks, dim=0)  # (total, C, H, W)
    mats_big = torch.cat(combined_mats, dim=0).to(x_big.device).type(x_big.dtype)  # (total, 3, 3)

    # resample them all at once
    Tx_big = Resampling()(x_big, mats_big)  # (total, C, H, W)

    # Now unflatten / reshape back into nested structure and then to final shape:
    # iterate through reps_for_x to extract corresponding segments from Tx_big
    offset = 0
    # create nested output container for images per pair
    images_nested = [[None for _ in range(O_B)] for _ in range(O_A)]
    for idx, (i, j, S_A, S_B) in enumerate(reps_for_x):
        block_count = B * S_A * S_B
        block = Tx_big[offset: offset + block_count]  # (B*S_A*S_B, C, H, W)
        offset += block_count
        # reshape to (B, S_A, S_B, C, H, W)
        block = block.reshape(B, S_A, S_B, C, H, W)
        images_nested[i][j] = block

    # Now assemble final samples tensor (B, O_A, O_B, S_A, S_B, C, H, W)
    samples = torch.stack([torch.stack([images_nested[i][j] for j in range(O_B)], dim=1)  # shape (B, O_B, S_A, S_B, C, H, W)? careful
                           for i in range(O_A)], dim=1)
    # samples currently: (O_A, O_B, B, S_A, S_B, C, H, W)
    # rearrange to (B, O_A, O_B, S_A, S_B, C, H, W)
    samples = samples.permute(2, 0, 1, 3, 4, 5, 6, 7).contiguous()

    return samples, T_A_list, T_B_list, T_combined_nested

def zoom(image: torch.Tensor,
         location: torch.Tensor,
         patch_size: int = 224
         ) -> torch.Tensor:
    
    B, C, H, W = image.shape

    # normalise coordinates to [-1, 1]
    normalized_location_x = (location[:, 0] / (W - 1)) * 2 - 1
    normalized_location_y = (location[:, 1] / (H - 1)) * 2 - 1
    normalized_location = torch.stack((normalized_location_x, normalized_location_y), dim=-1)

    grid_x = torch.linspace(-1, 1, patch_size, device=image.device)
    grid_y = torch.linspace(-1, 1, patch_size, device=image.device)
    grid_base = torch.stack(torch.meshgrid(grid_x, grid_y, indexing='xy'), dim=-1) # (patch_size, patch_size, 2)

    scale_x = patch_size / W
    scale_y = patch_size / H

    grid_scaled_x = grid_base[:, :, 0] * scale_x
    grid_scaled_y = grid_base[:, :, 1] * scale_y
    grid_scaled = torch.stack((grid_scaled_x, grid_scaled_y), dim=-1) # (patch_size, patch_size, 2)

    final_grid = grid_scaled.unsqueeze(0).expand(B, -1, -1, -1) + normalized_location.view(B, 1, 1, 2)

    image = F.grid_sample(image, final_grid, mode='bicubic',
                         padding_mode='reflection', align_corners=False)
    image = torch.clamp(image, 0, 1) # bicubic might cause intensities to fall outside of [0,1]
    return image
