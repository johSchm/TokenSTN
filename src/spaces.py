from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
import torchvision
import copy
from enum import Enum
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Self, Callable


def identity(batch_size=1, device='cuda', truncate=False):
    if type(batch_size) is tuple:
        i = torch.eye(3).to(device)
        for size in batch_size:
            i = i.unsqueeze(0).expand(size, *i.shape)
    else:
        i = torch.eye(3)[None].expand(batch_size, 3, 3).to(device)
    if truncate:
        return i[:, :2, :2]
    return i


class Spaces(Enum):
    CARTESIAN = 'cartesian',
    LOG_POLAR = 'log-polar',
    POLAR = 'polar'


class CoordinateSpace:
    """
    Objects of this class represent coordinate spaces (finite coordinate grids).
    This means, the user can manipulate affine grids (1 x H x W x 2) (so-called mesh-grids) and sample (batched) signals from them.
    Note, the first dimension is a default dummy dimension for a potential batch dimension.

    space (str): The coordinate space to be used.
                - `cartesian`: Vanilla linear Cartesian space.
                - `polar`: The polar space.
                - `log-polar`: The log-polar space.
    rotate (float | torch.Tensor): CAUTION: This works only as expected together with `inverse=True`.
                                           As this roll also affects all subsequent transformations,
                                           its only reasonable at the very last `transform` call.
                                  The rotation by `[-1,1] * pi` is applied.
                                  This adds the bias `rotate * pi` to the coordinate grid.
                                  This essentially rolls the coordinates along the angular axis by the bias.
                                  Note that, this can also be done explicitly if desired see `polar_rotate`.
    T (torch.Tensor): An affine transformation matrix (B x 2 x 3) to act on the grid.
                      Note, this makes only in very limited use-cases sense.
                      This is the case, when `origin` (translate), `rotate`, and `radius` (scale) are not sufficient.
    inverse (bool): [(log)-polar only] Whether to inverse the grid.
                    For instance, this applies a polar to Cartesian mapping when a space = `polar`.
    origin (tuple | torch.Tensor): [(log)-polar only] The origin of the grid.
                                   This translates the center of the (log)-polar transform by the provided bias.
                                   As around this origin the radius is used, the resulting image is translated by the same offset.
    """

    def __init__(self,
                 height: Optional[int] = None,
                 width: Optional[int] = None,
                 grid: Optional[torch.Tensor] = None,
                 space = Spaces.CARTESIAN,
                 clamp: bool = False,
                 device: torch.device = torch.device('cpu'),
                 dtype: torch.dtype = torch.float32
                 ):
        """
        Initialize the affine coordinate grid (which can be manipulated from here on).

        Args:
            grid (torch.Tensor): Pass the coordinate directly or use `height` and `width` to specify the grid size.
            height (int): Height of the grid.
            width (int): Width of the grid.
            space (str): The coordinate space to start with.
            clamp (bool): Whether to clamp the sampled images to [0,1].
            device (torch.device): Device used for computation.
        """
        self.device = device
        self.clamp = clamp
        self.dtype = dtype

        if grid is None:
            width = width if width is not None else height
            assert height > 0 or width > 0, "Sizes need to be larger than 0."
            assert height == width, "This version assumes height = width."
            self.resolution = height
            self.radius = self.resolution // 2
            self.grid = self._create_grid(self.resolution)
        else:
            self.resolution = grid.shape[-2]
            self.radius = self.resolution // 2
            self.grid = grid # .clone() # .detach() # TODO

        self.grid = self.grid.to(self.device, dtype=self.dtype)

        # memory for the last applied transformation to enable `inverse` calls
        # this allows us to determine if this is the first call with a (log)-polar transformation request
        # this can be verified online using `torch.isclose(self.grid.sum(-1).max(), torch.tensor(2.)).bool()`
        self._last = space
        self._is_first = True

        # actually at `torch.tensor([0., 0.], device=self.grid.device)[None]`
        self.origin = None

        # This class-global variable is used when using `plot` in `transform`.
        # As this is only the case for show-casing or debugging, users need to manually set this variable.
        self.test_image = None

    def _create_grid(self,
                     resolution: Optional[int] = None,
                     coordinates: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                     ) -> torch.Tensor:
        """
        Creates a latent grid (not overwriting the initial `self.grid`).

        Args:
            resolution (int): EITHER, PRIO: Resolution of the grid.
            coordinates (torch.Tensor, torch.Tensor): OR: Coordinates of the grid.

        Returns:
            The latent grid (B x H x W x 2) with B=1 if not specified in `coordinates`.
            The coordinates are swapped as usual for computer vision axes (see return line).
        """
        if resolution is not None:
            h_indices = torch.linspace(-self.radius, self.radius, resolution) / self.radius
            w_indices = torch.linspace(-self.radius, self.radius, resolution) / self.radius
            coordinates = torch.meshgrid(h_indices, w_indices, indexing='ij')
            coordinates = (coordinates[0][None], coordinates[1][None])
        elif coordinates is not None:
            # reshape both into their max batch size
            max_batch_size = max(coordinates[0].size(0), coordinates[1].size(0))
            if max_batch_size > 1:
                coordinates = (
                    coordinates[0].repeat(max_batch_size - coordinates[0].size(0) + 1, 1, 1),
                    coordinates[1].repeat(max_batch_size - coordinates[1].size(0) + 1, 1, 1)
                )
        else:
            raise ValueError('Either `resolution` or `coordinates` must be specified.')
        return torch.stack([coordinates[1], coordinates[0]], dim=-1).to(self.device, dtype=self.dtype)

    def _change_origin(self,
                       origin: torch.Tensor | Tuple = (0., 0.),
                       invert_directions: bool = False,
                       ) -> torch.Tensor:
        """
        Changes the origin of the grid.

        Args:
            origin: The new origin [-1, 1] of the grid.
                    The default (0, 0) does not change the origin.
                    If the type is a tuple, the same origin is applied to the entire batch.
                    If the type is a torch.Tensor, the origins are applied pre batch element.

        Returns:
            The grid (H x W x 2) with the new origin.
        """
        if origin is None:
            return self.grid
        origin = torch.tensor(origin, dtype=self.dtype) if type(origin) is tuple else origin
        origin = origin[None] if origin.ndim == 1 else origin
        origin = -origin if invert_directions else origin
        self.origin = origin.to(self.device) #.clone() # TODO
        return self.grid + self.origin[:, None, None]

    def _interpolate(self,
                     resolution: int,
                     ) -> torch.Tensor:
        """
        Interpolate the grid according to the given resolution.

        Args:
            resolution (int): The new resolution of the grid.

        Returns:
            The interpolated grid (B x H x W x 2).
        """
        return F.interpolate(self.grid.permute((0, 3, 1, 2)).to(dtype=self.dtype),
                             size=(resolution, resolution),
                             mode='bicubic').permute((0, 2, 3, 1))

    def fake(self,
             space = Spaces.CARTESIAN
             ) -> Self:
        """
        Fakes the current space.

        Args:
            space (Transformation): Target space.

        Returns:
            Itself.
        """
        self._last = space
        return self

    def polar(self,
              radius: Optional[int | torch.Tensor] = None,
              origin: Optional[torch.Tensor | Tuple] = None,
              rotate: float | torch.Tensor = 0.,
              ) -> Self:
        """
        Computes the polar transform.

        Args:
            radius (int | torch.Tensor): Radius of the polar transform.
            origin (torch.Tensor | Tuple): Origin of the polar transform.
            rotate (float | torch.Tensor): Angle offset of the polar transform.

        Returns:
            Itself.
        """
        radius, origin, rotate = self._transformation_param_prepare(radius, origin, rotate)
        if origin is not None:
            # invert directions if this is not the first polar call
            self.grid = self._change_origin(origin, invert_directions=not self._is_first)
        # compute the angle for each vector in Cartesian space
        new_x = -torch.atan2(self.grid[..., 1], self.grid[..., 0]) / torch.pi + torch.pi * rotate
        # compute the magnitudes using the Euclidean distance
        magnitude = (self.grid[..., 0] ** 2 + self.grid[..., 1] ** 2) ** 0.5
        new_y = 2 * magnitude / radius - 1
        # swapping x and y is required as the Torch convention is different
        # from the Computer Vision convention of axis alignment (x and y are swapped)
        self.grid = self._create_grid(coordinates=(new_x, new_y))
        self._last = Spaces.POLAR
        self._is_first = False
        return self

    def log_polar(self,
                  radius: Optional[int | torch.Tensor] = None,
                  origin: Optional[torch.Tensor | Tuple] = None,
                  rotate: Optional[float | torch.Tensor] = None,
                  ) -> Self:
        """
        Computes the log-polar transform.

        Args:
            radius (int | torch.Tensor): Radius of the log-polar transform.
            rotate (float | torch.Tensor): Angle offset of the log-polar transform.

        Returns:
            Itself.
        """
        radius, origin, rotate = self._transformation_param_prepare(radius, origin, rotate)
        if origin is not None:
            # invert directions if this is not the first polar call
            self.grid = self._change_origin(origin, invert_directions=not self._is_first)
        # compute the angle for each vector in Cartesian space
        new_x = -torch.atan2(self.grid[..., 1], self.grid[..., 0]) / torch.pi
        if rotate is not None:
            new_x = (new_x + 1. + rotate) % 2. - 1.
        # compute the magnitudes using the Euclidean distance
        magnitude = (self.grid[..., 0] ** 2 + self.grid[..., 1] ** 2) ** 0.5
        new_y = 2 * torch.log1p(magnitude * radius) / torch.log1p(radius) - 1
        # swapping x and y is required as the Torch convention is different
        # from the Computer Vision convention of axis alignment (x and y are swapped)
        self.grid = self._create_grid(coordinates=(new_x, new_y))
        self._last = Spaces.LOG_POLAR
        self._is_first = False
        return self

    def inverse(self,
                radius: Optional[int | torch.Tensor] = None,
                origin: Optional[torch.Tensor | Tuple] = None,
                rotate: float | torch.Tensor = 0.,
                scale: Optional[float | torch.Tensor] = 1.
                ) -> Self:
        """
        Inverts the (log)-polar transform.

        Args:
            radius (int | torch.Tensor): Radius of the inverse transform.
            rotate (float | torch.Tensor): Angle offset of the inverse transform.

        Returns:
            Itself.
        """
        radius, origin, rotate, radius_max = self._transformation_param_prepare(radius, origin, rotate,
                                                                                return_radius_max=True)
        # TODO this was originally required but it causes unintended rotations when just using origin
        # if origin is not None and self._is_first:
        #     self.grid = self._change_origin(origin, invert_directions=False)
        # compute normalised magnitudes [0,1], i.e. radii
        # magnitudes are positive, hence the grid [-1,1] is mapped to [0,1]
        if self._last == Spaces.LOG_POLAR:
            # TODO move this scaling to param_prepare + implement for polar
            scale = (torch.tensor(scale, device=self.device) if type(scale) is float else scale).view(-1, 1, 1)
            scaled_log_radius = ((self.grid[..., 0] + 1) / 2) * torch.log(radius) * scale
            # Convert back to linear scale
            magnitude = torch.exp(scaled_log_radius) / radius_max
            # exp[ (x + 1) * log(r) / 2 ] / r_max
            # magnitude = (radius ** ((self.grid[..., 0] + 1) / 2)) / radius_max
        elif self._last == Spaces.POLAR:
            # ((x + 1) * r / 2) / r_max
            magnitude = ((self.grid[..., 0] + 1) * radius / 2) / radius_max
        else:
            raise ValueError("Unknown transform to invert. Possible values: POLAR, LOG_POLAR.")
        # magnitude *= scale
        # angles are defined linearly (by pi weighting) along the y-axis
        angle = torch.pi * self.grid[..., 1] + torch.pi * rotate
        # [0,1] * [-1, 1] = [-1, 1]
        new_x = magnitude * torch.cos(angle + torch.pi / 2)
        new_y = magnitude * torch.sin(angle + torch.pi / 2)
        # swapping x and y is required as the Torch convention is different
        # from the Computer Vision convention of axis alignment (x and y are swapped)
        self.grid = self._create_grid(coordinates=(new_x, new_y))
        if origin is not None and self._is_first:
            self.grid = self._change_origin(origin, invert_directions=False)
        self._last = Spaces.CARTESIAN
        self._is_first = False
        return self

    def _transformation_param_prepare(self,
                                      radius: Optional[int | torch.Tensor] = None,
                                      origin: Optional[torch.Tensor | Tuple] = None,
                                      rotate: float | torch.Tensor = 0.,
                                      return_radius_max: bool = False
                                      ) -> (Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
                                          | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        if type(radius) is not torch.Tensor:
            radius = torch.tensor(self.resolution // 2 if radius is None else radius, dtype=self.dtype)
        radius = radius.view(-1, 1, 1).to(self.device, dtype=self.dtype)  # batch x 1 x 1 to match grid
        if rotate is not None:
            if type(rotate) is float:
                rotate = torch.tensor(rotate, dtype=self.dtype)
            rotate = rotate.view(-1, 1, 1).to(self.device, dtype=self.dtype)   # batch x 1 x 1 to match grid
        if origin is not None:
            # TODO changing cuda devices causes data disruption
            # hotfix: ensure origin is on the right device on method call
            origin = origin.to(self.device, dtype=self.dtype)
        else:
            origin = self.origin
        if not return_radius_max:
            return radius, origin, rotate
        radius_max = torch.tensor(self.resolution // 2, dtype=self.dtype, device=self.device)
        return radius, origin, rotate, radius_max

    def sample(self,
               img: torch.Tensor,
               smoothing: bool = False,
               latent_resolution: Optional[int] = None,
               resolution: Optional[int] = None,
               standardisation: Optional[Tuple[float, float, float]] = None
               ) -> torch.Tensor:
        """
        This function re-samples the image `img` using the coordinate `grid`.

        Args:
            img (torch.Tensor): The image to be sampled.
                                Internally, this processes batched signals.
                                Hence, single images are pseudo-batched (`dummy_batch`)
            smoothing (bool): Whether to smooth the image using a smoothing kernel.
            resolution (int): The new resolution of the grid.
            latent_resolution (int): [latent_resolution <= resolution]
                                     For more efficient grid-sampling with reduced memory costs.

        Returns:
            The re-sampled image (B x C x H x W).
        """
        dummy_batch = img.ndim == 3
        img = img[None] if dummy_batch else img
        # resize to the target resolution
        if latent_resolution is not None:
            self.grid = self._interpolate(latent_resolution)
        elif resolution is not None:
            self.grid = self._interpolate(resolution)
        # de-normalise (i.e., remove standardisation)
        if standardisation is not None:
            img = img * standardisation[1] + standardisation[0]
        # grid values in range [-1, 1], then resample with interpolation
        # align_corners=True ensures that the grid aligns properly, avoiding artifacts that can affect gradients
        #                    and gets rid of black line at 0 degree
        # TODO change to bicubic
        if latent_resolution is not None:
            img = F.interpolate(img, size=(latent_resolution, latent_resolution), mode='bilinear')
            resolution = img.shape[-1] if resolution is None else resolution
        img = F.grid_sample(
            img.to(dtype=self.dtype),
            # [H x W x 2] -> [B x H x W x 2]
            self.grid.repeat(img.shape[0], 1, 1, 1) if self.grid.shape[0] != img.shape[0] else self.grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        )
        if latent_resolution is not None:
            img = F.interpolate(img, size=(resolution, resolution), mode='bilinear')
        # normalise (i.e., add standardisation)
        if standardisation is not None:
            img = (img - standardisation[0]) / standardisation[1]
        if smoothing:
            img = torchvision.transforms.functional.gaussian_blur(
                img, kernel_size=(3, 3), sigma=0.5)
        # due to interpolation it can happen that some values fall slightly outside the domain of [0,1]
        if self.clamp: img = torch.clamp(img, min=0., max=1.)
        img = img.float()
        return img[0] if dummy_batch else img

    def normalise(self,
                  min: Optional[float | tuple | torch.Tensor] = None,
                  max: Optional[float | tuple | torch.Tensor] = None,
                  ) -> Self:
        """
        This normalises the grid to [-1,1].
        This removes any spatial biases (like shifts through origin modifications).

        Returns:
            Itself.
        """
        if min is not None:
            if type(min) is float:
                min = (min, min)
        else:
            min = (self.grid[..., 0].min(), self.grid[..., 1].min())
        if max is not None:
            if type(max) is float:
                max = (max, max)
        else:
            max = (self.grid[..., 0].max(), self.grid[..., 1].max())
        self.grid[..., 0] = 2 * (self.grid[..., 0] - min[0]) / (max[0] - min[0]) - 1
        self.grid[..., 1] = 2 * (self.grid[..., 1] - min[1]) / (max[1] - min[1]) - 1
        return self

    def clear(self
              ) -> Self:
        """
        This clears the modified grid.

        Returns:
            Itself.
        """
        self.__init__(height=self.resolution, space=self._last, 
                      device=self.device, dtype=self.dtype, clamp=self.clamp)
        return self

    def clone(self
              ) -> Self:
        """
        Copies (clones) the object.

        Returns:
            Itself.
        """
        return copy.deepcopy(self)

    def plot(self,
             image: Optional[torch.Tensor] = None,
             logger: Optional[Callable] = None,
             name: str = 'coordinate space',
             batch_idx: int = 0,
             trajectory: Optional[np.array] = None
             ) -> Self:
        """
        This exports the grid as a matplotlib figure.

        Args:
            image (torch.Tensor): The image (B x C x H x W) to be plotted, with `B` to match grid's batch dimension.
                                  If None, `self.test_image` is used. If this is None, too, an error is thrown.
            logger: Optional callable to log the figure.
            name (str): The name of the figure.
            batch_idx (int): The index of the batch dimension.

        Returns:
            Itself.
        """
        image = self.test_image if image is None else image
        image = image[None].tile((self.grid.shape[0], 1, 1, 1)) if image.ndim == 3 else image

        fig, axs = plt.subplots(1, 4, figsize=(8, 2), layout='constrained')

        axs[0].imshow(image[batch_idx].permute((1, 2, 0)).detach().cpu(), cmap='gray')
        axs[0].set_title(r'$\text{original image}$')
        axs[1].imshow(self.sample(image)[batch_idx].permute((1, 2, 0)).detach().cpu(), cmap='gray')
        axs[1].set_title(r'$\text{sampled image}$')
        im = axs[2].imshow(self.grid[batch_idx, ..., 0].detach().cpu(), cmap='coolwarm', vmin=-1, vmax=1)
        axs[2].set_title(r'$\text{coordinate 0}$')
        axs[3].imshow(self.grid[batch_idx, ..., 1].detach().cpu(), cmap='coolwarm', vmin=-1, vmax=1)
        axs[3].set_title(r'$\text{coordinate 1}$')

        cbar = plt.colorbar(im, ax=axs, orientation='vertical', aspect=15)
        cbar.set_ticks([-1, 0, 1])
        cbar.set_ticklabels(['-1', '0', '1'])
        cbar.outline.set_visible(False)

        if self.origin is not None:
            point = self.origin[batch_idx] if self.origin.ndim == 2 else self.origin
            point = point * self.resolution / 2 + self.resolution / 2
            point = point.detach().cpu()
            axs[0].scatter([point[0]], [point[1]], c='red', s=50, linewidths=3, marker='x')

        for ax in axs.flat:
            ax.axis('off')
            ax.grid(False)
            
        if trajectory is not None:
            axs[2].plot(trajectory[:, 1], trajectory[:, 0], 'k-', linewidth=2)
            axs[3].plot(trajectory[:, 1], trajectory[:, 0], 'k-', linewidth=2)
            axs[4].plot(trajectory[:, 1], trajectory[:, 0], 'r-', linewidth=2)

        if logger is not None:
            logger({name: fig})
            plt.close(fig)
        else:
            plt.show(fig)

        return self

    def transform(self,
                  T: Optional[torch.Tensor] = None,
                  ) -> Self:
        """
        Allows to apply affine transformation on the coordinate grid.

        Args:
            T (torch.Tensor): An affine transformation matrix (B x 2 x 3) to act on the grid.

        Returns:
            The transformed grid.
        """
        T = T if T is not None else identity(truncate=True)
        self.grid = self.grid.expand(T.shape[0], -1, -1, -1) if T.shape[0] != self.grid.shape[0] else self.grid
        ones = torch.ones((self.grid.shape[0], self.grid.shape[1], self.grid.shape[2], 1), device=self.device)
        grid_homogeneous = torch.cat([self.grid, ones], dim=-1)
        self.grid = torch.bmm(grid_homogeneous.view(self.grid.shape[0], -1, 3), T.to(self.device))[..., :2].view(self.grid.shape)
        return self
    
    def zoom(self,
             zoom_level: torch.Tensor,
             zoom_location: torch.Tensor
             ) -> Self:
        """
        Applies zoom transformation to the coordinate grid.
        Zooming in is achieved for zoom_level > 0, where zoom_level [0, 1] controls the zoom intensity.
        zoom_level = 0 means no zoom. zoom_level close to 1 means high zoom-in.

        Args:
            zoom_level (torch.Tensor): Zoom level in range [0, 1] of shape (B,). 0 means no zoom, 1 means max zoom.
            zoom_location (torch.Tensor): The location to zoom to, in normalized coordinates [-1, 1] of shape (B, 2).

        Returns:
            Itself.
        """
        # assert torch.all(zoom_level >= 0) and torch.all(zoom_level <= 1), "Zoom level must be in range [0, 1]."
        # assert zoom_location.ndim == 2 and zoom_location.shape[1] == 2, "zoom_location must be of shape (B, 2)."
        # assert zoom_level.ndim == 1 and zoom_level.shape[0] == zoom_location.shape[0], "zoom_level must be of shape (B,) and batch size must match zoom_location."

        # epsilon = 1e-5  # to avoid division by zero when zoom_level is 1
        # scale_factor = 1 / (1 - zoom_level + epsilon)
        scale_factor = zoom_level

        # Ensure tensors are on the correct device and dtype
        scale_factor = scale_factor.to(self.device, dtype=self.dtype).view(-1, 1, 1, 1) # (B, 1, 1, 1)
        zoom_location = zoom_location.to(self.device, dtype=self.dtype).view(-1, 1, 1, 2) # (B, 1, 1, 2)

        # Apply zoom transformation - broadcasted operation
        self.grid = (self.grid * scale_factor) + zoom_location
        return self


class PolarTransform(torch.nn.Module):
    """
    A torchvision-compatible transform that applies polar coordinate transformation.
    """
    
    def __init__(self,
                 log: bool = False,
                 device: torch.device = torch.device('cpu'),
                 **kwargs):
        super().__init__()  # IMPORTANT: Required for torch.nn.Module
        self.log = log
        self.device = device
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Apply polar transform to image.
        
        Args:
            img (torch.Tensor): Image tensor of shape (C, H, W) or (H, W).
            
        Returns:
            torch.Tensor: Transformed image of same shape as input.
        """
        if img.ndim == 2:
            img = img.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        img = img.to(self.device)

        cs = CoordinateSpace(
            img.shape[-1], 
            space=Spaces.LOG_POLAR if self.log else Spaces.POLAR, 
            device=img.device, 
            dtype=torch.float32
        )
        output = cs.inverse().sample(img)

        output = output.to('cpu') if self.device.type == 'cuda' else output
        if squeeze_output:
            output = output.squeeze(0)
        
        return output  # Return only the image, not the label

    