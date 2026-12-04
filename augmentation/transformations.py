import torch
import torch.nn as nn

from augmentation.utils import uniform_norm_grid
import torch.nn.functional as F


class AffineDeformation2d:
    def __init__(self, device="cuda:0"):
        self.device = device

    def build_affine_matrix(self, batch_size, params):
        """
        Return a affine transformation matrix
        size: size of input .size() method
        params: tuple of (s, o, a, z), where:
          s: sample scales  (bs, 2)
          o: sample offsets (bs, 2)
          a: sample angles  (bs, 1)
          z: sample shear   (bs, 2)
        """
        scale, offset, theta, shear = params
        ones = torch.ones(batch_size).float().to(self.device)

        # Scale
        Ms = torch.zeros([batch_size, 3, 3], device=self.device)
        Ms[:, 0, 0] = scale[:, 0]
        Ms[:, 1, 1] = scale[:, 1]
        Ms[:, 2, 2] = ones

        # Translation
        Mt = torch.zeros([batch_size, 3, 3], device=self.device)
        Mt[:, 0, 2] = offset[:, 0]
        Mt[:, 1, 2] = offset[:, 1]
        Mt[:, 0, 0] = ones
        Mt[:, 1, 1] = ones
        Mt[:, 2, 2] = ones

        # Rotation
        Mr = torch.zeros([batch_size, 3, 3], device=self.device)

        Mr[:, 0, 0] = torch.cos(theta[:, 0])
        Mr[:, 0, 1] = -torch.sin(theta[:, 0])
        Mr[:, 1, 0] = torch.sin(theta[:, 0])
        Mr[:, 1, 1] = torch.cos(theta[:, 0])
        Mr[:, 2, 2] = ones

        # Shear
        Mz = torch.zeros([batch_size, 3, 3], device=self.device)

        Mz[:, 0, 1] = shear[:, 0]
        Mz[:, 1, 0] = shear[:, 1]
        Mz[:, 0, 0] = ones
        Mz[:, 1, 1] = ones
        Mz[:, 2, 2] = ones

        M = torch.bmm(Mz, torch.bmm(Ms, torch.bmm(Mt, Mr)))
        return M

    def deform_img(self, img, params):
        Ma = self.build_affine_matrix(len(img), params)
        phi_inv = F.affine_grid(
            torch.inverse(Ma)[:, :2, :], img.size(), align_corners=False
        ).to(img.device)
        img_moved = F.grid_sample(
            img.to(img.device), grid=phi_inv, padding_mode="border", align_corners=False
        )

        return img_moved

    def deform_points(self, points, params):
        batch_size, num_points, dim = points.shape
        Ma = self.build_affine_matrix(batch_size, params)
        points = torch.cat(
            (points, torch.ones(batch_size, num_points, 1).to(self.device)), dim=-1
        )
        warp_points = torch.bmm(Ma[:, :2, :], points.permute(0, 2, 1)).permute(0, 2, 1)
        return warp_points

    def __call__(self, img, **kwargs):
        params = kwargs["params"]
        interp_mode = kwargs["interp_mode"]
        return self.deform_img(img, params)


class AffineTransform(nn.Module):
    """Affine transformations."""

    def __init__(
            self,
            matrix=None,
            inverse_matrix=None,
            dim=3,
    ):
        """
        Args:
            One of matrix or inverse_matrix must be provided
            dim: Dimensionality of the points (2 or 3)
        """
        super().__init__()
        self.dim = dim
        if matrix is not None and inverse_matrix is None:
            self.transform_matrix = matrix
            self.inverse_transform_matrix = torch.inverse(matrix)
        elif matrix is None and inverse_matrix is not None:
            self.inverse_transform_matrix = inverse_matrix
            self.transform_matrix = torch.inverse(inverse_matrix)
        else:
            raise ValueError("Only one of matrix or inverse_matrix should be provided")

    def _square(self, matrix):
        square = torch.eye(self.dim + 1)[None]
        square[:, : self.dim, : self.dim + 1] = matrix
        return square

    def affine_grid(self, grid_shape):
        """Create a grid of affine transformed coordinates with specified shape to be used in F.grid_sample().

        Args:
            grid_shape (bs, 1, H, W) or (bs, 1, H, W, D): Shape of the grid to create
            m_shape: (bs, 1, H, W) or (bs, 1, H, W, D): Resolution of moving image being interpolating

        Returns:
            transformed_grid (bs, 1, H, W, D, dim): Affine grid in [-1, 1] space
        """
        grid = uniform_norm_grid(grid_shape, dim=self.dim)

        # Flatten the grid to (N x dim) array of voxel coordinates
        grid_flat = (
            grid.reshape(-1, self.dim).unsqueeze(0).to(self.transform_matrix)
        )  # Add batch dimension

        moving_voxel_coords = self.get_inverse_transformed_points(grid_flat)

        transformed_grid = moving_voxel_coords.reshape(1, *grid_shape[2:], self.dim)

        return transformed_grid

    def get_flow_field(
            self,
            grid_shape,
            **kwargs,
    ):
        """
        If align_in_real_world_coords is False, we create the grid directly in [-1, 1] space.
        If align_in_real_world_coords is True, we assume the points are in voxel coordinates.
            Mathematically: y = A_f^-1 A A_m x = B x
            But, F.grid_sample requires the inverse: B^-1 = A_m^-1 A^-1 A_f
            Note that self.matrix already represents the inverse of A, because
            we register the fixed keypoints to moving keypoints in fit().

        Args:
            grid_shape (bs, 1, H, W, D): Shape of the grid to create
        """
        grid = self.affine_grid(grid_shape)
        # Flip because grid_sample expects 'xy' ordering.
        # See make_base_grid_5d() in https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/AffineGridGenerator.cpp
        return grid.flip(-1)

    def get_forward_transformed_points(self, points):
        """Transforms a set of points in moving space to fixed space using the fitted matrix.
        If align_in_real_world_coords is False, computes:
            p_f = A p_m.
        If align_in_real_world_coords is True, points must be in voxel coordinates, computes:
            p_f = A_f^-1 A A_m p_m.
        """
        batch_size, num_points, _ = points.shape
        transform_matrix = self.transform_matrix[:, :-1, :]

        # Convert to homogeneous coordinates
        ones = torch.ones(batch_size, num_points, 1).to(points.device)
        points = torch.cat([points, ones], dim=2)
        points = torch.bmm(transform_matrix, points.permute(0, 2, 1)).permute(0, 2, 1)

        return points

    def get_inverse_transformed_points(self, points):
        """Transforms a set of points in fixed space to moving space using the fitted matrix.
        If align_in_real_world_coords is False, computes:
            p_m = A p_f.
        If align_in_real_world_coords is True, points must be in voxel coordinates, computes:
            p_m = A_m^-1 A^-1 A_f p_f.
        """
        batch_size, num_points, _ = points.shape
        transform_matrix = self.inverse_transform_matrix[:, :-1, :]

        # Transform real-world coordinates to the moving image space using the registration affine
        # Convert to homogeneous coordinates
        ones = torch.ones(batch_size, num_points, 1).to(points.device)
        points = torch.cat([points, ones], dim=2)
        points = torch.bmm(transform_matrix, points.permute(0, 2, 1)).permute(0, 2, 1)

        return points


# Convenience functions
# code from keymorph
def random_affine_augment(
        img,
        seg=None,
        points=None,
        max_random_params=(0.2, 0.2, 3.1416, 0.1),
        scale_params=1,
        return_affine_matrix=False, ):
    """Randomly augment moving image. Optionally augments corresponding segmentation and keypoints.

    :param img: Moving image to augment (bs, nch, l, w) or (bs, nch, l, w, h)
    :param max_random_params: 4-tuple of floats, max value of each transformation for random augmentation.
    :param scale_params: If set, scales parameters by this value. Use for ramping up degree of augmnetation.
    """
    s, o, a, z = max_random_params
    s *= scale_params
    o *= scale_params
    a *= scale_params
    z *= scale_params
    if len(img.shape) == 4:
        scale = torch.FloatTensor(1, 2).uniform_(1 - s, 1 + s)
        offset = torch.FloatTensor(1, 2).uniform_(-o, o)
        theta = torch.FloatTensor(1, 1).uniform_(-a, a)
        shear = torch.FloatTensor(1, 2).uniform_(-z, z)
        augmenter = AffineDeformation2d(device=img.device)
    else:
        scale = torch.FloatTensor(1, 3).uniform_(1 - s, 1 + s)
        offset = torch.FloatTensor(1, 3).uniform_(-o, o)
        theta = torch.FloatTensor(1, 3).uniform_(-a, a)
        shear = torch.FloatTensor(1, 6).uniform_(-z, z)
        augmenter = AffineDeformation3d(device=img.device)

    params = (scale, offset, theta, shear)

    img = augmenter(img, params=params, interp_mode="bilinear")
    res = (img,)
    if seg is not None:
        seg = augmenter(seg, params=params, interp_mode="nearest")
        res += (seg,)
    if points is not None:
        points = augmenter.deform_points(points, params)
        res += (points,)
    if return_affine_matrix:
        res += (augmenter.build_affine_matrix(len(img), params),)
    return res[0] if len(res) == 1 else res
