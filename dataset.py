import pickle
import random

import numpy as np
import nibabel as nib
import torch


from augmentation.utils import align_img
from augmentation.transformations import AffineTransform

def load_vol(data_name, types="vol"):
    vol_data = None
    if data_name.endswith((".nii.gz", ".nii")):
        vol_data = nib.load(data_name).get_fdata()
    elif data_name.endswith(".pkl"):
        f = open(data_name, "rb")
        if types == "vol":
            vol_data = pickle.load(f)[0]
        else:
            vol_data = pickle.load(f)[1]
    elif data_name.endswith((".npz", ".npy")):
        vol_data = np.load(data_name)["vol_data"]
    else:
        assert "unkown files"

    return vol_data


def save_vol(data, data_name, affine=None):
    if affine is None:
        affine = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)

    nib.Nifti1Image(data, affine).to_filename(data_name)


def data_generator_brain(data, vol_shape=(160, 192, 224), batch_size=1):
    vol_len = len(data)
    ndims = len(vol_shape)

    zero_phi = np.zeros([batch_size, *vol_shape, ndims])
    while True:
        idx1 = random.randint(0, vol_len - 1)
        idx2 = random.randint(0, vol_len - 1)
        if idx1 == idx2:
            idx2 = (idx2 + 5) % vol_len

        moving_name = data[idx1]
        fixed_name = data[idx2]
        moving_image, fixed_image = load_vol(moving_name), load_vol(fixed_name)

        inputs = [moving_image.squeeze(), fixed_image.squeeze()]
        outputs = [fixed_image, zero_phi]

        yield inputs, outputs


def data_generator_brain_with_seg(data, data_seg, vol_shape=(160, 192, 224), batch_size=1):
    vol_len = len(data)
    ndims = len(vol_shape)

    zero_phi = np.zeros([batch_size, *vol_shape, ndims])
    while True:
        idx1 = random.randint(0, vol_len - 1)

        vol_name = data[idx1]
        seg_name = data_seg[idx1]
        image, segmentation = load_vol(vol_name), load_vol(seg_name)

        inputs = [image.squeeze(), segmentation.squeeze()]
        outputs = [image, zero_phi]

        yield inputs, outputs


def data_generator_lung(data, vol_shape=(160, 192, 224), batch_size=1):
    ndims = len(vol_shape)

    zero_phi = np.zeros([batch_size, *vol_shape, ndims])
    vols_list_all = []
    for idx in range(0, 10):
        _ = [name for name in data if "Case" + str(idx) in name]
        if len(_) > 0:
            vols_list_all.append(_)
    for vols_list in vols_list_all:
        print(vols_list)

    while True:
        idx0 = random.randint(0, len(vols_list_all) - 1)
        vols_list = vols_list_all[idx0]

        idx1 = random.randint(0, len(vols_list) - 1)
        idx2 = random.randint(0, len(vols_list) - 1)
        if idx1 == idx2:
            # idx2 = (idx2 + 5) % len(vols_list)
            continue

        moving_name = vols_list[idx1]
        fixed_name = vols_list[idx2]

        moving_image, fixed_image = load_vol(moving_name), load_vol(fixed_name)
        inputs = [moving_image.squeeze(), fixed_image.squeeze()]
        outputs = [fixed_image, zero_phi]

        yield inputs, outputs


class AffineDeformation3d:
    def __init__(self, device="cuda:0"):
        self.device = device

    def build_affine_matrix(self, batch_size, params):
        """
        Return a affine transformation matrix
        batch_size: size of batch
        params: tuple of torch.FloatTensor
          scales  (batch_size, 3)
          offsets (batch_size, 3)
          angles  (batch_size, 3)
          shear   (batch_size, 6)
        """
        scale, offset, theta, shear = params

        ones = torch.ones(batch_size).float().to(self.device)

        # Scaling
        Ms = torch.zeros([batch_size, 4, 4], device=self.device)
        Ms[:, 0, 0] = scale[:, 0]
        Ms[:, 1, 1] = scale[:, 1]
        Ms[:, 2, 2] = scale[:, 2]
        Ms[:, 3, 3] = ones

        # Translation
        Mt = torch.zeros([batch_size, 4, 4], device=self.device)
        Mt[:, 0, 3] = offset[:, 0]
        Mt[:, 1, 3] = offset[:, 1]
        Mt[:, 2, 3] = offset[:, 2]
        Mt[:, 0, 0] = ones
        Mt[:, 1, 1] = ones
        Mt[:, 2, 2] = ones
        Mt[:, 3, 3] = ones

        # Rotation
        dim1_matrix = torch.zeros([batch_size, 4, 4], device=self.device)
        dim2_matrix = torch.zeros([batch_size, 4, 4], device=self.device)
        dim3_matrix = torch.zeros([batch_size, 4, 4], device=self.device)

        dim1_matrix[:, 0, 0] = ones
        dim1_matrix[:, 1, 1] = torch.cos(theta[:, 0])
        dim1_matrix[:, 1, 2] = -torch.sin(theta[:, 0])
        dim1_matrix[:, 2, 1] = torch.sin(theta[:, 0])
        dim1_matrix[:, 2, 2] = torch.cos(theta[:, 0])
        dim1_matrix[:, 3, 3] = ones

        dim2_matrix[:, 0, 0] = torch.cos(theta[:, 1])
        dim2_matrix[:, 0, 2] = torch.sin(theta[:, 1])
        dim2_matrix[:, 1, 1] = ones
        dim2_matrix[:, 2, 0] = -torch.sin(theta[:, 1])
        dim2_matrix[:, 2, 2] = torch.cos(theta[:, 1])
        dim2_matrix[:, 3, 3] = ones

        dim3_matrix[:, 0, 0] = torch.cos(theta[:, 2])
        dim3_matrix[:, 0, 1] = -torch.sin(theta[:, 2])
        dim3_matrix[:, 1, 0] = torch.sin(theta[:, 2])
        dim3_matrix[:, 1, 1] = torch.cos(theta[:, 2])
        dim3_matrix[:, 2, 2] = ones
        dim3_matrix[:, 3, 3] = ones

        """Shear"""
        Mz = torch.zeros([batch_size, 4, 4], device=self.device)

        Mz[:, 0, 1] = shear[:, 0]
        Mz[:, 0, 2] = shear[:, 1]
        Mz[:, 1, 0] = shear[:, 2]
        Mz[:, 1, 2] = shear[:, 3]
        Mz[:, 2, 0] = shear[:, 4]
        Mz[:, 2, 1] = shear[:, 5]
        Mz[:, 0, 0] = ones
        Mz[:, 1, 1] = ones
        Mz[:, 2, 2] = ones
        Mz[:, 3, 3] = ones

        Mr = torch.bmm(dim3_matrix, torch.bmm(dim2_matrix, dim1_matrix))
        M = torch.bmm(Mz, torch.bmm(Ms, torch.bmm(Mt, Mr)))
        return M

    def deform_img(self, img, params, interp_mode="bilinear"):
        Ma = self.build_affine_matrix(len(img), params)
        phi_inv = AffineTransform(matrix=Ma).get_flow_field(img.size())
        return align_img(phi_inv, img, mode=interp_mode)

    def deform_points(self, points, params):
        Ma = self.build_affine_matrix(len(points), params)
        return AffineTransform(matrix=Ma).get_forward_transformed_points(points)

    def __call__(self, img, **kwargs):
        params = kwargs["params"]
        interp_mode = kwargs["interp_mode"]
        return self.deform_img(img, params, interp_mode)


# Convenience functions
# code from keymorph
def random_affine_augment(
        img,
        seg=None,
        points=None,
        max_random_params=(0.2, 0.2, 3.1416, 0.1),
        scale_params=1,
        return_affine_matrix=False, return_affine_params=False):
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
    if return_affine_params:
        res += (params,)
    return res[0] if len(res) == 1 else res


