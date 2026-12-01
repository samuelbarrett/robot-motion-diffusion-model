"""
Forward kinematics of SMPL+H model, specifically for Sota motion retargeting.
"""
from typing import NamedTuple
from functools import lru_cache
import numpy as np
import torch
from torch import Tensor

from utils.rotation_conversions import axis_angle_to_matrix

SMPL_JOINT_NAMES = [
    'pelvis',
    'left_hip',
    'right_hip',
    'spine1',
    'left_knee',
    'right_knee',
    'spine2',
    'left_ankle',
    'right_ankle',
    'spine3',
    'left_foot',
    'right_foot',
    'neck',
    'left_collar',
    'right_collar',
    'head',
    'left_shoulder',
    'right_shoulder',
    'left_elbow',
    'right_elbow',
    'left_wrist',
    'right_wrist',
]

SMPL_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)

SMPL_PELVIS, SMPL_SPINE3, SMPL_HEAD = 0, 9, 15
SMPL_L_SHOULDER, SMPL_L_ELBOW, SMPL_L_WRIST = 16, 18, 20
SMPL_R_SHOULDER, SMPL_R_ELBOW, SMPL_R_WRIST = 17, 19, 21

class AmassSequence(NamedTuple):
    poses: np.ndarray  # [T, 22, 3] axis angle
    trans: np.ndarray  # [T, 3]
    betas: np.ndarray  # [16]
    gender: str
    fps: float
    
class SmplPose(NamedTuple):
    rotations: Tensor # [..., 22, 3, 3] world rotation of each joint
    positions: Tensor # [..., 22, 3] world position of each joint
    
def load_amass(path) -> AmassSequence:
    """
    Load an AMASS sequence from a .npz file.
    path (str): Path to the .npz file.
    """
    data = np.load(path, allow_pickle=True)
    gender = data['gender'].item()
    if isinstance(gender, bytes):
        gender = gender.decode('utf-8')
    poses = data['poses'][:, :66].reshape(-1, 22, 3)  # [T, 22, 3]
    return AmassSequence(
        poses=poses,
        betas=data['betas'],
        trans=data['trans'],
        gender=gender,
        fps=float(data['mocap_framerate'])
    )
    
@lru_cache(maxsize=3)
def _load_body_model(gender, model_dir="body_models/smplh"):
    """
    Load the SMPL+H body model for a given gender.
    gender (str): 'male', 'female', or 'neutral'.
    model_dir (str): Directory containing the SMPL+H model files.
    Returns:
        v_template (np.ndarray): The template mesh vertices.
        shapedirs (np.ndarray): The body shape parameters (affect model height, width, etc.)
        J_regressor (np.ndarray): The joint regressor i.e., weighted average of mesh vertices to compute joint locations.
    """
    model = np.load(f"{model_dir}/{gender}/model.npz", allow_pickle=True)
    return model['v_template'], model['shapedirs'], model['J_regressor']

def rest_offsets(betas, gender, model_dir="body_models/smplh") -> np.ndarray:
    """
    Compute and return the skeleton of the SMPL+H model in the rest pose (t-pose) given shape parameters (betas).
    Only keep the 22 joints we need for motion retargeting (SMPL_JOINT_NAMES).
    """
    if gender not in ['male', 'female', 'neutral']:
        gender = 'neutral'
    template_t_pose, shapedirs, J_regressor = _load_body_model(gender, model_dir)
    num_betas_to_use = min(len(betas), shapedirs.shape[-1])
    t_pose_mesh = template_t_pose + shapedirs[..., :num_betas_to_use] @ betas[:num_betas_to_use] # [6890, 3]
    joints = (J_regressor @ t_pose_mesh)[:22] # [22, 3]
    t_pose_skeleton = joints - joints[list(SMPL_PARENTS)] # get parent-relative offsets from absolute joint positions
    t_pose_skeleton[0] = 0 # overwrite pelvis since parent index is -1 (i.e., garbage value)
    return t_pose_skeleton

def smpl_forward_k(poses: Tensor, offsets, trans: Tensor | None = None) -> SmplPose:
    """
    Forward kinematics of a pose in the SMPL+H model. Only the parts relevant to motion retargeting for Sota are computed (hands, head)
    """
    local = axis_angle_to_matrix(poses)
    offsets = torch.as_tensor(offsets, dtype=poses.dtype, device=poses.device)
    
    rotation = [local[..., 0, :, :]] # root rotation
    position = [torch.zeros_like(poses[..., 0, :3]) if trans is None else trans]
    
    for i in range(1, 22):
        # iterate through each joint to compute world position and rotation
        rotation.append(rotation[SMPL_PARENTS[i]] @ local[..., i, :, :])
        position.append(position[SMPL_PARENTS[i]] + (rotation[SMPL_PARENTS[i]] @ offsets[i][..., None])[..., 0])
    
    return SmplPose(rotations=torch.stack(rotation, dim=-3), positions=torch.stack(position, dim=-2))