"""
Kinematics utilties for the Sota robot.
These implementations are based on existing Sota kinematics code:
https://github.com/youngmb/sota_thinserver/tree/main/src/sota/tools
and use helper functions written by MDM authors in rotation_conversions.py.
"""

import sys
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from utils.rotation_conversions import _axis_angle_rotation

JOINT_NAMES = ["body_yaw", "l_shoulder", "l_elbow", "r_shoulder", "r_elbow", "head_yaw", "head_roll", "head_pitch"]
BODY_YAW, L_SHOULDER, L_ELBOW, R_SHOULDER, R_ELBOW, HEAD_YAW, HEAD_ROLL, HEAD_PITCH = range(8)

JOINT_RANGES = {
    BODY_YAW: (-1.077363736, 1.077363736),
    L_SHOULDER: (-2.617993878, 1.745329252),
    L_ELBOW: (-1.745329252, 1.221730476),
    R_SHOULDER: (-1.745329252, 2.617993878),
    R_ELBOW: (-1.221730476, 1.745329252),
    HEAD_YAW: (-1.495996502, 1.495996502),
    HEAD_PITCH: (-0.3219178, 0.1457925),
    HEAD_ROLL: (-0.3962818, 0.3962818),
}

JOINT_POSITIONS = {
    "body_to_base": (0, 0, 0.005),
    "neck_to_body": (0, 0, 0.19),
    "head_roll_to_neck": (0, 0, 0),
    "head_pitch_to_headroll": (0, 0, 0),
    "r_shoulder_to_body": (-0.039, 0, 0.1415),
    "l_shoulder_to_body": (0.039, 0, 0.1415),
}

JOINT_AXES = {
    "r_elbow": (-0.6258053, .329192519, 0.707106769),
    "l_elbow": (0.6258053, .329192519, 0.707106769)
}

ARM_LENGTH = 0.064 # meters
L_ELBOW_OFFSET = np.array([0.0225, -0.03897, 0])
R_ELBOW_OFFSET = np.array([-0.0225, -0.03897, 0])

L_SHOULDER_DIR = L_ELBOW_OFFSET / np.linalg.norm(L_ELBOW_OFFSET) # shoulder to elbow vectors
R_SHOULDER_DIR = R_ELBOW_OFFSET / np.linalg.norm(R_ELBOW_OFFSET)
L_HAND_OFFSET = ARM_LENGTH * L_SHOULDER_DIR
R_HAND_OFFSET = ARM_LENGTH * R_SHOULDER_DIR

# Joints that move each end effector, in Jacobian column order (Java Frames.FrameKeys)
CHAINS = {
    "l_hand": (BODY_YAW, L_SHOULDER, L_ELBOW),
    "r_hand": (BODY_YAW, R_SHOULDER, R_ELBOW),
    "head": (BODY_YAW, HEAD_YAW, HEAD_ROLL, HEAD_PITCH),
}

# For each joint, store the SotaFrame field whose origin is the joint's pivot, and the joint's rotation axis expressed in that frame.
JOINT_PIVOTS = {
    BODY_YAW: ("body", (0, 0, 1)),
    HEAD_YAW: ("neck", (0, 0, 1)),
    HEAD_ROLL: ("neck", (0, 1, 0)),
    HEAD_PITCH: ("head", (1, 0, 0)),
    L_SHOULDER: ("l_shoulder", (-1, 0, 0)),
    R_SHOULDER: ("r_shoulder", (1, 0, 0)),
    L_ELBOW: ("l_elbow", tuple(np.asarray(JOINT_AXES["l_elbow"]) / np.linalg.norm(JOINT_AXES["l_elbow"]))),
    R_ELBOW: ("r_elbow", tuple(np.asarray(JOINT_AXES["r_elbow"]) / np.linalg.norm(JOINT_AXES["r_elbow"]))),
}


class SotaFrame(NamedTuple):
    body: Tensor
    neck: Tensor
    head: Tensor
    l_shoulder: Tensor
    l_elbow: Tensor
    l_hand: Tensor
    r_shoulder: Tensor
    r_elbow: Tensor
    r_hand: Tensor
        
def rot_x(theta: Tensor) -> Tensor:
    return _axis_angle_rotation("X", theta)

def rot_y(theta: Tensor) -> Tensor:
    return _axis_angle_rotation("Y", theta)

def rot_z(theta: Tensor) -> Tensor:
    return _axis_angle_rotation("Z", theta)

def position(T: Tensor) -> Tensor:
    """
    Return the position vector from a homogeneous transformation matrix.
    T: [..., 4, 4] homogeneous transformation matrix
    Returns: [..., 3] position vector
    """
    return T[..., :3, 3]

def rotation(T: Tensor) -> Tensor:
    """
    Return the rotation matrix from a homogeneous transformation matrix.
    T: [..., 4, 4] homogeneous transformation matrix
    Returns: [..., 3, 3] rotation matrix
    """
    return T[..., :3, :3]

def head_look_dir(frame: SotaFrame) -> Tensor:
    """
    Return the look direction of the head
    returns: [..., 3] look direction vector (-y axis relative to head frame)
    """
    return -rotation(frame.head)[..., :, 1]

def hand_point_dir(frame: SotaFrame, side: str) -> Tensor:
    """
    Return the pointing direction of the hand.
    frame: SotaFrame containing the hand transformation matrices
    side: "l" for left hand, "r" for right hand
    Returns: [..., 3] pointing direction vector
    """
    if side == "l":
        transform_matrix, direction_vector = frame.l_hand, L_SHOULDER_DIR
    elif side == "r":
        transform_matrix, direction_vector = frame.r_hand, R_SHOULDER_DIR
    else:
        raise ValueError("side must be 'l' or 'r'")
    rotation_matrix = rotation(transform_matrix)
    direction = torch.as_tensor(direction_vector, dtype=rotation_matrix.dtype, device=rotation_matrix.device)
    return rotation_matrix @ direction

def make_transform(R: Tensor, t) -> Tensor:
    """
    Create a homogeneous Rt transformation matrix from a rotation matrix and translation vector.
    R: [..., 3, 3] rotation matrix
    t: [3] or [..., 3] translation vector
    Returns: [..., 4, 4] homogeneous transformation matrix Rt
    """
    t = torch.as_tensor(t, dtype=R.dtype, device=R.device)
    batch_shape = torch.broadcast_shapes(R.shape[:-2], t.shape[:-1])
    output = torch.zeros(size=batch_shape + (4, 4), dtype=R.dtype, device=R.device)
    output[..., :3, :3] = R
    output[..., :3, 3] = t
    output[..., 3, 3] = 1
    return output

def rodrigues_rotation(axis, theta: Tensor) -> Tensor:
    """
    Perform a rodrigues rotation about a given axis by a given angle.
    axis: [3] rotation axis (array-like)
    theta: [...] rotation angle (Tensor)
    """
    axis_tensor: Tensor = torch.as_tensor(axis, dtype=theta.dtype, device=theta.device)
    axis_norm: Tensor = axis_tensor / torch.linalg.norm(axis_tensor, dim=-1, keepdim=True)
    
    skew_matrix: Tensor = torch.tensor(
        [[0, -axis_norm[2], axis_norm[1]],
        [axis_norm[2], 0, -axis_norm[0]],
        [-axis_norm[1], axis_norm[0], 0]], 
        dtype=theta.dtype, device=theta.device
    )
    skew_matrix_squared: Tensor = torch.matmul(skew_matrix, skew_matrix)
    i_matrix: Tensor = torch.eye(3, dtype=theta.dtype, device=theta.device)
    
    sine = torch.sin(theta)[..., None, None]
    cosine = torch.cos(theta)[..., None, None]
    return i_matrix + sine * skew_matrix + (1 - cosine) * skew_matrix_squared

def sota_forward_k(joint_angles: Tensor) -> SotaFrame:
    """
    Forward kinematics solver for Sota.
    Based on existing implementation https://github.com/youngmb/sota_thinserver/blob/main/src/sota/tools/SotaForwardK.java
    joint_angles: [..., 8]
    """
    # setup transformation matrices
    base_to_origin = torch.eye(4, dtype=joint_angles.dtype, device=joint_angles.device)
    body_to_base = make_transform(rot_z(joint_angles[..., BODY_YAW]), JOINT_POSITIONS["body_to_base"])
    neck_to_body = make_transform(rot_z(joint_angles[..., HEAD_YAW]), JOINT_POSITIONS["neck_to_body"])
    head_roll_to_neck = make_transform(rot_y(joint_angles[..., HEAD_ROLL]), JOINT_POSITIONS["head_roll_to_neck"])
    head_pitch_to_headroll = make_transform(rot_x(joint_angles[..., HEAD_PITCH]), JOINT_POSITIONS["head_pitch_to_headroll"])
    head_to_headpitch = torch.eye(4, dtype=joint_angles.dtype, device=joint_angles.device) # headpitch is the actual head - no change
    
    # right arm
    r_shoulder_to_body = make_transform(rot_x(joint_angles[..., R_SHOULDER]), JOINT_POSITIONS["r_shoulder_to_body"])
    r_elbow_to_shoulder = make_transform(rodrigues_rotation(JOINT_AXES["r_elbow"], joint_angles[..., R_ELBOW]), R_ELBOW_OFFSET)
    I3 = torch.eye(3, dtype=joint_angles.dtype, device=joint_angles.device)
    r_hand_to_elbow = make_transform(I3, R_HAND_OFFSET)
    
    # left arm
    l_shoulder_to_body = make_transform(rot_x(-joint_angles[..., L_SHOULDER]), JOINT_POSITIONS["l_shoulder_to_body"])
    l_elbow_to_shoulder = make_transform(rodrigues_rotation(JOINT_AXES["l_elbow"], joint_angles[..., L_ELBOW]), L_ELBOW_OFFSET)
    
    # build the kinematics chains
    l_hand_to_elbow = make_transform(I3, L_HAND_OFFSET)
    body_to_origin = torch.matmul(base_to_origin, body_to_base)
    neck_to_origin = torch.matmul(body_to_origin, neck_to_body)
    head_to_origin = torch.matmul(neck_to_origin, head_roll_to_neck).matmul(head_pitch_to_headroll).matmul(head_to_headpitch)
    r_shoulder_to_origin = torch.matmul(body_to_origin, r_shoulder_to_body)
    r_elbow_to_origin = torch.matmul(r_shoulder_to_origin, r_elbow_to_shoulder)
    r_hand_to_origin = torch.matmul(r_elbow_to_origin, r_hand_to_elbow)
    l_shoulder_to_origin = torch.matmul(body_to_origin, l_shoulder_to_body)
    l_elbow_to_origin = torch.matmul(l_shoulder_to_origin, l_elbow_to_shoulder)
    l_hand_to_origin = torch.matmul(l_elbow_to_origin, l_hand_to_elbow)

    return SotaFrame(
        body=body_to_origin,
        neck=neck_to_origin,
        head=head_to_origin,
        l_shoulder=l_shoulder_to_origin,
        l_elbow=l_elbow_to_origin,
        l_hand=l_hand_to_origin,
        r_shoulder=r_shoulder_to_origin,
        r_elbow=r_elbow_to_origin,
        r_hand=r_hand_to_origin
    )

def make_jacobian(frames: SotaFrame, end_effector: str) -> tuple[Tensor, Tensor]:
    """
    Geometric Jacobian of an end effector with respect to the joints in its chain.
    frames: SotaFrame from sota_forward_k [..., 4, 4]
    end_effector: key of CHAINS ("l_hand", "r_hand", "head")
    Returns: (J_pos, J_rot), each [..., 3, n] with columns ordered as CHAINS[end_effector]
        J_pos: d(end effector position) / d(theta), metres per radian
        J_rot: end effector angular velocity per unit joint velocity (world-frame axes)
    """
    end_position = position(getattr(frames, end_effector))
    pos_columns, rot_columns = [], []
    for joint in CHAINS[end_effector]:
        frame_name, local_axis = JOINT_PIVOTS[joint]
        T = getattr(frames, frame_name)
        axis = rotation(T) @ torch.as_tensor(local_axis, dtype=T.dtype, device=T.device)
        rot_columns.append(axis)
        pos_columns.append(torch.cross(axis, end_position - position(T), dim=-1))
    return torch.stack(pos_columns, dim=-1), torch.stack(rot_columns, dim=-1)

@torch.no_grad()
def sota_inverse_k(target: Tensor, init_angles: Tensor, end_effector: str,
                   active_joints: tuple[int, ...] | None = None,
                   alpha: float = 1.0, max_step: float = 0.2, damping: float = 0.03,
                   max_iters: int = 50, tolerance: float = 2e-3) -> tuple[Tensor, Tensor]:
    """
    Position-only damped least-squares IK for Sota (shoulder + elbow, optionally the waist).
    based on previous implementation:
    https://github.com/youngmb/sota_thinserver/blob/main/src/sota/tools/SotaForwardK.java

    target: [..., 3] desired end effector position, world frame
    init_angles: [..., 8] starting joint angles (warm start)
    end_effector: "l_hand" or "r_hand"
    active_joints: joints free to move; default is the whole chain of the end effector
    alpha: fraction of the IK step applied per iteration
    max_step: maximum movement of any joint per iteration, radians
    damping: Levenberg-Marquardt damping lambda
    max_iters: iteration cap
    tolerance: stop once the position error is below this (metres)

    Returns: (angles [..., 8], error [...]) of the best pose found. Joints not in
    active_joints, and all joints of other chains, are returned unchanged.
    """
    if end_effector not in ("l_hand", "r_hand"):
        raise ValueError(f"end_effector must be 'l_hand' or 'r_hand', got {end_effector!r}")
    chain = CHAINS[end_effector]
    if active_joints is None:
        active_joints = chain
    active_joints = tuple(active_joints)
    for joint in active_joints:
        if joint not in chain:
            raise ValueError(f"joint {JOINT_NAMES[joint]} does not move {end_effector}")
    columns = [chain.index(joint) for joint in active_joints]

    theta = init_angles.clone()
    lo = torch.as_tensor([JOINT_RANGES[j][0] for j in range(len(JOINT_NAMES))],
                         dtype=theta.dtype, device=theta.device)
    hi = torch.as_tensor([JOINT_RANGES[j][1] for j in range(len(JOINT_NAMES))],
                         dtype=theta.dtype, device=theta.device)
    theta = torch.clamp(theta, lo, hi)  # warm start may already violate the limits

    def evaluate(angles):
        frames = sota_forward_k(angles)
        error = target - position(getattr(frames, end_effector))
        return frames, error, error.norm(dim=-1)

    best_theta = theta.clone()
    best_error = torch.full(theta.shape[:-1], float("inf"), dtype=theta.dtype, device=theta.device)

    def record(angles, error_norm):
        nonlocal best_theta, best_error
        better = error_norm < best_error
        best_theta = torch.where(better[..., None], angles, best_theta)
        best_error = torch.where(better, error_norm, best_error)

    frames, error, error_norm = evaluate(theta)
    for _ in range(max_iters):
        record(theta, error_norm)
        converged = error_norm < tolerance  # [...], frames converge at different iterations
        if converged.all():
            break

        J_pos, _ = make_jacobian(frames, end_effector)  # [..., 3, n_chain]
        J = J_pos[..., :, columns]                      # [..., 3, n_active]
        Jt = J.transpose(-1, -2)                        # [..., n_active, 3]
        A = Jt @ J + damping ** 2 * torch.eye(len(active_joints),
                                              dtype=theta.dtype, device=theta.device)
        step = torch.linalg.solve(A, Jt @ error[..., None])[..., 0]  # [..., n_active]
        step = alpha * step
        step = step.clamp(-max_step, max_step)
        step = torch.where(converged[..., None], torch.zeros_like(step), step)

        theta = theta.clone()
        theta[..., list(active_joints)] += step
        theta = torch.clamp(theta, lo, hi)              # project onto the joint limits
        frames, error, error_norm = evaluate(theta)

    record(theta, error_norm)  # the last step is never checked inside the loop
    return best_theta, best_error
