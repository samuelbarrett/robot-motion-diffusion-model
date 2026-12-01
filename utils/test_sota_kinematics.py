import math

import numpy as np
import torch

from utils.rotation_conversions import _axis_angle_rotation, axis_angle_to_matrix
from utils.sota_kinematics import (
    BODY_YAW, CHAINS, HEAD_PITCH, HEAD_ROLL, HEAD_YAW, JOINT_RANGES, L_ELBOW, L_SHOULDER,
    R_ELBOW, R_SHOULDER, sota_inverse_k, JOINT_NAMES, L_SHOULDER_DIR, R_SHOULDER_DIR, hand_point_dir, SotaFrame, head_look_dir, make_transform, position, rotation, rodrigues_rotation, sota_forward_k, make_jacobian,
)

# run this file from repo root using the following command:
# uv run python -m utils.test_sota_kinematics

def test_make_transform():
    print("\nTesting make_transform...")
    import math
    Rz = _axis_angle_rotation("Z", torch.tensor(math.pi / 2))
    M = make_transform(Rz, (1, 0, 0))
    print(M @ torch.tensor([1., 0, 0, 1])) # ≈ [1, 1, 0, 1]

    R = torch.eye(3).expand(2, 5, 3, 3)
    print(make_transform(R, (0, 0, 1)).shape) # [2, 5, 4, 4]
    print(make_transform(torch.eye(3), torch.zeros(7, 3)).shape) # [7, 4, 4]

    θ = torch.tensor(0.3, requires_grad=True)
    make_transform(_axis_angle_rotation("X", θ), (0, 0, 0)).sum().backward()
    print(θ.grad) # non-zero
    
def test_rodrigues_rotation():
    print("\nTesting rodrigues_rotation...")
    θ = torch.linspace(-2, 2, 7, dtype=torch.float64)
    a = np.array([0.6258053, .329192519, 0.707106769])

    R = rodrigues_rotation(a, θ) # [7, 3, 3]
    ref = axis_angle_to_matrix(torch.as_tensor(a / np.linalg.norm(a)) * θ[:, None])
    print((R - ref).abs().max()) # ~1e-15

    print(( rodrigues_rotation((1, 0, 0), θ) - _axis_angle_rotation("X", θ)).abs().max()) # ~0, same as rotX

    I = torch.eye(3, dtype=θ.dtype)
    print((R @ R.transpose(-1, -2) - I).abs().max(), torch.det(R)) # ~0, all 1s

    t0 = torch.zeros((), requires_grad=True)
    rodrigues_rotation(a, t0).sum().backward()
    print(t0.grad) # finite, not NaN
    
    a = np.array([0.6258053, .329192519, 0.707106769])
    v = torch.tensor([0.5, -0.866, 0.0], dtype=torch.float64)   # e.g. the arm direction

    def f(t):
        return (rodrigues_rotation(a, t) @ v).sum()

    for t_val in (0.0, 0.7):
        t = torch.tensor(t_val, dtype=torch.float64, requires_grad=True)
        f(t).backward()
        h = 1e-6
        fd = (f(torch.tensor(t_val + h, dtype=torch.float64)) - f(torch.tensor(t_val - h, dtype=torch.float64))) / (2 * h)
        print(t_val, t.grad.item(), fd.item())                   # should agree to ~1e-9

def _pose(**joints) -> torch.Tensor:
    """[8] float64 angle vector, zeros except the named joints."""
    angles = torch.zeros(8, dtype=torch.float64)
    for name, value in joints.items():
        angles[JOINT_NAMES.index(name)] = value
    return angles

def _close(actual, expected, tolerance=1e-4):
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=actual.dtype), atol=tolerance, rtol=0)

def test_forward_kinematics():
    print("\nTesting sota_forward_k...")

    # zero pose: arms forward, 30 degrees outward; head looking along -y
    f = sota_forward_k(_pose())
    _close(position(f.body), (0, 0, 0.005))
    _close(position(f.head), (0, 0, 0.195))
    _close(position(f.l_shoulder), (0.039, 0, 0.1465))
    _close(position(f.l_elbow), (0.0615, -0.03897, 0.1465))
    _close(position(f.l_hand), (0.0935, -0.0944, 0.1465))
    _close(position(f.r_hand), (-0.0935, -0.0944, 0.1465))
    _close(head_look_dir(f), (0, -1, 0))

    # single joints
    _close(position(sota_forward_k(_pose(body_yaw=math.pi / 2)).l_hand), (0.0944, 0.0935, 0.1465))
    _close(position(sota_forward_k(_pose(l_shoulder=math.pi / 2)).l_hand), (0.0935, 0, 0.2409))   # arm up
    _close(position(sota_forward_k(_pose(r_shoulder=math.pi / 2)).r_hand), (-0.0935, 0, 0.0521))  # arm down
    _close(head_look_dir(sota_forward_k(_pose(head_pitch=0.1))), (0, -math.cos(0.1), -math.sin(0.1)))  # + = down
    _close(head_look_dir(sota_forward_k(_pose(head_yaw=0.3))), (math.sin(0.3), -math.cos(0.3), 0))     # + = robot's left

    # rigid arm: shoulder-to-hand distance depends only on the elbow angle
    f = sota_forward_k(_pose(l_elbow=0.5))
    reach = (position(f.l_hand) - position(f.l_shoulder)).norm()
    for sh in (-1.0, 0.0, 1.2):
        f = sota_forward_k(_pose(body_yaw=0.4, l_shoulder=sh, l_elbow=0.5))
        _close((position(f.l_hand) - position(f.l_shoulder)).norm(), reach, tolerance=1e-12)

    # left/right mirror: negate both arm joints, flip x
    l = position(sota_forward_k(_pose(l_shoulder=0.4, l_elbow=0.5)).l_hand)
    r = position(sota_forward_k(_pose(r_shoulder=-0.4, r_elbow=-0.5)).r_hand)
    _close(r, l * l.new_tensor([-1, 1, 1]), tolerance=1e-12)

    # every frame is a proper rigid transform
    f = sota_forward_k(_pose(body_yaw=0.3, l_shoulder=-0.7, l_elbow=0.4, r_shoulder=1.1,
                             r_elbow=-0.2, head_yaw=0.5, head_roll=0.2, head_pitch=-0.1))
    I = torch.eye(3, dtype=torch.float64)
    for name in SotaFrame._fields:
        T = getattr(f, name)
        R = T[:3, :3]
        _close(R @ R.T, I, tolerance=1e-12)
        _close(torch.det(R), 1.0, tolerance=1e-12)
        _close(T[3], (0, 0, 0, 1), tolerance=0)

    # batch shapes; dtype follows the input; batched == single
    angles = torch.rand(2, 5, 8)
    f = sota_forward_k(angles)
    assert all(getattr(f, n).shape == (2, 5, 4, 4) for n in SotaFrame._fields)
    assert f.l_hand.dtype == torch.float32
    _close(position(f.l_hand)[1, 3], position(sota_forward_k(angles[1, 3]).l_hand), tolerance=1e-6)

    # gradients reach the joint angles (needed for the FK loss)
    angles = _pose(l_shoulder=0.3, l_elbow=0.2).requires_grad_()
    position(sota_forward_k(angles).l_hand).sum().backward()
    assert angles.grad is not None and torch.isfinite(angles.grad).all()
    assert angles.grad[JOINT_NAMES.index("l_shoulder")] != 0
    assert angles.grad[JOINT_NAMES.index("r_shoulder")] == 0  # right arm can't move the left hand

    f = sota_forward_k(_pose())
    _close(hand_point_dir(f, "l"), L_SHOULDER_DIR, tolerance=1e-12) # (0.5, -0.866, 0)
    _close(hand_point_dir(f, "r"), R_SHOULDER_DIR, tolerance=1e-12)
    
    # point direction must agree with the actual elbow→hand vector, in any pose
    f = sota_forward_k(_pose(body_yaw=0.3, l_shoulder=-0.7, l_elbow=0.4))
    v = position(f.l_hand) - position(f.l_elbow)
    _close(hand_point_dir(f, "l"), v / v.norm(), tolerance=1e-12)

    print("all forward kinematics checks passed")

def test_make_jacobian():
    print("\nTesting make_jacobian...")
    torch.manual_seed(0)
    h = 1e-6
    for _ in range(20):
        angles = (torch.rand(8, dtype=torch.float64) - 0.5) * 2.0  # random pose in [-1, 1] rad
        frames = sota_forward_k(angles)
        for ee, joints in CHAINS.items():
            J_pos, J_rot = make_jacobian(frames, ee)
            assert J_pos.shape == J_rot.shape == (3, len(joints))
            for col, j in enumerate(joints):
                plus, minus = angles.clone(), angles.clone()
                plus[j] += h
                minus[j] -= h
                T_plus = getattr(sota_forward_k(plus), ee)
                T_minus = getattr(sota_forward_k(minus), ee)
                # position: central difference of the end effector origin
                fd_pos = (position(T_plus) - position(T_minus)) / (2 * h)
                _close(J_pos[:, col], fd_pos, tolerance=1e-8)
                # rotation: angular velocity from the relative rotation R+ R-^T = exp(2h [w]x).
                # For a tiny rotation, the skew part (dR - dR^T)/2 = sin(2h|w|) [w/|w|]x ≈ 2h [w]x
                # (more precise here than matrix_to_axis_angle, which loses accuracy near 0)
                dR = rotation(T_plus) @ rotation(T_minus).T
                skew = (dR - dR.T) / 2
                fd_rot = torch.stack([skew[2, 1], skew[0, 2], skew[1, 0]]) / (2 * h)
                _close(J_rot[:, col], fd_rot, tolerance=1e-6)

    # batched frames give batched Jacobians that match the single-pose result
    angles = torch.rand(2, 5, 8, dtype=torch.float64)
    J_pos, J_rot = make_jacobian(sota_forward_k(angles), "head")
    assert J_pos.shape == J_rot.shape == (2, 5, 3, 4)
    J_pos_single, _ = make_jacobian(sota_forward_k(angles[1, 3]), "head")
    _close(J_pos[1, 3], J_pos_single, tolerance=1e-12)

    # the head origin sits on the yaw axes, so no joint moves its position
    _close(J_pos, torch.zeros_like(J_pos), tolerance=1e-12)

    print("all jacobian checks passed")

def test_sota_inverse_k():
    print("\nTesting sota_inverse_k...")
    torch.manual_seed(0)

    def random_pose(n=1):
        lo = torch.tensor([JOINT_RANGES[j][0] for j in range(8)], dtype=torch.float64)
        hi = torch.tensor([JOINT_RANGES[j][1] for j in range(8)], dtype=torch.float64)
        return lo + (hi - lo) * torch.rand(n, 8, dtype=torch.float64)

    # 1. round trip from a cold start with the waist active (waist + shoulder + elbow).
    # 3 DOF can reach a point, but damping least squares is local: on uniform random poses
    # spanning the whole joint range, a few extreme poses stall at a joint limit.
    poses = random_pose(50)
    targets = torch.stack([position(sota_forward_k(p).l_hand) for p in poses])
    solved, err = sota_inverse_k(targets, torch.zeros(50, 8, dtype=torch.float64), "l_hand")
    lo = torch.tensor([JOINT_RANGES[j][0] for j in range(8)], dtype=torch.float64)
    hi = torch.tensor([JOINT_RANGES[j][1] for j in range(8)], dtype=torch.float64)
    assert (solved >= lo).all() and (solved <= hi).all()
    assert err.median() < 2e-3, err.median()
    assert (err < 2e-3).float().mean() >= 0.95, err.max()

    # 2. fixed waist: only shoulder + elbow move, the waist keeps its value
    init = torch.zeros(50, 8, dtype=torch.float64)
    init[:, BODY_YAW] = poses[:, BODY_YAW]
    targets = torch.stack([position(sota_forward_k(p).l_hand) for p in poses])
    solved, err = sota_inverse_k(targets, init, "l_hand",
                                 active_joints=(L_SHOULDER, L_ELBOW))
    _close(solved[:, BODY_YAW], init[:, BODY_YAW], tolerance=0)
    # 2 joints cannot reach an arbitrary 3D point, but the solution must be valid and
    # no worse than the initial pose on average
    assert torch.isfinite(err).all() and (err >= 0).all()
    initial_err = (targets - torch.stack([position(sota_forward_k(p).l_hand) for p in init])).norm(dim=-1)
    assert (err <= initial_err + 1e-12).all()
    assert (solved >= lo).all() and (solved <= hi).all()

    # 3. unreachable target: finite error, no NaNs, limits respected
    far = torch.zeros(3, dtype=torch.float64) + torch.tensor([2.0, 0.0, 1.0], dtype=torch.float64)
    solved, err = sota_inverse_k(far, torch.zeros(8, dtype=torch.float64), "l_hand")
    assert torch.isfinite(err) and err > 1.0
    assert torch.isfinite(solved).all() and (solved >= lo).all() and (solved <= hi).all()

    # 4. batch equals solving frame by frame
    targets = torch.stack([position(sota_forward_k(p).r_hand) for p in poses[:8]])
    batch_theta, batch_err = sota_inverse_k(targets, torch.zeros(8, 8, dtype=torch.float64), "r_hand")
    for i in range(8):
        single_theta, single_err = sota_inverse_k(targets[i], torch.zeros(8, dtype=torch.float64), "r_hand")
        _close(batch_theta[i], single_theta, tolerance=1e-10)
        _close(batch_err[i], single_err, tolerance=1e-10)

    # 5. joints outside the solved chain are untouched
    init = random_pose(4)
    targets = torch.stack([position(sota_forward_k(p).l_hand) for p in init]) + 0.01
    solved, _ = sota_inverse_k(targets, init, "l_hand", active_joints=(L_SHOULDER, L_ELBOW))
    untouched = [R_SHOULDER, R_ELBOW, HEAD_YAW, HEAD_ROLL, HEAD_PITCH, BODY_YAW]
    _close(solved[..., untouched], init[..., untouched], tolerance=0)

    # 6. per-frame convergence: already-correct frames stay put
    pose = random_pose(1)[0].clamp(lo, hi)
    target = position(sota_forward_k(pose).l_hand)
    solved, err = sota_inverse_k(target, pose.clone(), "l_hand")
    _close(solved, pose, tolerance=1e-9)
    assert err.item() < 1e-9

    print("all inverse kinematics checks passed")

def __main__():
    test_make_transform()
    test_rodrigues_rotation()
    test_forward_kinematics()
    test_make_jacobian()
    test_sota_inverse_k()
    
if __name__ == "__main__":
    __main__()