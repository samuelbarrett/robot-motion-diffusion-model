import numpy as np
import torch

import utils.smpl_fk as smpl_fk

# run with `uv run --offline python -m utils.test_smpl_fk`

def test_rest_offsets():
    offsets = smpl_fk.rest_offsets(np.zeros((16,)), 'neutral')
    assert offsets.shape == (22, 3)
    print("Rest offsets shape:", offsets.shape)
    print("left elbow offset, expect ~(0.26, -0.013, -0.027):" , offsets[smpl_fk.SMPL_L_ELBOW])
    print("left elbow norm, expect ~0.261", np.linalg.norm(offsets[smpl_fk.SMPL_L_ELBOW]))
    print("left wrist norm, expect ~0.249", np.linalg.norm(offsets[smpl_fk.SMPL_L_WRIST]))
    
    # check symmetry
    print("left and right elbow offsets should be roughly symmetric (in the opposite X direction):")
    print("left elbow offset:", offsets[smpl_fk.SMPL_L_ELBOW])
    print("right elbow offset:", offsets[smpl_fk.SMPL_R_ELBOW])

def _close(actual, expected, tolerance=1e-6):
    actual = torch.as_tensor(actual, dtype=torch.float64)
    expected = torch.as_tensor(expected, dtype=torch.float64)
    assert (actual - expected).abs().max() < tolerance, (actual, expected)

def _neutral_offsets():
    return smpl_fk.rest_offsets(np.zeros((16,)), 'neutral')

def test_smpl_forward_k():
    offsets = _neutral_offsets()
    off = torch.as_tensor(offsets, dtype=torch.float64)
    parents = smpl_fk.SMPL_PARENTS
    zero_pose = torch.zeros(22, 3, dtype=torch.float64)
    rest = smpl_fk.smpl_forward_k(zero_pose, offsets)
    assert rest.rotations.shape == (22, 3, 3) and rest.positions.shape == (22, 3)

    # 1. zero pose: identity rotations, each position is the sum of the offsets along its chain to the root
    _close(rest.rotations, torch.eye(3, dtype=torch.float64).expand(22, 3, 3))
    for j in range(22):
        expected, k = torch.zeros(3, dtype=torch.float64), j
        while k != -1:
            expected = expected + off[k]
            k = parents[k]
        _close(rest.positions[j], expected)
    _close(rest.positions[smpl_fk.SMPL_L_WRIST] - rest.positions[smpl_fk.SMPL_PELVIS], (0.683, 0.445, -0.072), 0.005)
    _close(rest.positions[smpl_fk.SMPL_HEAD] - rest.positions[smpl_fk.SMPL_PELVIS], (0.007, 0.576, 0.009), 0.005)

    # 2. rotate only the left shoulder by +90 deg about z (x -> y): the arm swings up.
    # The shoulder itself must NOT move (a joint's rotation moves its children, not itself).
    pose = zero_pose.clone()
    pose[smpl_fk.SMPL_L_SHOULDER] = torch.tensor([0, 0, np.pi / 2], dtype=torch.float64)
    out = smpl_fk.smpl_forward_k(pose, offsets)
    p = out.positions
    rz = lambda v: torch.stack([-v[1], v[0], v[2]])  # rotation by +90 deg about z
    elbow_offset, wrist_offset = off[smpl_fk.SMPL_L_ELBOW], off[smpl_fk.SMPL_L_WRIST]
    _close(p[smpl_fk.SMPL_L_SHOULDER], rest.positions[smpl_fk.SMPL_L_SHOULDER])
    _close(p[smpl_fk.SMPL_L_ELBOW] - p[smpl_fk.SMPL_L_SHOULDER], rz(elbow_offset))
    _close(p[smpl_fk.SMPL_L_WRIST] - p[smpl_fk.SMPL_L_ELBOW], rz(wrist_offset))
    assert p[smpl_fk.SMPL_L_ELBOW, 1] - p[smpl_fk.SMPL_L_SHOULDER, 1] > 0.25  # elbow is above the shoulder
    for j in range(22):  # only the left arm below the shoulder changes
        moved = j in (smpl_fk.SMPL_L_ELBOW, smpl_fk.SMPL_L_WRIST)
        assert moved == ((p[j] - rest.positions[j]).abs().max() > 1e-3), smpl_fk.SMPL_JOINT_NAMES[j]

    # 3. root rotated +90 deg about x maps SMPL's y-up to z-up: the head ends up above the pelvis in z
    pose = zero_pose.clone()
    pose[smpl_fk.SMPL_PELVIS] = torch.tensor([np.pi / 2, 0, 0], dtype=torch.float64)
    p = smpl_fk.smpl_forward_k(pose, offsets).positions
    head_up = p[smpl_fk.SMPL_HEAD] - p[smpl_fk.SMPL_PELVIS]
    _close(head_up, (0.007, -0.009, 0.576), 0.005)

    # 4. random poses: bones keep their length and every rotation is proper
    torch.manual_seed(0)
    poses = torch.randn(30, 22, 3, dtype=torch.float64) * 0.5
    out = smpl_fk.smpl_forward_k(poses, offsets)
    for j in range(1, 22):
        bone = out.positions[:, j] - out.positions[:, parents[j]]
        _close(bone.norm(dim=-1), off[j].norm().expand(30), 1e-6)
    R = out.rotations
    _close(R @ R.transpose(-1, -2), torch.eye(3, dtype=torch.float64).expand_as(R), 1e-6)
    _close(torch.linalg.det(R), torch.ones(30, 22, dtype=torch.float64), 1e-6)

    # 5. trans shifts every joint equally and leaves rotations alone
    trans = torch.randn(30, 3, dtype=torch.float64)
    shifted = smpl_fk.smpl_forward_k(poses, offsets, trans)
    _close(shifted.positions, out.positions + trans[:, None, :])
    _close(shifted.rotations, out.rotations)

    # 6. extra leading dimensions give the same answer as one pose at a time
    batch = torch.randn(2, 5, 22, 3, dtype=torch.float64) * 0.5
    out = smpl_fk.smpl_forward_k(batch, offsets)
    assert out.rotations.shape == (2, 5, 22, 3, 3) and out.positions.shape == (2, 5, 22, 3)
    for b in range(2):
        for t in range(5):
            single = smpl_fk.smpl_forward_k(batch[b, t], offsets)
            _close(out.positions[b, t], single.positions)
            _close(out.rotations[b, t], single.rotations)
    print("all smpl_forward_k checks passed")

def __main__():
    test_rest_offsets()
    test_smpl_forward_k()
    
if __name__ == "__main__":
    __main__()