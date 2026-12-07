import torch
from cw_diffusion.config import WorldConfig
from cw_diffusion.mvs import NoiseAwareMVS
from cw_diffusion.geometry import pixel_rays, transform
from cw_diffusion.feedback import (
    CanonicalFeedback,
    SharedWorldUpdater,
    geometry_displacement,
)
from cw_diffusion.rendering import GaussianWorld
from cw_diffusion.world import WorldState


def test_plane_sweep_recovers_textured_plane_and_disables_at_full_noise():
    cfg = WorldConfig(
        feature_dim=8, hidden_dim=32, mvs_depth_bins=32, render_backend="reference"
    )
    m = NoiseAwareMVS(cfg)
    h = w = 12
    K = torch.tensor([[10.0, 0, 6.0], [0, 10.0, 6.0], [0, 0, 1.0]]).repeat(3, 1, 1)
    T = torch.eye(4).repeat(3, 1, 1)
    T[1, 0, 3] = 0.5
    T[2, 0, 3] = -0.5
    features = []
    for i in range(3):
        xyz = transform((pixel_rays(K[i], h, w) * 2).reshape(-1, 3), T[i]).reshape(
            h, w, 3
        )
        x, y = xyz[..., 0], xyz[..., 1]
        features.append(
            torch.stack(
                (
                    torch.sin(x * 9),
                    torch.cos(x * 9),
                    torch.sin(y * 9),
                    torch.cos(y * 9),
                    torch.sin(x * 4),
                    torch.cos(x * 4),
                    torch.sin(y * 4),
                    torch.cos(y * 4),
                )
            )
        )
    features = torch.stack(features)
    prior = torch.ones(3, 1, h, w) * 2.2
    alpha = torch.ones_like(prior) * 0.8
    depth, conf, _ = m(features, K, T, prior, alpha, torch.tensor(0.0))
    valid = conf[:, 0] > 1e-4
    assert valid.any()
    assert (depth[:, 0][valid] - 2).abs().mean() < 0.2
    _, conf, _ = m(features, K, T, prior, alpha, torch.tensor(1.0))
    assert not conf.any()


def test_heldout_view_always_excluded_from_all_world_updates():
    torch.manual_seed(8)
    cfg = WorldConfig(
        feature_dim=8, hidden_dim=32, mvs_depth_bins=4, render_backend="reference"
    )
    m = CanonicalFeedback(cfg, 16)
    updater = SharedWorldUpdater(cfg)
    with torch.no_grad():
        updater.candidate[-1].weight.normal_(std=0.1)
    K = torch.tensor([[1.0, 0, 1.0], [0, 1.0, 1.0], [0, 0, 1.0]]).repeat(3, 1, 1)
    T = torch.eye(4).repeat(3, 1, 1)
    means = torch.tensor([[0.0, 0, 2.0]])

    def initial():
        f = torch.ones(1, 8)
        g = GaussianWorld(
            means,
            torch.tensor([[1.0, 0, 0, 0]]),
            torch.ones(1, 3) * 0.5,
            torch.ones(1) * 0.8,
            f,
            torch.tensor([0]),
        )
        return WorldState(g, f, means, torch.ones(1) * 0.5)

    x = torch.randn(3, 4, 16)
    changed = x.clone()
    changed[0] = torch.randn_like(changed[0]) * 4
    T[1, 0, 3] = 0.1
    T[2, 0, 3] = -0.1
    a, b = initial(), initial()
    for _ in range(3):
        _, a, _ = m(x, a, K, T, (2, 2), torch.tensor(0.2), updater, (1, 2), True)
        _, b, _ = m(changed, b, K, T, (2, 2), torch.tensor(0.2), updater, (1, 2), True)
        for left, right in (
            (a.geometry.features, b.geometry.features),
            (a.geometry.means, b.geometry.means),
            (a.confidence, b.confidence),
            (a.appearance_confidence, b.appearance_confidence),
        ):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert not torch.equal(a.geometry.features, a.base_features)


def test_150_writes_stay_bounded_and_no_evidence_is_identity():
    torch.manual_seed(8)
    cfg = WorldConfig(feature_dim=8, hidden_dim=32, render_backend="reference")
    m, updater = CanonicalFeedback(cfg, 16), SharedWorldUpdater(cfg)
    f = torch.ones(1, 8)
    world = GaussianWorld(
        torch.tensor([[0.0, 0.0, 2.0]]),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torch.ones(1, 3) * 0.4,
        torch.tensor([0.8]),
        f,
        torch.tensor([0]),
    )
    state = WorldState(world, f, world.means, torch.tensor([0.5]))
    K = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]).repeat(
        2, 1, 1
    )
    T = torch.eye(4).repeat(2, 1, 1)
    h = torch.randn(2, 4, 16)
    with torch.no_grad():
        updater.candidate[-1].weight.normal_(std=10)
        m.out.weight.normal_(std=10)
        for _ in range(150):
            output, state, aux = m(h, state, K, T, (2, 2), torch.tensor(0.15), updater)
            assert (
                state.geometry.features - f
            ).square().mean().sqrt() <= cfg.memory_residual_rms + 1e-6
            assert aux["max_read_ratio"] <= cfg.read_residual_fraction + 1e-6
            assert torch.isfinite(output).all()
        far = T.clone()
        far[:, 0, 3] = 1000
        _, next_state, _ = m(h, state, K, far, (2, 2), torch.tensor(0.15), updater)
        torch.testing.assert_close(
            next_state.geometry.features, state.geometry.features, atol=1e-7, rtol=0
        )


def test_geometry_solve_is_zero_for_zero_rendered_residual():
    cameras = torch.eye(4).repeat(2, 1, 1)
    weights = torch.tensor([[0.1, 0.0], [0.8, 0.0]])
    result = geometry_displacement(cameras, torch.zeros_like(weights), weights, 0.01)
    assert not result.any()
    result = geometry_displacement(cameras, torch.ones_like(weights), weights, 0.01)
    torch.testing.assert_close(result[0], torch.tensor([0.0, 0.0, 0.9 / 0.91]))
    assert not result[1].any()


def test_global_plane_reserve_reaches_far_end_with_covered_prior():
    from cw_diffusion.mvs import depth_planes

    broad = depth_planes(0.1, 15, 11, torch.device("cpu"))
    torch.testing.assert_close(broad[[0, -1]], torch.tensor([0.1, 15.0]))
    assert (broad[1:] > broad[:-1]).all()
