import numpy as np
from scipy import stats

from examples.group_mixed_model import mixed


def draw(rng, size, su, shift=0.):
    k = size.shape[1] // 2
    y = rng.normal(0, np.sqrt(su ** 2 + 1 / size)) + np.repeat([0, shift], k)
    return y, rng.chisquare(size - 1) / (size - 1)


def test_equal_sizes_give_the_student_test_on_movie_means():
    rng, k = np.random.default_rng(1), 5
    n = np.full((200, 10), 80)
    y, v = draw(rng, n, .6, .5)
    f, s = mixed(n, y, v, k), stats.ttest_ind(y[:, k:], y[:, :k], axis=1)
    ok = ~f["zero"]
    assert ok.mean() > .95
    np.testing.assert_allclose(f["df"][ok], 8, rtol=1e-3)
    np.testing.assert_allclose(f["t"][ok], s.pvalue[ok], rtol=1e-3, atol=1e-9)


def test_no_movie_effect_reduces_to_the_test_on_tracks():
    rng, k = np.random.default_rng(2), 3
    n = rng.integers(5, 60, (50, 6))
    y = np.zeros((50, 6)) + np.repeat([0, .1], k)  # movies of a group agree exactly
    f = mixed(n, y, np.ones((50, 6)), k)
    assert f["zero"].all()
    N = n.sum(1)
    se = np.sqrt((n - 1).sum(1) / (N - 2) * (1 / n[:, :k].sum(1) + 1 / n[:, k:].sum(1)))
    np.testing.assert_allclose(f["se"], se)
    np.testing.assert_allclose(f["df"], N - 2)


def test_matches_a_direct_fit_with_the_full_covariance_matrix():
    from scipy.optimize import minimize
    rng, k = np.random.default_rng(3), 3
    n = rng.integers(4, 25, (4, 6))
    raw = [[rng.normal(rng.normal(0, .7), 1, m) for m in row] for row in n]
    y, v = (np.array([[g(x) for x in row] for row in raw]) for g in (np.mean, lambda x: np.var(x, ddof=1)))
    f = mixed(n, y, v, k)
    for i, row in enumerate(raw):
        z, movie = np.concatenate(row), np.repeat(np.arange(6), n[i])
        X = np.column_stack([np.ones(len(z)), movie >= k]).astype(float)
        same = (movie[:, None] == movie[None]).astype(float)

        def fit(p):
            V = np.exp(p[0]) * same + np.exp(p[1]) * np.eye(len(z))
            A = X.T @ np.linalg.solve(V, X)
            b = np.linalg.solve(A, X.T @ np.linalg.solve(V, z))
            r = z - X @ b
            return np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1] + r @ np.linalg.solve(V, r), b, A
        o = minimize(lambda p: fit(p)[0], [-1., 0.], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
        _, b, A = fit(o.x)
        assert not f["zero"][i]
        np.testing.assert_allclose([f["d"][i], f["se"][i], f["ratio"][i]], [b[1], np.sqrt(np.linalg.inv(A)[1, 1]), np.exp(o.x[0] - o.x[1])], rtol=1e-3)
