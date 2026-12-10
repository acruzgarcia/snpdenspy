import numpy as np
import pytest
from scipy import stats
from scipy.optimize import OptimizeResult

from snpdenspy.snp.snp_distribution import SNPDistribution


def _mock_fit_mle(monkeypatch, loglik_by_K, external_params=None):
    def fake_fit_mle(self, x, return_opt_result=False, **kwargs):
        loglik = loglik_by_K[self.K]
        fit = {
            "c": np.zeros(self.K),
            "loc": 0.0,
            "scale": 1.0,
            "success": True,
            "message": "converged",
            "opt_result": OptimizeResult(
                fun=-loglik,
                x=np.zeros(self.K),
                success=True,
                message="converged",
            ),
        }
        if external_params is not None:
            fit["external_params"] = np.asarray(external_params, dtype=float)
        return fit

    monkeypatch.setattr(SNPDistribution, "fit_mle", fake_fit_mle)


def test_select_order_uses_bic_and_returns_candidate_fits(monkeypatch):
    _mock_fit_mle(monkeypatch, {1: -30.0, 2: -20.0, 3: -19.0})

    result = SNPDistribution.select_order_K(
        x=np.linspace(-2.0, 2.0, 100),
        K_candidates=[1, 2, 3],
    )

    expected_scores = {
        K: -2.0 * loglik + (K + 2) * np.log(100)
        for K, loglik in {1: -30.0, 2: -20.0, 3: -19.0}.items()
    }
    assert result.K == 2
    assert result.fit is result.fits[result.K]
    assert result.scores == pytest.approx(expected_scores)
    assert result.parameter_counts == {1: 3, 2: 4, 3: 5}
    assert sum(result.probabilities.values()) == pytest.approx(1.0)


def test_select_order_keeps_finite_nonconverged_fit(monkeypatch):
    def fake_fit_mle(self, x, return_opt_result=False, **kwargs):
        return {
            "c": np.array([0.25]),
            "loc": 0.0,
            "scale": 1.0,
            "success": False,
            "message": "maximum number of function evaluations is exceeded",
            "opt_result": OptimizeResult(
                fun=-4.5,
                x=np.array([0.25]),
                success=False,
                message="maximum number of function evaluations is exceeded",
            ),
        }

    monkeypatch.setattr(SNPDistribution, "fit_mle", fake_fit_mle)
    with pytest.warns(RuntimeWarning, match="using its last optimizer iterate"):
        result = SNPDistribution.select_order_K(
            x=np.linspace(-1.0, 1.0, 20),
            K_candidates=[1],
        )

    assert result.K == 1
    assert result.fit["success"] is False
    assert result.fit["c"] == pytest.approx([0.25])
    assert result.loglik[1] == pytest.approx(4.5)
    assert result.scores[1] == pytest.approx(-9.0 + 3 * np.log(20))


def test_bic_prior_adjusts_scores_and_accepts_log_prior_mapping(monkeypatch):
    _mock_fit_mle(monkeypatch, {1: -5.0, 2: -6.0})

    result = SNPDistribution.select_order_K(
        x=np.linspace(-1.0, 1.0, 20),
        K_candidates=[1, 2],
        criterion="bic_prior",
        log_prior={1: 0.0, 2: 10.0},
    )

    bic_k2 = 12.0 + 4 * np.log(20)
    assert result.scores[2] == pytest.approx(bic_k2 - 20.0)
    assert result.K == 2
    assert result.probabilities[2] > result.probabilities[1]


def test_moment_constraints_reduce_free_parameter_count(monkeypatch):
    _mock_fit_mle(monkeypatch, {3: -2.0}, external_params=[0.1, 0.2, 0.3])

    result = SNPDistribution.select_order_K(
        x=np.linspace(-1.0, 1.0, 10),
        K_candidates=[3],
        fit_loc=False,
        fit_scale=False,
        loc_scale_fn=lambda params, x: (0.0, 1.0),
        loc_scale_params0=np.zeros(3),
        loc_scale_bounds=[(None, None), (0.0, 0.0), (None, None)],
        constrain_std_moments=True,
    )

    assert result.parameter_counts == {3: 3 + 2 - 2}


def test_zero_order_uses_gaussian_likelihood():
    x = np.array([-2.0, -0.5, 0.0, 0.75, 2.0])

    result = SNPDistribution.select_order_K(x, K_candidates=[0])

    expected_scale = np.sqrt(np.mean((x - np.mean(x)) ** 2))
    expected_loglik = np.sum(stats.norm.logpdf(x, loc=np.mean(x), scale=expected_scale))
    assert result.K == 0
    assert result.fit["c"].size == 0
    assert result.fit["loc"] == pytest.approx(np.mean(x))
    assert result.fit["scale"] == pytest.approx(expected_scale)
    assert result.loglik[0] == pytest.approx(expected_loglik)
    assert result.parameter_counts == {0: 2}
    assert result.probabilities == {0: 1.0}


def test_zero_order_evaluation_matches_normal_distribution():
    x = np.array([-2.0, -0.5, 0.0, 0.75, 2.0])
    loc, scale = 1.25, 0.8
    dist = SNPDistribution(0)

    assert dist.pdf(x, c=[], loc=loc, scale=scale) == pytest.approx(
        stats.norm.pdf(x, loc=loc, scale=scale)
    )
    assert dist.cdf(x, c=[], loc=loc, scale=scale) == pytest.approx(
        stats.norm.cdf(x, loc=loc, scale=scale)
    )
    assert dist.logpdf(x, c=[], loc=loc, scale=scale) == pytest.approx(
        stats.norm.logpdf(x, loc=loc, scale=scale)
    )
    probabilities = np.array([0.1, 0.5, 0.9])
    assert dist.ppf(probabilities, c=[], loc=loc, scale=scale) == pytest.approx(
        stats.norm.ppf(probabilities, loc=loc, scale=scale)
    )


def test_zero_order_fitters_match_normal_mle_and_moments():
    x = np.array([-2.0, -0.5, 0.0, 0.75, 2.0])
    dist = SNPDistribution(0)
    expected_loc, expected_scale = stats.norm.fit(x)

    mle = dist.fit_mle(x, return_opt_result=True)
    moment_fit = dist.fit_moment_matching(x)

    assert mle["c"].size == moment_fit[0].size == 0
    assert mle["loc"] == pytest.approx(expected_loc)
    assert mle["scale"] == pytest.approx(expected_scale)
    assert mle["opt_result"].fun == pytest.approx(
        -np.sum(stats.norm.logpdf(x, loc=expected_loc, scale=expected_scale))
    )
    assert moment_fit[1] == pytest.approx(np.mean(x))
    assert moment_fit[2] == pytest.approx(np.sqrt(np.mean((x - np.mean(x)) ** 2)))


def test_zero_order_supports_external_location_scale():
    rng = np.random.default_rng(42)
    x = rng.normal(loc=1.5, scale=0.7, size=100)

    def location_scale(params, observations):
        return params[0], np.exp(params[1])

    result = SNPDistribution.select_order_K(
        x,
        K_candidates=[0],
        fit_loc=False,
        fit_scale=False,
        loc_scale_fn=location_scale,
        loc_scale_params0=np.array([0.0, 0.0]),
        options={"maxiter": 500},
    )

    assert result.fit["success"]
    assert result.fit["loc"] == pytest.approx(np.mean(x), abs=0.05)
    assert result.fit["scale"] == pytest.approx(np.std(x), abs=0.05)
    assert result.parameter_counts == {0: 2}


def test_selection_rejects_invalid_candidates_and_bic_prior_options():
    x = np.array([-1.0, 0.0, 1.0])

    with pytest.raises(ValueError, match="duplicates"):
        SNPDistribution.select_order_K(x, K_candidates=[1, 1])
    with pytest.raises(ValueError, match="non-negative integers"):
        SNPDistribution.select_order_K(x, K_candidates=[-1, 1])
    with pytest.raises(ValueError, match="only valid"):
        SNPDistribution.select_order_K(x, K_candidates=[1], log_prior=[0.0])
    with pytest.raises(ValueError, match="align"):
        SNPDistribution.select_order_K(
            x,
            K_candidates=[1, 2],
            criterion="bic_prior",
            log_prior=[0.0],
        )
