import warnings
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Dict

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from snpdenspy.snp.snp_eval_functions import (
    pdf_std_eval,
    cdf_std_eval,
    log_pdf_std_eval
)
from snpdenspy.snp.snp_moments import (
    compute_raw_moments_from_loc_scale,
    snp_standardized_raw_moments_from_c,
)

from snpdenspy.snp.snp_fit_mm import snp_fit_moment_matching
from snpdenspy.snp.snp_fit_mle import snp_fit_mle
from snpdenspy.snp.snp_sampler import snp_sampler


@dataclass
class OrderSelectionResult:
    K: int
    fit: Dict[str, Any]
    scores: Dict[int, float]
    loglik: Dict[int, float]
    probabilities: Dict[int, float]
    fits: Dict[int, Dict[str, Any]]
    parameter_counts: Dict[int, int]


class SNPDistribution:
    """
    Semi-nonparametric distribution with Hermite polynomial squared expansion.

    This implementation follows the Gallant-Nychka approach, allowing an
    arbitrary number of coefficients (c_1..c_K). It is intentionally not a
    subclass of ``rv_continuous``; instead it exposes SciPy-like methods and a
    ``freeze``/``__call__`` helper that returns a frozen distribution instance.
    """

    def __init__(self, K: int):
        if K is None:
            raise ValueError("K (number of Hermite coefficients) must be provided.")
        if K < 0:
            raise ValueError("K must be a non-negative integer.")
        self.K = int(K)

    # --- public API ------------------------------------------------------- #
    def freeze(self, c, loc: float = 0.0, scale: float = 1.0):
        """
        Return a frozen distribution with parameters fixed.
        """
        c_arr, loc, scale = self._validate_params(c, loc, scale)
        return FrozenSNPDistribution(self, c_arr, loc, scale)

    __call__ = freeze  # mimic SciPy's rv_continuous freeze semantics

    def pdf(self, x, c, loc: float = 0.0, scale: float = 1.0):
        c_arr, loc, scale = self._validate_params(c, loc, scale)
        z = (np.asarray(x) - loc) / scale
        return pdf_std_eval(z, c_coeffs=c_arr) / scale
    
    def logpdf(self, x, c, loc: float = 0.0, scale: float = 1.0):
        c_arr, loc, scale = self._validate_params(c, loc, scale)
        z = (np.asarray(x) - loc) / scale
        return log_pdf_std_eval(z, c_coeffs=c_arr) - np.log(scale)
    
    def loglik(self, x, c, loc: float = 0.0, scale: float = 1.0):
        return float(np.sum(self.logpdf(x=x, c=c, loc=loc, scale=scale)))

    def cdf(self, x, c, loc: float = 0.0, scale: float = 1.0):
        c_arr, loc, scale = self._validate_params(c, loc, scale)
        z = (np.asarray(x) - loc) / scale
        return cdf_std_eval(z, c_coeffs=c_arr)

    def ppf(self, q, c, loc: float = 0.0, scale: float = 1.0):
        c_arr, loc, scale = self._validate_params(c, loc, scale)
        q = np.asarray(q, dtype=float)

        def root_fn(z, target):
            return cdf_std_eval(z, c_coeffs=c_arr) - target

        z_out = np.empty_like(q, dtype=float)
        for idx, q_i in np.ndenumerate(q):
            if not 0.0 <= q_i <= 1.0:
                raise ValueError("Quantiles must be in [0, 1].")
            z_out[idx] = brentq(
                lambda z: root_fn(z, q_i),
                a=-12.0,
                b=+12.0,
                maxiter=100,
                xtol=1e-10,
            )

        return loc + scale * z_out

    def rvs(
        self,
        c,
        loc: float = 0.0,
        scale: float = 1.0,
        size=1,
        random_state=None,
        method: str = "ar",
    ):
        """
        Random variate generation.

        Parameters
        ----------
        method : {"icdf", "ar"}
            Sampling method to use.
        """
        method = str(method)
        if method == "icdf":
            return self.rvs_icdf(
                c=c, loc=loc, scale=scale, size=size, random_state=random_state
            )
        if method == "ar":
            return self.rvs_ar(
                c=c, loc=loc, scale=scale, size=size, random_state=random_state
            )
        raise ValueError('method must be either "inverse_cdf" or "accept_reject".')

    def rvs_ar(self, c, loc=0.0, scale=1.0, size=1, random_state=None):
        """
        Random variate generation via accept-reject method.
        """
        c_arr, loc, scale = self._validate_params(c, loc, scale)
        return snp_sampler(c_coeffs=c_arr, size=size,
                               random_state=random_state, loc=loc, scale=scale)

    def rvs_icdf(self, c, loc: float = 0.0, scale: float = 1.0, size=1, random_state=None):
        """
        Random variate generation via inverse transform on U(0,1).
        """
        rng = np.random.default_rng(random_state)
        u = rng.random(size=size)
        return self.ppf(u, c=c, loc=loc, scale=scale)

    def moment(self, order, c, loc: float = 0.0, scale: float = 1.0):
        """
        Raw moment(s) of the distribution (same contract as scipy.stats.moment).
        """
        c_arr, loc, scale = self._validate_params(c, loc, scale)
        n = np.asarray(order, dtype=int)
        if np.any(n < 0):
            raise ValueError("Moment order must be non-negative.")

        # Compute standardized raw moments up to max requested order.
        m_std = snp_standardized_raw_moments_from_c(
            c_coeffs=c_arr, r_max=int(np.max(n))
        )
        m_raw = compute_raw_moments_from_loc_scale(
            moments_std=m_std, loc=loc, scale=scale
        )
        return m_raw[n]
    
    def fit_moment_matching(self, x, fit_loc_scale: bool = True):
        
        x = np.asarray(x, dtype=float).reshape(-1)
        res = snp_fit_moment_matching(
            x, 
            K=self.K, 
            fit_loc_scale=fit_loc_scale)
        
        loc_fit = res.get("loc", None)
        scale_fit = res.get("scale", None)
        if loc_fit is None or scale_fit is None:
            # fallback when loc/scale were not part of the fit (moment-matching standardizes data)
            loc_fit = float(np.mean(x))
            scale_fit = float(np.std(x, ddof=1))

        # returns a tuple as scipy's fit method does
        return (res["c"], loc_fit, scale_fit)
    
    def fit_mle(
        self,
        x,
        fit_loc: bool = True,
        fit_scale: bool = True,
        constrain_std_moments: bool = False,
        loc_scale_fn=None,
        loc_scale_params0=None,
        loc_scale_bounds=None,
        loc_scale_kwargs=None,
        return_opt_result: bool = False,
        **kwargs,
    ):        
        x = np.asarray(x, dtype=float).reshape(-1)
        res = snp_fit_mle(
            x=x,
            K=self.K,
            fit_loc=fit_loc,
            fit_scale=fit_scale,
            constrain_std_moments=constrain_std_moments,
            loc_scale_fn=loc_scale_fn,
            loc_scale_params0=loc_scale_params0,
            loc_scale_bounds=loc_scale_bounds,
            loc_scale_kwargs=loc_scale_kwargs,
            **kwargs,
        )
        
        loc_fit = res.get("loc", None)
        if loc_fit is None:
            # fallback
            loc_fit = float(np.mean(x))
        
        scale_fit = res.get("scale", None)
        if scale_fit is None:
            # fallback
            scale_fit = float(np.std(x, ddof=1))

        if return_opt_result:
            # allow callers to access external_params / optimizer details
            return res
        # returns a tuple as scipy's fit method does
        return (res["c"], loc_fit, scale_fit)

    @classmethod
    def select_order_K(
        cls,
        x,
        K_candidates,
        *,
        criterion: str = "bic",
        log_prior=None,
        **fit_kwargs,
    ) -> OrderSelectionResult:
        """
        Select an SNP order using BIC or BIC adjusted by an order log-prior.

        Returns candidate fits, their scores, maximized log-likelihoods,
        parameter counts, and normalized BIC-based approximate order weights.
        K=0 is treated as a Gaussian model. If an optimizer returns a finite
        result without convergence, its last iterate is retained with a warning.
        """
        criterion = str(criterion).lower()
        if criterion not in {"bic", "bic_prior"}:
            raise ValueError("criterion must be 'bic' or 'bic_prior'.")
        if criterion == "bic" and log_prior is not None:
            raise ValueError("log_prior is only valid when criterion='bic_prior'.")
        if not bool(fit_kwargs.pop("return_opt_result", True)):
            raise ValueError("select_order_K requires optimizer results internally.")

        data = np.asarray(x, dtype=float).reshape(-1)
        if data.size == 0 or not np.all(np.isfinite(data)):
            raise ValueError("x must contain at least one finite observation.")
        try:
            raw_candidates = list(K_candidates)
        except TypeError as error:
            raise ValueError("K_candidates must be a non-empty sequence of integers.") from error
        if not raw_candidates:
            raise ValueError("K_candidates must contain at least one order.")
        if any(
            isinstance(K, (bool, np.bool_)) or not isinstance(K, Integral) or K < 0
            for K in raw_candidates
        ):
            raise ValueError("K_candidates must contain distinct non-negative integers.")
        candidates = [int(K) for K in raw_candidates]
        if len(set(candidates)) != len(candidates):
            raise ValueError("K_candidates must not contain duplicates.")

        if log_prior is None:
            prior_values = np.zeros(len(candidates), dtype=float)
        elif isinstance(log_prior, dict):
            missing = [K for K in candidates if K not in log_prior]
            if missing:
                raise ValueError(f"log_prior is missing candidate orders: {missing}.")
            prior_values = np.asarray([log_prior[K] for K in candidates], dtype=float)
        else:
            prior_values = np.asarray(log_prior, dtype=float)
            if prior_values.shape != (len(candidates),):
                raise ValueError("log_prior must align with K_candidates.")
        if np.any(np.isnan(prior_values)) or np.any(np.isposinf(prior_values)):
            raise ValueError("log_prior values must be finite or negative infinity.")
        if np.all(np.isneginf(prior_values)):
            raise ValueError("At least one candidate must have a finite log_prior.")

        fits = {}
        loglik = {}
        parameter_counts = {}
        scores = {}
        for K, candidate_log_prior in zip(candidates, prior_values):
            fit = cls(K).fit_mle(
                x=data,
                return_opt_result=True,
                **fit_kwargs,
            )
            if not fit["success"]:
                warnings.warn(
                    f"MLE for K={K} did not converge ({fit['message']}); "
                    "using its last optimizer iterate to calculate the order score.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            candidate_loglik = -float(fit["opt_result"].fun)
            if not np.isfinite(candidate_loglik):
                raise RuntimeError(f"MLE for K={K} produced a non-finite log-likelihood.")
            fits[K] = fit
            loglik[K] = candidate_loglik

            if fit_kwargs.get("loc_scale_fn") is not None:
                external_params = np.asarray(fit["external_params"]).reshape(-1)
                bounds = fit_kwargs.get("loc_scale_bounds")
                if bounds is None:
                    n_external = external_params.size
                else:
                    n_external = sum(
                        not (lower is not None and upper is not None and lower == upper)
                        for lower, upper in bounds
                    )
                n_params = K + n_external
            else:
                n_params = (
                    K
                    + int(bool(fit_kwargs.get("fit_loc", True)))
                    + int(bool(fit_kwargs.get("fit_scale", True)))
                )
            if fit_kwargs.get("constrain_std_moments", False):
                n_params -= min(2, K)
            parameter_counts[K] = n_params

            bic = -2.0 * candidate_loglik + n_params * np.log(data.size)
            score = float(bic - 2.0 * candidate_log_prior)
            if np.isnan(score) or np.isneginf(score):
                raise ValueError(f"log_prior produced an invalid score for K={K}.")
            scores[K] = score

        log_weights = np.asarray([-0.5 * scores[K] for K in candidates])
        normalized_log_weights = log_weights - logsumexp(log_weights)
        probabilities = {
            K: float(np.exp(weight))
            for K, weight in zip(candidates, normalized_log_weights)
        }
        selected_K = min(candidates, key=scores.__getitem__)
        return OrderSelectionResult(
            K=selected_K,
            fit=fits[selected_K],
            scores=scores,
            loglik=loglik,
            probabilities=probabilities,
            fits=fits,
            parameter_counts=parameter_counts,
        )
    
    # --- helpers ---------------------------------------------------------- #
    def _validate_params(self, c, loc: float, scale: float):
        c_arr = np.asarray(c, dtype=float).reshape(-1)
        if c_arr.size != self.K:
            raise ValueError(f"Expected {self.K} coefficients, got {c_arr.size}.")

        scale = float(scale)
        if scale <= 0.0:
            raise ValueError("scale must be positive.")
        loc = float(loc)

        return c_arr, loc, scale


class FrozenSNPDistribution:
    """
    Frozen SNP distribution with fixed coefficients/loc/scale.
    """

    def __init__(self, dist: SNPDistribution, c: np.ndarray, loc: float, scale: float):
        self._dist = dist
        self.c = c
        self.loc = loc
        self.scale = scale

    def pdf(self, x):
        return self._dist.pdf(x, c=self.c, loc=self.loc, scale=self.scale)

    def logpdf(self, x):
        return self._dist.logpdf(x, c=self.c, loc=self.loc, scale=self.scale)

    def loglik(self, x):
        return self._dist.loglik(x, c=self.c, loc=self.loc, scale=self.scale)

    def cdf(self, x):
        return self._dist.cdf(x, c=self.c, loc=self.loc, scale=self.scale)

    def ppf(self, q):
        return self._dist.ppf(q, c=self.c, loc=self.loc, scale=self.scale)

    def moment(self, order):
        return self._dist.moment(order, c=self.c, loc=self.loc, scale=self.scale)

    def rvs(self, size=1, random_state=None, method: str="ar"):
        return self._dist.rvs(
            c=self.c, loc=self.loc, scale=self.scale, size=size, 
            random_state=random_state, method=method
        )
    
