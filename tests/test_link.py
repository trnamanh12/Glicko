"""Tests for Glicko-2 link functions (logistic and student-t)."""

import math

import pytest
from scipy.stats import t as student_t_dist

from glicko.core.link import (
    Glicko2LinkTerms,
    g_phi_logistic,
    g_phi_student_t,
    glicko2_expected_score,
    glicko2_link_terms,
)

# ---------------------------------------------------------------------------
# g_phi_logistic
# ---------------------------------------------------------------------------

class TestGPhiLogistic:
    def test_phi_zero_returns_one(self):
        """With zero opponent uncertainty, g(0) = 1."""
        assert g_phi_logistic(0.0) == pytest.approx(1.0)

    def test_phi_positive_returns_less_than_one(self):
        """As uncertainty increases, g(phi) decreases."""
        assert g_phi_logistic(1.0) < 1.0
        assert g_phi_logistic(2.0) < g_phi_logistic(1.0)

    def test_g_phi_logistic_formula(self):
        """Verify the exact mathematical formula."""
        phi = 2.5
        expected = 1.0 / math.sqrt(1.0 + (3.0 * phi * phi) / (math.pi * math.pi))
        assert g_phi_logistic(phi) == pytest.approx(expected)

# ---------------------------------------------------------------------------
# g_phi_student_t
# ---------------------------------------------------------------------------

class TestGPhiStudentT:
    def test_phi_zero_returns_one(self):
        """With zero opponent uncertainty, g(0) = 1."""
        assert g_phi_student_t(0.0, nu=7.0) == pytest.approx(1.0)

    def test_student_t_nu_too_small(self):
        """nu must be > 2.0 to have a defined variance."""
        with pytest.raises(ValueError, match="student_t_nu must be > 2.0"):
            g_phi_student_t(1.0, nu=2.0)

    def test_g_phi_student_t_converges_to_logistic_like(self):
        """Verify the exact mathematical formula."""
        phi = 2.5
        nu = 7.0
        factor = (3.0 * (nu - 2.0)) / (nu * math.pi * math.pi)
        expected = 1.0 / math.sqrt(1.0 + factor * phi * phi)
        assert g_phi_student_t(phi, nu=nu) == pytest.approx(expected)

# ---------------------------------------------------------------------------
# glicko2_link_terms & glicko2_expected_score
# ---------------------------------------------------------------------------

class TestGlicko2LinkTerms:
    def test_unsupported_link_function(self):
        """Unknown link functions raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported link_function"):
            glicko2_link_terms(1500, 1500, 50, link_function="gaussian")  # type: ignore

    def test_logistic_link_terms(self):
        """Test logistic link returns correct properties."""
        mu_i = 100.0
        mu_j = 50.0
        phi_j = 10.0
        
        terms = glicko2_link_terms(mu_i, mu_j, phi_j, link_function="logistic")
        
        g = g_phi_logistic(phi_j)
        z = g * (mu_i - mu_j)
        E = 1.0 / (1.0 + math.exp(-z))
        fisher_info = E * (1.0 - E)
        
        assert terms.g == pytest.approx(g)
        assert terms.z == pytest.approx(z)
        assert terms.E == pytest.approx(E)
        assert terms.fisher_info == pytest.approx(fisher_info)
        assert terms.score_multiplier == pytest.approx(g)

    def test_student_t_link_terms(self):
        """Test student-t link returns correct properties."""
        mu_i = 100.0
        mu_j = 50.0
        phi_j = 10.0
        nu = 7.0
        
        terms = glicko2_link_terms(
            mu_i, mu_j, phi_j, link_function="student_t", student_t_nu=nu
        )
        
        g = g_phi_student_t(phi_j, nu)
        z = g * (mu_i - mu_j)
        
        log_pdf = student_t_dist.logpdf(z, df=nu)
        log_cdf = student_t_dist.logcdf(z, df=nu)
        log_sf = student_t_dist.logsf(z, df=nu)
        
        E = math.exp(log_cdf) if z < 0.0 else 1.0 - math.exp(log_sf)
        fisher_info = math.exp((2.0 * log_pdf) - log_cdf - log_sf)
        score_multiplier = g * math.exp(log_pdf - log_cdf - log_sf)
        
        assert terms.g == pytest.approx(g)
        assert terms.z == pytest.approx(z)
        assert terms.E == pytest.approx(E)
        assert terms.fisher_info == pytest.approx(fisher_info)
        assert terms.score_multiplier == pytest.approx(score_multiplier)

    def test_expected_score_wrapper(self):
        """Test glicko2_expected_score wraps correctly."""
        mu_i, mu_j, phi_j = 10.0, -10.0, 5.0
        
        # Logistic
        E_log_terms = glicko2_link_terms(mu_i, mu_j, phi_j, link_function="logistic")
        E_log_func = glicko2_expected_score(mu_i, mu_j, phi_j, link_function="logistic")
        assert E_log_func == pytest.approx(E_log_terms.E)
        
        # Student T
        E_t_terms = glicko2_link_terms(mu_i, mu_j, phi_j, link_function="student_t")
        E_t_func = glicko2_expected_score(mu_i, mu_j, phi_j, link_function="student_t")
        assert E_t_func == pytest.approx(E_t_terms.E)
