"""Paired-comparison link helpers for Glicko-2.

This module centralizes the link-specific terms needed by the Glicko-2 engine
and prediction path. The default logistic path preserves the current behavior
exactly; the Student-t path is an experimental alternative for Glicko-2 only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import t as student_t_dist

from glicko.config import LinkFunction


@dataclass(frozen=True, slots=True)
class Glicko2LinkTerms:
    """Link-specific quantities for one opponent contribution."""

    g: float
    z: float
    E: float
    fisher_info: float
    score_multiplier: float


def g_phi_logistic(phi_j: float) -> float:
    """Canonical Glicko-2 logistic attenuation."""
    phi_j = float(phi_j)
    return 1.0 / math.sqrt(1.0 + (3.0 * phi_j * phi_j) / (math.pi * math.pi))


def g_phi_student_t(phi_j: float, nu: float) -> float:
    """Student-t attenuation that matches the requested variance scaling."""
    phi_j = float(phi_j)
    nu = float(nu)
    if nu <= 2.0:
        raise ValueError(f"student_t_nu must be > 2.0, got {nu!r}")
    factor = (3.0 * (nu - 2.0)) / (nu * math.pi * math.pi)
    return 1.0 / math.sqrt(1.0 + factor * phi_j * phi_j)


def glicko2_link_terms(
    mu_i: float,
    mu_j: float,
    phi_j: float,
    *,
    link_function: LinkFunction = "logistic",
    student_t_nu: float = 7.0,
) -> Glicko2LinkTerms:
    """Return link-specific terms for one Glicko-2 paired comparison."""
    mu_i = float(mu_i)
    mu_j = float(mu_j)
    phi_j = float(phi_j)

    if link_function == "logistic":
        g = g_phi_logistic(phi_j)
        z = g * (mu_i - mu_j)
        E = 1.0 / (1.0 + math.exp(-z))
        fisher_info = E * (1.0 - E)
        return Glicko2LinkTerms(
            g=float(g),
            z=float(z),
            E=float(E),
            fisher_info=float(fisher_info),
            score_multiplier=float(g),
        )

    if link_function == "student_t":
        g = g_phi_student_t(phi_j, student_t_nu)
        z = g * (mu_i - mu_j)
        nu = float(student_t_nu)
        log_pdf = float(student_t_dist.logpdf(z, df=nu))
        log_cdf = float(student_t_dist.logcdf(z, df=nu))
        log_sf = float(student_t_dist.logsf(z, df=nu))
        E = math.exp(log_cdf) if z < 0.0 else 1.0 - math.exp(log_sf)
        fisher_info = math.exp((2.0 * log_pdf) - log_cdf - log_sf)
        score_multiplier = g * math.exp(log_pdf - log_cdf - log_sf)
        return Glicko2LinkTerms(
            g=float(g),
            z=float(z),
            E=float(E),
            fisher_info=float(fisher_info),
            score_multiplier=float(score_multiplier),
        )

    raise ValueError(f"Unsupported link_function: {link_function!r}")


def glicko2_expected_score(
    mu_i: float,
    mu_j: float,
    phi_j: float,
    *,
    link_function: LinkFunction = "logistic",
    student_t_nu: float = 7.0,
) -> float:
    """Return the scalar expected score for a Glicko-2 paired comparison."""
    return float(
        glicko2_link_terms(
            mu_i,
            mu_j,
            phi_j,
            link_function=link_function,
            student_t_nu=student_t_nu,
        ).E
    )
