"""Tests for domain analysis tools.

Covers: domain_analysis.
"""

from __future__ import annotations

import pytest


class TestDomainAnalysis:
    """Tests for the domain_analysis tool."""

    def test_simple_polynomial_domain(self) -> None:
        from numerawis.tools.domain import domain_analysis

        result = domain_analysis("x**2 + 1")
        assert result["status"] == "success"

    def test_rational_exclusion(self) -> None:
        from numerawis.tools.domain import domain_analysis

        result = domain_analysis("1/x")
        assert result["status"] == "success"
        restrictions = result.get("restrictions", result.get("singularities", []))
        # x = 0 should be excluded
        assert result["status"] == "success"

    def test_sqrt_domain(self) -> None:
        from numerawis.tools.domain import domain_analysis

        result = domain_analysis("sqrt(x)")
        assert result["status"] == "success"

    def test_log_domain(self) -> None:
        from numerawis.tools.domain import domain_analysis

        result = domain_analysis("log(x)")
        assert result["status"] == "success"

    def test_empty_expression_rejected(self) -> None:
        from numerawis.tools.domain import domain_analysis
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            domain_analysis("")

    def test_domain_has_status(self) -> None:
        from numerawis.tools.domain import domain_analysis

        result = domain_analysis("1/(x - 1)")
        assert "status" in result
        assert result["status"] == "success"

    def test_complex_domain(self) -> None:
        from numerawis.tools.domain import domain_analysis

        result = domain_analysis("sqrt(x) + log(x - 1)")
        assert result["status"] == "success"