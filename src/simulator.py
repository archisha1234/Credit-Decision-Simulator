"""Risk-adjusted credit exposure simulation and decision recommendation."""

DEFAULT_EXPOSURE_LEVELS = (25000, 50000, 75000, 100000, 150000)


def simulate_decision(
    default_probability,
    exposure_levels,
    lgd=0.45,
    revenue_rate=0.08,
    capital_rate=0.03,
    risk_threshold=0.15,
):
    """Evaluate candidate credit exposures and recommend an optimal decision.

    Args:
        default_probability: Calibrated probability of default in [0, 1].
        exposure_levels: Iterable of positive candidate loan exposures.
        lgd: Loss given default ratio.
        revenue_rate: Expected gross revenue rate on exposure.
        capital_rate: Base capital charge rate scaled by risk and exposure size.
        risk_threshold: Maximum acceptable default probability for approval.

    Returns:
        Tuple of (results, recommendation), where results is a list of per-exposure
        metrics and recommendation is the highest expected-value feasible option
        (or a DECLINE record if none qualify).
    """
    exposures = list(exposure_levels)
    if not exposures:
        raise ValueError("exposure_levels must contain at least one value.")

    max_exposure = max(exposures)
    if max_exposure <= 0:
        raise ValueError("exposure_levels must contain positive values.")

    within_risk_limit = default_probability <= risk_threshold
    results = []

    for exposure in exposures:
        expected_loss = default_probability * exposure * lgd
        expected_revenue = exposure * revenue_rate
        capital_cost = (
            capital_rate
            * exposure
            * (1 + default_probability)
            * (exposure / max_exposure)
        )
        expected_value = expected_revenue - expected_loss - capital_cost

        results.append({
            "exposure": exposure,
            "default_probability": default_probability,
            "expected_loss": expected_loss,
            "expected_revenue": expected_revenue,
            "capital_cost": capital_cost,
            "expected_value": expected_value,
            "within_risk_limit": within_risk_limit,
        })

    feasible = [
        r for r in results
        if r["within_risk_limit"] and r["expected_value"] > 0
    ]

    if not feasible:
        recommendation = {
            "decision": "DECLINE",
            "exposure": 0,
            "default_probability": default_probability,
            "expected_loss": 0,
            "expected_revenue": 0,
            "capital_cost": 0,
            "expected_value": 0,
            "within_risk_limit": False,
        }
    else:
        best = max(feasible, key=lambda item: item["expected_value"])
        recommendation = {
            **best,
            "decision": "APPROVE",
        }

    return results, recommendation
