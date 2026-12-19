"""Finite-sample drift control, not a neural or NASA result.

Run: python drift_control.py
"""
import json
import random


def measure(n, alpha, replicas=3000, horizon=64):
    rng = random.Random(392681)
    # Start every trajectory with 4 rare and n-4 common items.
    p0 = 4 / n
    states = [p0] * replicas
    var = 0.0
    out = []
    for step in range(1, horizon + 1):
        # With probability alpha each draw is from the independent reference.
        rates = [(1 - alpha) * p + alpha * p0 for p in states]
        states = [sum(rng.random() < q for _ in range(n)) / n for q in rates]
        # V(next) = E[q(1-q)]/n + Var(q), with E[q] = p0.
        var = p0 * (1 - p0) / n + (1 - 1 / n) * (1 - alpha)**2 * var
        if step in (1, 8, 32, 64):
            avg = sum(states) / replicas
            distance = sum((p - p0)**2 for p in states) / replicas
            # Monte Carlo uncertainty uses independent trajectories, not draws.
            squares = [(p - p0)**2 for p in states]
            se = (sum((x - distance)**2 for x in squares) /
                  (replicas * (replicas - 1)))**0.5
            assert abs(distance - var) <= 6 * se
            out.append(dict(round=step, mean=avg,
                            absent_now=sum(p == 0 for p in states) / replicas,
                            mse=distance, exact_mse=var, mc_se=se))
    closed_form = p0 * (1 - p0) * (1 - (1 - 1/n)**horizon)
    if alpha == 0:
        assert abs(var - closed_form) < 1e-12
    return dict(n=n, reference_rate=p0, refresh=alpha, replicas=replicas,
                checkpoints=out)


if __name__ == "__main__":
    print(json.dumps([measure(64, 0), measure(64, 0.10)], indent=2))
