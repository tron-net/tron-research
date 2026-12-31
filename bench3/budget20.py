"""Deadline calculation; persistent billing supervision remains unimplemented."""
import math


def remaining(*, used_seconds, spent_dollars, hours_cap, dollars_cap,
              actual_hourly_rate, assumed_hourly_rate=.85, reserve_seconds=120):
    values=(used_seconds,spent_dollars,hours_cap,dollars_cap,actual_hourly_rate,assumed_hourly_rate,reserve_seconds)
    if any(not math.isfinite(x) or x < 0 for x in values) or max(actual_hourly_rate,assumed_hourly_rate) <= 0:
        raise ValueError('invalid budget input')
    rate=max(actual_hourly_rate,assumed_hourly_rate)
    return max(0., min(hours_cap*3600-used_seconds, (dollars_cap-spent_dollars)*3600/rate)-reserve_seconds)


def require_projection(remaining_seconds, projected_seconds):
    if not math.isfinite(projected_seconds) or projected_seconds < 0:
        raise ValueError('invalid projected work')
    if 1.15*projected_seconds > remaining_seconds:
        raise TimeoutError('projected remaining work exceeds the Round 20 budget')
