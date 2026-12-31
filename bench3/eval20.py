"""Small statistical primitives for a future complete Round 20 evaluator."""
import math
import statistics


def interval(values):
    """Three paired seeds use the specified two-degree-of-freedom t multiplier."""
    values = list(values)
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError('finite seed values required')
    mean = statistics.mean(values)
    if len(values) != 3:
        return {'n':len(values), 'mean':mean, 'low':None, 'high':None}
    half = 4.303 * statistics.stdev(values) / math.sqrt(3)
    return {'n':3, 'mean':mean, 'low':mean-half, 'high':mean+half}


def paired_interval(left, right):
    if set(left) != set(right):
        raise ValueError('paired comparisons require identical seeds')
    return interval(left[key]-right[key] for key in sorted(left))


def bpb(total_nats, utf8_bytes):
    if not math.isfinite(total_nats) or total_nats < 0 or utf8_bytes <= 0:
        raise ValueError('invalid NLL or byte count')
    return total_nats / (math.log(2)*utf8_bytes)
