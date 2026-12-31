"""Round 13 integer FLOP ledger.

All accounting is done with exact integer arithmetic.  One matrix
multiply-accumulate is charged six FLOPs (forward multiply and add, plus the
two backward products).  Scans, pointwise operations and reductions are
deliberately excluded from the training FLOP count.
"""
from __future__ import annotations

import math
import numbers

from torch import nn

TOTAL_FLOPS = 62_418_000_000_000_000
QUOTED_WEB_FLOPS = 48_066_000_000_000_000
QUOTED_CHAT_FLOPS = 14_351_000_000_000_000
QUOTED_TOTAL_FLOPS = QUOTED_WEB_FLOPS + QUOTED_CHAT_FLOPS
STAGE_TOLERANCE = 1_000_000_000_000
FULL_TRON_FLOPS = 228_092_928
FLOPS_METHOD = "training matmul estimate including triangular attention"


def nearest_div(numerator: int, denominator: int) -> int:
    """Nearest integer division, rounding halves up, using integer math."""
    numerator = int(numerator)
    denominator = int(denominator)
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    if numerator < 0:
        return -nearest_div(-numerator, denominator)
    return (numerator + denominator // 2) // denominator


def linear_weights(module: nn.Module | None) -> int:
    """Sum the weight elements of executed nn.Linear projections in module."""
    if module is None:
        return 0
    return sum(
        m.weight.numel()
        for m in module.modules()
        if isinstance(m, nn.Linear) and m.weight is not None
    )


def parameter_count(model: nn.Module) -> int:
    """Count all parameters separately from the executed-matrix ledger."""
    return sum(p.numel() for p in model.parameters())


def _is_transformer(model: nn.Module) -> bool:
    return hasattr(model, "blocks") and hasattr(model, "position")


def _is_tron(model: nn.Module) -> bool:
    return all(hasattr(model, name) for name in (
        "columns", "router", "workspace", "planes", "logic", "output"))


def _transformer_cost(model: nn.Module) -> int:
    """Independent control ledger; agrees with mindbench.run.flops_per_token."""
    c = model.cfg
    d = int(c.width)
    layers = int(c.layers)
    macs = d * int(c.vocab) + d * d  # tied projection and output transform
    inner = int(model.blocks[0].linear1.out_features)
    # QKV, output, FFN, and the two triangular attention products per block.
    macs += layers * (4 * d * d + 2 * d * inner + (int(c.context) + 1) * d)
    return 6 * macs


def _tron_cost(model: nn.Module) -> int:
    c = model.cfg
    d = int(c.width)
    vocab = int(c.vocab)
    k = 4 if bool(c.sparse) else 8
    visits = k + 2 * int(bool(c.adaptive))
    macs = (
        d * vocab
        + linear_weights(model.output)
        + linear_weights(model.planes)
        + linear_weights(model.columns)
        + linear_weights(model.router.route)
        + 4 * linear_weights(model.logic)
        + visits * linear_weights(model.router.tick)
        + (linear_weights(model.workspace) if bool(c.workspace) else 0)
    )
    independent = 6 * macs
    # Verify the model's own contract when it exposes flops().
    if hasattr(model, "flops"):
        try:
            claimed = int(model.flops())
        except Exception as error:  # pragma: no cover - defensive
            raise ValueError(f"model.flops() failed: {error}") from error
        if claimed != independent:
            raise ValueError(
                f"model.flops()={claimed} disagrees with independent ledger {independent}"
            )
    return independent


def cost(model: nn.Module) -> int:
    """Estimated training matrix FLOPs per input token."""
    if _is_transformer(model):
        value = _transformer_cost(model)
        # Verify against the shared control implementation when available.
        try:
            from mindbench.run import flops_per_token
            shared = int(flops_per_token(model))
        except Exception:
            shared = value
        if shared != value:
            raise ValueError(
                f"control ledger {value} disagrees with flops_per_token {shared}"
            )
        return value
    if _is_tron(model):
        return _tron_cost(model)
    # A plain model with cfg only: use the control formula when possible.
    if hasattr(model, "cfg") and hasattr(model, "linear1"):
        return _transformer_cost(model)
    raise TypeError(f"Unsupported model for ledger.cost: {type(model).__name__}")


def budgets(per_token: int) -> tuple[int, int]:
    """Default equal-FLOP token budgets (web, chat), using integer rounding.

    Total input tokens are round(N/F).  The web share uses the ratio of the
    two quoted stage figures (48066 / 62417), and chat receives the remainder
    so the total is exactly round(N/F).
    """
    f = int(per_token)
    if f <= 0:
        raise ValueError("per_token must be positive")
    total = nearest_div(TOTAL_FLOPS, f)
    web = nearest_div(TOTAL_FLOPS * (QUOTED_WEB_FLOPS // STAGE_TOLERANCE),
                      (QUOTED_TOTAL_FLOPS // STAGE_TOLERANCE) * f)
    return web, total - web


def stage_budgets(per_token: int, historical_web_flops: int | None = None) -> tuple[int, int]:
    """Runtime stage budgets.

    With an exact historical web FLOP figure, round that figure by the
    current per-token cost and give the remainder to chat.  Without one use
    the default rounded split.
    """
    f = int(per_token)
    if f <= 0:
        raise ValueError("per_token must be positive")
    if historical_web_flops is None:
        return budgets(f)
    total = nearest_div(TOTAL_FLOPS, f)
    web = nearest_div(int(historical_web_flops), f)
    return web, total - web


def ledger_record(per_token: int, web_tokens: int, chat_tokens: int,
                  historical: dict | None = None, *, requested: tuple[int, int] | None = None,
                  enforce: bool = True) -> dict:
    """Build and optionally check the published integer ledger.

    ``requested`` defaults to the default :func:`budgets` split.  Historical
    values, when supplied, contain exact web/chat token and FLOP figures.
    ``enforce`` checks the full-run constraints; toy smoke runs pass False
    and explicitly record that the checks were not enforced.
    """
    f = int(per_token)
    if f <= 0:
        raise ValueError("per_token must be positive")
    web_tokens = int(web_tokens)
    chat_tokens = int(chat_tokens)
    if web_tokens < 0 or chat_tokens < 0:
        raise ValueError("token counts must be nonnegative")
    default_web, default_chat = budgets(f)
    if requested is None:
        requested = (default_web, default_chat)
    rw, rc = int(requested[0]), int(requested[1])
    total_tokens = web_tokens + chat_tokens
    req_total_tokens = rw + rc
    actual_web_flops = web_tokens * f
    actual_chat_flops = chat_tokens * f
    actual_total_flops = actual_web_flops + actual_chat_flops
    req_web_flops = rw * f
    req_chat_flops = rc * f
    req_total_flops = req_total_tokens * f

    hist = historical or {}
    hist_web_tokens = hist.get("web_tokens")
    hist_chat_tokens = hist.get("chat_tokens")
    hist_web_flops = hist.get("web_flops", hist.get("web_training_flops"))
    hist_chat_flops = hist.get("chat_flops", hist.get("chat_training_flops"))
    if hist_web_flops is None and hist_web_tokens is not None:
        hist_web_flops = int(hist_web_tokens) * f
    if hist_chat_flops is None and hist_chat_tokens is not None:
        hist_chat_flops = int(hist_chat_tokens) * f
    hist_total_tokens = hist.get("total_tokens")
    if hist_total_tokens is None and hist_web_tokens is not None and hist_chat_tokens is not None:
        hist_total_tokens = int(hist_web_tokens) + int(hist_chat_tokens)
    hist_total_flops = hist.get("total_flops")
    if hist_total_flops is None and hist_web_flops is not None and hist_chat_flops is not None:
        hist_total_flops = int(hist_web_flops) + int(hist_chat_flops)

    residuals = {
        "actual_minus_target_total_flops": actual_total_flops - TOTAL_FLOPS,
        "requested_minus_target_total_flops": req_total_flops - TOTAL_FLOPS,
        "actual_web_minus_quoted_flops": actual_web_flops - QUOTED_WEB_FLOPS,
        "actual_chat_minus_quoted_flops": actual_chat_flops - QUOTED_CHAT_FLOPS,
        "actual_total_minus_quoted_flops": actual_total_flops - QUOTED_TOTAL_FLOPS,
        "requested_web_minus_quoted_flops": req_web_flops - QUOTED_WEB_FLOPS,
        "requested_chat_minus_quoted_flops": req_chat_flops - QUOTED_CHAT_FLOPS,
    }
    if hist_web_flops is not None:
        residuals["actual_web_minus_historical_flops"] = actual_web_flops - int(hist_web_flops)
    if hist_chat_flops is not None:
        residuals["actual_chat_minus_historical_flops"] = actual_chat_flops - int(hist_chat_flops)
    if hist_total_flops is not None:
        residuals["actual_total_minus_historical_flops"] = actual_total_flops - int(hist_total_flops)

    def ratio(num, den):
        if den in (None, 0):
            return None
        return num / den

    ratios = {
        "actual_total_over_target": ratio(actual_total_flops, TOTAL_FLOPS),
        "actual_web_over_quoted": ratio(actual_web_flops, QUOTED_WEB_FLOPS),
        "actual_chat_over_quoted": ratio(actual_chat_flops, QUOTED_CHAT_FLOPS),
        "actual_total_over_quoted_total": ratio(actual_total_flops, QUOTED_TOTAL_FLOPS),
        "actual_web_tokens_over_historical": ratio(web_tokens, hist_web_tokens),
        "actual_chat_tokens_over_historical": ratio(chat_tokens, hist_chat_tokens),
        "actual_total_tokens_over_historical": ratio(total_tokens, hist_total_tokens),
        "actual_web_over_historical": ratio(actual_web_flops, hist_web_flops),
        "actual_chat_over_historical": ratio(actual_chat_flops, hist_chat_flops),
        "actual_total_over_historical": ratio(actual_total_flops, hist_total_flops),
    }

    total_ok = abs(actual_total_flops - TOTAL_FLOPS) * 2 <= f
    web_ok = abs(actual_web_flops - QUOTED_WEB_FLOPS) <= STAGE_TOLERANCE + f
    chat_ok = abs(actual_chat_flops - QUOTED_CHAT_FLOPS) <= STAGE_TOLERANCE + f
    checks = {
        "total_within_half_token": bool(total_ok),
        "web_within_1e12_plus_token": bool(web_ok),
        "chat_within_1e12_plus_token": bool(chat_ok),
        "enforced": bool(enforce),
        "exact_total_unrounded": bool(actual_total_flops == TOTAL_FLOPS),
    }
    checks["all"] = bool(total_ok and web_ok and chat_ok)
    if enforce and not checks["all"]:
        failed = [k for k in ("total_within_half_token", "web_within_1e12_plus_token",
                              "chat_within_1e12_plus_token") if not checks[k]]
        raise ValueError(
            "FLOP ledger constraint failed: "
            + ", ".join(failed)
            + f" (total={actual_total_flops}, web={actual_web_flops}, chat={actual_chat_flops}, F={f})"
        )

    record = {
        "flops_method": FLOPS_METHOD,
        "flops_per_token": f,
        "target_total_flops": TOTAL_FLOPS,
        "quoted": {
            "web_flops": QUOTED_WEB_FLOPS,
            "chat_flops": QUOTED_CHAT_FLOPS,
            "total_flops": QUOTED_TOTAL_FLOPS,
            "note": "quoted stage figures sum short of target by 1e12 FLOPs",
        },
        "requested": {
            "web_tokens": rw,
            "chat_tokens": rc,
            "total_tokens": req_total_tokens,
            "web_flops": req_web_flops,
            "chat_flops": req_chat_flops,
            "total_flops": req_total_flops,
        },
        "actual": {
            "web_tokens": web_tokens,
            "chat_tokens": chat_tokens,
            "total_tokens": total_tokens,
            "web_flops": actual_web_flops,
            "chat_flops": actual_chat_flops,
            "total_flops": actual_total_flops,
        },
        "residuals": residuals,
        "ratios": ratios,
        "checks": checks,
    }
    if hist:
        record["historical"] = {
            "web_tokens": hist_web_tokens,
            "chat_tokens": hist_chat_tokens,
            "total_tokens": hist_total_tokens,
            "web_flops": int(hist_web_flops) if hist_web_flops is not None else None,
            "chat_flops": int(hist_chat_flops) if hist_chat_flops is not None else None,
            "total_flops": int(hist_total_flops) if hist_total_flops is not None else None,
            **{k: v for k, v in hist.items() if k not in (
                "web_tokens", "chat_tokens", "total_tokens", "web_flops", "chat_flops",
                "total_flops", "web_training_flops", "chat_training_flops")},
        }
    return record


def flip_token(x) -> bool:
    """Small helper for tests: the sign of an integer residual as a direction."""
    if not isinstance(x, numbers.Integral):
        x = int(x)
    return bool(x >= 0)
