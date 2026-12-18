"""Stable, operator-facing exceptions shared by the canary CLI and worker."""


class CanaryRefused(ValueError):
    """Fixed text safe to print without source rows or local secret values."""


class CanaryOutputError(CanaryRefused):
    """The output path cannot safely publish the canary report."""
