from pydantic import BaseModel, Field

from app.tools.registry import ToolSpec


class FinanceCalcArgs(BaseModel):
    metric: str = Field(
        description="One of: debt_to_equity, current_ratio, net_margin, roe, ltv, dscr"
    )
    numerator: float
    denominator: float = Field(gt=0)


def compute_financial_ratio(metric: str, numerator: float, denominator: float) -> dict[str, float | str]:
    ratio = numerator / denominator
    pct_metrics = {"net_margin", "roe", "ltv"}
    formatted = f"{ratio * 100:.2f}%" if metric in pct_metrics else f"{ratio:.2f}x"
    return {
        "metric": metric,
        "numerator": numerator,
        "denominator": denominator,
        "value": round(ratio, 4),
        "formatted": formatted,
    }


def make_finance_calc_tool() -> ToolSpec:
    async def _run(args: FinanceCalcArgs) -> dict[str, float | str]:
        return compute_financial_ratio(args.metric, args.numerator, args.denominator)

    return ToolSpec(
        name="compute_financial_ratio",
        description="Deterministically calculate banking/finance ratios (LTV, DSCR, Debt/Equity, Current Ratio, ROE, Net Margin).",
        args_schema=FinanceCalcArgs,
        handler=_run,
        allowed_domains=("banking", "finance", "general"),
        timeout_seconds=5.0,
    )
