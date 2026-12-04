
from typing import Any, Optional, Dict
import math
import re


# ============================================================
# 1. COMMON UTILITIES
# ============================================================

def to_number(value: Any) -> Optional[float]:
    """
    Convert Screener values into numeric values.

    Examples:
        '1,250.50' -> 1250.50
        '15.2%'    -> 15.2
        '(120)'    -> -120.0
        'N/A'      -> None
    """
    if value is None:
        return None

    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None

    text = str(value).strip()

    if text.upper() in ("", "N/A", "NA", "-", "--", "NONE", "NULL"):
        return None

    negative = text.startswith("(") and text.endswith(")")

    text = text.replace(",", "")
    text = text.replace("₹", "").replace("%", "")
    text = text.replace("(", "").replace(")", "")

    match = re.search(r"[-+]?\d*\.?\d+", text)

    if not match:
        return None

    try:
        result = float(match.group())
        if negative:
            result = -abs(result)

        return result if math.isfinite(result) else None

    except ValueError:
        return None


def safe_divide(
    numerator: Any,
    denominator: Any
) -> Optional[float]:

    numerator = to_number(numerator)
    denominator = to_number(denominator)

    if numerator is None or denominator in (None, 0):
        return None

    result = numerator / denominator

    return result if math.isfinite(result) else None


def as_percentage(
    numerator: Any,
    denominator: Any
) -> Optional[float]:

    result = safe_divide(numerator, denominator)

    return result * 100 if result is not None else None


def get_metric(
    data: Dict[str, Any],
    key: str
) -> Optional[float]:

    return to_number(data.get(key))


# ============================================================
# 2. MARKET VALUATION METRICS
# ============================================================

def get_pe_ratio(data: Dict[str, Any]) -> Optional[float]:
    """Return reported Price-to-Earnings ratio."""
    return get_metric(data, "pe_ratio")


def calculate_earnings_yield(
    data: Dict[str, Any]
) -> Optional[float]:
    """Earnings Yield = 1 / P/E * 100."""
    pe = get_pe_ratio(data)

    if pe is None or pe <= 0:
        return None

    return 100 / pe


def get_eps(data: Dict[str, Any]) -> Optional[float]:
    """Return reported EPS."""
    return (
        get_metric(data, "annual_eps")
        if get_metric(data, "annual_eps") is not None
        else get_metric(data, "eps")
    )


def calculate_implied_eps(
    data: Dict[str, Any]
) -> Optional[float]:
    """
    Implied EPS = Current Price / P/E.

    Useful as a consistency check against reported EPS.
    """
    price = get_metric(data, "current_price")
    pe = get_pe_ratio(data)

    if pe is None or pe <= 0:
        return None

    return safe_divide(price, pe)


def get_pb_ratio(data: Dict[str, Any]) -> Optional[float]:
    """Return reported Price-to-Book ratio."""
    return get_metric(data, "pb_ratio")


def get_book_value(data: Dict[str, Any]) -> Optional[float]:
    """Return reported book value per share."""
    return get_metric(data, "book_value")


def calculate_implied_book_value(
    data: Dict[str, Any]
) -> Optional[float]:
    """Implied Book Value = Current Price / P/B."""
    price = get_metric(data, "current_price")
    pb = get_pb_ratio(data)

    if pb is None or pb <= 0:
        return None

    return safe_divide(price, pb)


def get_dividend_yield(
    data: Dict[str, Any]
) -> Optional[float]:
    """Return reported dividend yield in percentage."""
    return get_metric(data, "dividend_yield")


def calculate_implied_dividend_per_share(
    data: Dict[str, Any]
) -> Optional[float]:
    """Annual dividend per share ≈ Price * Dividend Yield / 100."""
    price = get_metric(data, "current_price")
    dividend_yield = get_dividend_yield(data)

    if price is None or dividend_yield is None:
        return None

    return price * dividend_yield / 100


def calculate_market_cap_to_sales(
    data: Dict[str, Any]
) -> Optional[float]:
    """Market Capitalization / Annual Sales."""
    return safe_divide(
        data.get("market_cap"),
        data.get("annual_sales")
    )


def calculate_market_cap_to_profit(
    data: Dict[str, Any]
) -> Optional[float]:
    """Market Capitalization / Annual Net Profit."""
    return safe_divide(
        data.get("market_cap"),
        data.get("annual_net_profit")
    )


# ============================================================
# 3. PROFITABILITY METRICS
# ============================================================

def get_roe(data: Dict[str, Any]) -> Optional[float]:
    """Return reported Return on Equity."""
    return get_metric(data, "roe")


def get_roce(data: Dict[str, Any]) -> Optional[float]:
    """Return reported Return on Capital Employed."""
    return get_metric(data, "roce")


def calculate_operating_margin(
    data: Dict[str, Any],
    quarterly: bool = False
) -> Optional[float]:

    prefix = "quarterly_" if quarterly else "annual_"

    return as_percentage(
        data.get(prefix + "operating_profit"),
        data.get(prefix + "sales")
    )


def calculate_net_profit_margin(
    data: Dict[str, Any],
    quarterly: bool = False
) -> Optional[float]:

    prefix = "quarterly_" if quarterly else "annual_"

    return as_percentage(
        data.get(prefix + "net_profit"),
        data.get(prefix + "sales")
    )


def calculate_calculated_roe(
    data: Dict[str, Any]
) -> Optional[float]:
    """
    Net Profit / Closing Book Equity * 100.

    Uses equity capital + reserves as an approximation
    of book equity. Not necessarily identical to reported ROE.
    """
    net_profit = get_metric(data, "annual_net_profit")

    equity_capital = get_metric(data, "equity_capital")
    reserves = get_metric(data, "reserves")

    if (
        net_profit is None
        or equity_capital is None
        or reserves is None
    ):
        return None

    book_equity = equity_capital + reserves

    return as_percentage(net_profit, book_equity)


def calculate_return_on_assets(
    data: Dict[str, Any]
) -> Optional[float]:
    """Net Profit / Total Assets * 100."""
    return as_percentage(
        data.get("annual_net_profit"),
        data.get("total_assets")
    )


def calculate_asset_turnover(
    data: Dict[str, Any]
) -> Optional[float]:
    """Annual Sales / Total Assets."""
    return safe_divide(
        data.get("annual_sales"),
        data.get("total_assets")
    )


# ============================================================
# 4. DEBT AND BALANCE SHEET METRICS
# ============================================================

def get_debt_to_equity(
    data: Dict[str, Any]
) -> Optional[float]:
    """
    Return Screener's reported Debt-to-Equity ratio.

    Do not substitute total liabilities / equity here.
    """
    return get_metric(data, "debt_to_equity")


def calculate_liabilities_to_assets(
    data: Dict[str, Any]
) -> Optional[float]:
    """Total Liabilities / Total Assets * 100."""
    return as_percentage(
        data.get("total_liabilities"),
        data.get("total_assets")
    )


def calculate_equity_to_assets(
    data: Dict[str, Any]
) -> Optional[float]:
    """Calculated Book Equity / Total Assets * 100."""
    equity_capital = get_metric(data, "equity_capital")
    reserves = get_metric(data, "reserves")
    assets = get_metric(data, "total_assets")

    if None in (equity_capital, reserves, assets):
        return None

    return as_percentage(
        equity_capital + reserves,
        assets
    )


def calculate_liabilities_to_equity(
    data: Dict[str, Any]
) -> Optional[float]:
    """
    Total Liabilities / Calculated Book Equity.

    This is NOT the same as Debt-to-Equity.
    """
    liabilities = get_metric(data, "total_liabilities")
    equity_capital = get_metric(data, "equity_capital")
    reserves = get_metric(data, "reserves")

    if None in (liabilities, equity_capital, reserves):
        return None

    return safe_divide(
        liabilities,
        equity_capital + reserves
    )


def calculate_book_equity(
    data: Dict[str, Any]
) -> Optional[float]:

    equity_capital = get_metric(data, "equity_capital")
    reserves = get_metric(data, "reserves")

    if equity_capital is None or reserves is None:
        return None

    return equity_capital + reserves


def calculate_balance_sheet_difference(
    data: Dict[str, Any]
) -> Optional[float]:
    """
    Total Assets - Total Liabilities - Calculated Book Equity.

    Useful as a basic consistency check.
    """
    assets = get_metric(data, "total_assets")
    liabilities = get_metric(data, "total_liabilities")
    equity = calculate_book_equity(data)

    if None in (assets, liabilities, equity):
        return None

    return assets - liabilities - equity


# ============================================================
# 5. CASH FLOW METRICS
# ============================================================

def get_operating_cash_flow(
    data: Dict[str, Any]
) -> Optional[float]:

    return get_metric(data, "operating_cash_flow")


def get_investing_cash_flow(
    data: Dict[str, Any]
) -> Optional[float]:

    return get_metric(data, "investing_cash_flow")


def get_financing_cash_flow(
    data: Dict[str, Any]
) -> Optional[float]:

    return get_metric(data, "financing_cash_flow")


def calculate_operating_cash_flow_margin(
    data: Dict[str, Any]
) -> Optional[float]:
    """Operating Cash Flow / Annual Sales * 100."""
    return as_percentage(
        data.get("operating_cash_flow"),
        data.get("annual_sales")
    )


def calculate_operating_cash_flow_to_profit(
    data: Dict[str, Any]
) -> Optional[float]:
    """Operating Cash Flow / Net Profit."""
    return safe_divide(
        data.get("operating_cash_flow"),
        data.get("annual_net_profit")
    )


def calculate_investing_cash_flow_ratio(
    data: Dict[str, Any]
) -> Optional[float]:
    """Investing Cash Flow / Operating Cash Flow."""
    return safe_divide(
        data.get("investing_cash_flow"),
        data.get("operating_cash_flow")
    )


def calculate_financing_cash_flow_ratio(
    data: Dict[str, Any]
) -> Optional[float]:
    """Financing Cash Flow / Operating Cash Flow."""
    return safe_divide(
        data.get("financing_cash_flow"),
        data.get("operating_cash_flow")
    )


def calculate_free_cash_flow_proxy(
    data: Dict[str, Any]
) -> Optional[float]:
    """
    Operating Cash Flow + Investing Cash Flow.

    This is only a proxy, not conventional FCF.
    Investing cash flow includes acquisitions, investments
    and other items in addition to capital expenditure.
    """
    operating = get_operating_cash_flow(data)
    investing = get_investing_cash_flow(data)

    if operating is None or investing is None:
        return None

    return operating + investing


def calculate_total_cash_flow(
    data: Dict[str, Any]
) -> Optional[float]:
    """Operating + Investing + Financing Cash Flow."""
    operating = get_operating_cash_flow(data)
    investing = get_investing_cash_flow(data)
    financing = get_financing_cash_flow(data)

    if None in (operating, investing, financing):
        return None

    return operating + investing + financing


# ============================================================
# 6. QUARTERLY METRICS
# ============================================================

def get_quarterly_eps(
    data: Dict[str, Any]
) -> Optional[float]:

    return get_metric(data, "quarterly_eps")


def calculate_quarterly_operating_margin(
    data: Dict[str, Any]
) -> Optional[float]:

    return calculate_operating_margin(data, quarterly=True)


def calculate_quarterly_net_margin(
    data: Dict[str, Any]
) -> Optional[float]:

    return calculate_net_profit_margin(data, quarterly=True)


def calculate_quarterly_annualized_eps(
    data: Dict[str, Any]
) -> Optional[float]:
    """
    Annualized quarterly EPS = Quarterly EPS * 4.

    Run-rate approximation only; not reported annual EPS.
    """
    eps = get_quarterly_eps(data)

    return eps * 4 if eps is not None else None


# ============================================================
# 7. SHAREHOLDING METRICS
# ============================================================

def get_promoter_holding(
    data: Dict[str, Any]
) -> Optional[float]:

    return get_metric(data, "promoter_holding")


def get_fii_holding(
    data: Dict[str, Any]
) -> Optional[float]:

    return get_metric(data, "fii_holding")


def get_dii_holding(
    data: Dict[str, Any]
) -> Optional[float]:

    return get_metric(data, "dii_holding")


def calculate_institutional_holding(
    data: Dict[str, Any]
) -> Optional[float]:
    """FII Holding + DII Holding."""
    fii = get_fii_holding(data)
    dii = get_dii_holding(data)

    if fii is None or dii is None:
        return None

    return fii + dii


def calculate_other_shareholding(
    data: Dict[str, Any]
) -> Optional[float]:
    """100 - Promoter - FII - DII."""
    promoter = get_promoter_holding(data)
    fii = get_fii_holding(data)
    dii = get_dii_holding(data)

    if None in (promoter, fii, dii):
        return None

    return 100 - promoter - fii - dii


# ============================================================
# 8. MASTER FINANCIAL ANALYSIS FUNCTION
# ============================================================

def calculate_all_metrics(
    data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Run all available calculations for one company.

    Returns a structured dictionary that can be saved
    to JSON or converted into a DataFrame.
    """

    return {
        "company": {
            "symbol": data.get("symbol"),
            "name": data.get("company_name")
        },

        "market_valuation": {
            "current_price": get_metric(data, "current_price"),
            "market_cap": get_metric(data, "market_cap"),
            "pe_ratio": get_pe_ratio(data),
            "earnings_yield_pct": calculate_earnings_yield(data),
            "eps": get_eps(data),
            "implied_eps": calculate_implied_eps(data),
            "pb_ratio": get_pb_ratio(data),
            "book_value": get_book_value(data),
            "implied_book_value": calculate_implied_book_value(data),
            "dividend_yield_pct": get_dividend_yield(data),
            "implied_dividend_per_share":
                calculate_implied_dividend_per_share(data),
            "market_cap_to_sales": calculate_market_cap_to_sales(data),
            "market_cap_to_profit": calculate_market_cap_to_profit(data)
        },

        "profitability": {
            "reported_roe_pct": get_roe(data),
            "reported_roce_pct": get_roce(data),
            "calculated_roe_pct": calculate_calculated_roe(data),
            "return_on_assets_pct": calculate_return_on_assets(data),
            "operating_margin_pct": calculate_operating_margin(data),
            "net_profit_margin_pct": calculate_net_profit_margin(data),
            "asset_turnover": calculate_asset_turnover(data)
        },

        "balance_sheet": {
            "reported_debt_to_equity": get_debt_to_equity(data),
            "book_equity": calculate_book_equity(data),
            "liabilities_to_assets_pct":
                calculate_liabilities_to_assets(data),
            "equity_to_assets_pct":
                calculate_equity_to_assets(data),
            "liabilities_to_equity":
                calculate_liabilities_to_equity(data),
            "balance_sheet_difference":
                calculate_balance_sheet_difference(data)
        },

        "cash_flow": {
            "operating_cash_flow": get_operating_cash_flow(data),
            "investing_cash_flow": get_investing_cash_flow(data),
            "financing_cash_flow": get_financing_cash_flow(data),
            "operating_cash_flow_margin_pct":
                calculate_operating_cash_flow_margin(data),
            "operating_cash_flow_to_profit":
                calculate_operating_cash_flow_to_profit(data),
            "investing_cash_flow_ratio":
                calculate_investing_cash_flow_ratio(data),
            "financing_cash_flow_ratio":
                calculate_financing_cash_flow_ratio(data),
            "free_cash_flow_proxy":
                calculate_free_cash_flow_proxy(data),
            "total_cash_flow": calculate_total_cash_flow(data)
        },

        "quarterly": {
            "quarterly_eps": get_quarterly_eps(data),
            "quarterly_annualized_eps":
                calculate_quarterly_annualized_eps(data),
            "operating_margin_pct":
                calculate_quarterly_operating_margin(data),
            "net_profit_margin_pct":
                calculate_quarterly_net_margin(data)
        },

        "shareholding": {
            "promoter_holding_pct": get_promoter_holding(data),
            "fii_holding_pct": get_fii_holding(data),
            "dii_holding_pct": get_dii_holding(data),
            "institutional_holding_pct":
                calculate_institutional_holding(data),
            "other_shareholding_pct":
                calculate_other_shareholding(data)
        }
    }
