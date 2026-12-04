import csv
import re
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.financial_utils.zero_curve import ZeroCurve

TRADE_COLS = ["date", "security_type", "security_name", "issue_name", "trade_type", "no_of_trades",
              "traded_value_cr", "low", "high", "ltp", "ytm", "vwap"]
CORPORATE_TYPES = ("DB", "PT", "ID")
GOVT_TYPES = ("GS",)
DEFAULTS = {"currency": "INR", "country": "IN", "coupon_type": "fixed"}
CRORE = 1e7
FREQ = {"annual": 1, "yearly": 1, "half yearly": 2, "halfyearly": 2, "semi annual": 2, "quarterly": 4, "monthly": 12}
MASTER_ALIASES = {
    "security_type": ("security_type", "sec_type"), "security_name": ("security_name", "security"),
    "issue_name": ("issue_name",), "maturity_date": ("maturity_date", "maturity"),
    "issue_date": ("issue_date", "allotment_date"), "coupon_frequency": ("coupon_frequency", "coupon_freq"),
    "rating": ("rating", "credit_rating"), "isin": ("isin", "isin_number"),
    "coupon_rate": ("coupon", "coupon_rate"),
}
DATE_RE = re.compile(r"^\s*\d{1,2}-[A-Za-z]{3}-\d{2,4}")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def _num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(",", "").str.strip(), errors="coerce")


def _dates(s):
    return pd.to_datetime(s, format="mixed", dayfirst=True, errors="coerce")


def bond_key(sec_type, name, issue) -> str:
    return "|".join(str(x).strip().upper() for x in (sec_type, name, issue))


def parse_coupon(issue_name) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", str(issue_name))
    return float(m.group(1)) if m else None


def read_trades(path) -> pd.DataFrame:
    """Read NSE security-wise price/volume export (tab or comma separated, any preamble)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not DATE_RE.match(line):
            continue
        sep = "\t" if "\t" in line else ","
        cells = next(csv.reader([line], delimiter=sep))
        if len(cells) >= len(TRADE_COLS):
            rows.append([c.strip() for c in cells[:len(TRADE_COLS)]])
    if not rows:
        raise ValueError("no trade rows found: expected NSE columns Date..VWAP (12 fields)")
    return pd.DataFrame(rows, columns=TRADE_COLS)


def clean_trades(raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    df = raw.copy()
    df["trade_date"] = _dates(df["date"])
    for c in ("traded_value_cr", "low", "high", "ltp", "ytm", "vwap", "no_of_trades"):
        df[c] = _num(df[c]).values
    df["bond_id"] = [bond_key(a, b, c) for a, b, c in zip(df.security_type, df.security_name, df.issue_name)]
    report = {"rows": len(df)}
    bad = df["trade_date"].isna() | df["vwap"].isna() | (df["vwap"] <= 0) | df["ytm"].isna()
    report["dropped_invalid"] = int(bad.sum())
    df = df[~bad]
    dup = df.duplicated(["bond_id", "trade_date", "trade_type", "vwap", "traded_value_cr"])
    report["dropped_duplicates"] = int(dup.sum())
    return df[~dup].reset_index(drop=True), report


def to_engine_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Engine trade schema. VWAP is used as clean price; traded value converted crores -> INR."""
    return pd.DataFrame({
        "bond_id": df["bond_id"], "trade_date": df["trade_date"].dt.strftime("%Y-%m-%d"),
        "clean_price": df["vwap"], "dirty_price": np.nan, "yield": df["ytm"], "spread_bps": np.nan,
        "trade_volume": df["traded_value_cr"] * CRORE, "trade_currency": DEFAULTS["currency"],
    }).sort_values(["trade_date", "bond_id"]).reset_index(drop=True)


def read_master(path) -> pd.DataFrame:
    """Read an NSE security/issue master; headers are matched by name, unknown columns are ignored."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    start = next((i for i, l in enumerate(lines) if "maturity" in l.lower()), None)
    if start is None:
        raise ValueError("master file needs a header containing 'Maturity Date'")
    sep = "\t" if "\t" in lines[start] else ","
    df = pd.read_csv(Path(path), skiprows=start, sep=sep, engine="python", encoding="utf-8-sig")
    df.columns = [_norm(c) for c in df.columns]
    out = pd.DataFrame(index=df.index)
    for target, names in MASTER_ALIASES.items():
        col = next((n for n in names if n in df.columns), None)
        out[target] = df[col] if col else np.nan
    for c in ("maturity_date", "issue_date"):
        out[c] = _dates(out[c])
    out["coupon_frequency"] = [_freq(v) for v in out["coupon_frequency"]]
    out["bond_id"] = [bond_key(a, b, c) for a, b, c in zip(out.security_type, out.security_name, out.issue_name)]
    return out.drop_duplicates("bond_id")


def _freq(v):
    if pd.isna(v):
        return np.nan
    n = pd.to_numeric(v, errors="coerce")
    return n if not pd.isna(n) else FREQ.get(str(v).strip().lower(), np.nan)


def build_bonds(df: pd.DataFrame, master: Optional[pd.DataFrame] = None, infer_issuer: bool = False) -> pd.DataFrame:
    """One row per bond in the engine bond schema. Coupon comes from the issue name unless the master has it."""
    b = df.drop_duplicates("bond_id")[["bond_id", "security_type", "security_name", "issue_name"]].copy()
    b["coupon_rate"] = [parse_coupon(x) for x in b["issue_name"]]
    b["currency"], b["country"] = DEFAULTS["currency"], DEFAULTS["country"]
    b["coupon_type"] = np.where(b["coupon_rate"].notna(), DEFAULTS["coupon_type"], None)
    if master is not None:
        m = master.drop(columns=["security_type", "security_name", "issue_name"])
        b = b.merge(m, on="bond_id", how="left", suffixes=("", "_m"))
        b["coupon_rate"] = b["coupon_rate"].fillna(pd.to_numeric(b["coupon_rate_m"], errors="coerce"))
        b = b.drop(columns=["coupon_rate_m"])
    for c in ("maturity_date", "issue_date", "coupon_frequency", "rating", "isin"):
        if c not in b:
            b[c] = np.nan
    if infer_issuer:
        b["issuer_id"] = b["security_name"].str.extract(r"^([A-Za-z]+)")[0].str.upper()
    return b.reset_index(drop=True)


def preprocess(trades_path, master_path=None, corporate_types=CORPORATE_TYPES,
               govt_types=GOVT_TYPES, infer_issuer: bool = False) -> Dict[str, object]:
    df, report = clean_trades(read_trades(trades_path))
    master = read_master(master_path) if master_path else None
    corp = df[df["security_type"].str.upper().isin(corporate_types)]
    govt = df[df["security_type"].str.upper().isin(govt_types)]
    bonds = build_bonds(corp, master, infer_issuer)
    gsec = build_bonds(govt, master)[["bond_id", "maturity_date"]].merge(
        govt[["bond_id", "trade_date", "ytm"]], on="bond_id")
    report.update({"corporate_trades": len(corp), "corporate_bonds": len(bonds), "gsec_trades": len(govt),
                   "other_types_ignored": int(len(df) - len(corp) - len(govt)),
                   "bonds_missing_maturity": int(bonds["maturity_date"].isna().sum()),
                   "bonds_missing_rating": int(bonds["rating"].isna().sum()),
                   "date_range": [str(df.trade_date.min().date()), str(df.trade_date.max().date())] if len(df) else None})
    return {"trades": to_engine_trades(corp), "bonds": bonds, "gsec": gsec, "report": report}


def make_curve_fn(gsec: pd.DataFrame, lookback_days: int = 5, min_tenor: float = 0.25) -> Callable:
    """date -> ZeroCurve using latest G-sec YTMs (percent) as a zero-rate proxy.
    Approximation: yields to maturity are not bootstrapped zero rates. Needs G-sec maturity dates from a master."""
    g = gsec.dropna(subset=["maturity_date"]).copy()

    def curve_at(d):
        d = pd.Timestamp(d)
        w = g[(g["trade_date"] <= d) & (g["trade_date"] > d - pd.Timedelta(days=lookback_days))]
        w = w.sort_values("trade_date").groupby("bond_id").last()
        w = w.assign(tenor=(w["maturity_date"] - d).dt.days / 365.25)
        w = w[w["tenor"] >= min_tenor]
        if w.empty:
            raise ValueError(f"no usable G-sec yields for {d.date()}")
        pts = w.groupby(w["tenor"].round(2))["ytm"].mean().sort_index()
        if len(pts) < 2:
            raise ValueError(f"fewer than 2 distinct G-sec tenors for {d.date()}")
        return ZeroCurve(pts.index.values, pts.values / 100)

    return curve_at


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("trades")
    p.add_argument("--master")
    p.add_argument("--out", default="outputs/processed")
    a = p.parse_args()
    res = preprocess(a.trades, a.master)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in ("trades", "bonds", "gsec"):
        res[k].to_csv(out / f"{k}.csv", index=False)
    print(res["report"])


if __name__ == "__main__":
    main()