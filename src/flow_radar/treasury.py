"""US Treasury reference calendar for OTR (MMS) and CBOT futures deliverable baskets (Invoice).

Backed by the free, unauthenticated TreasuryDirect Securities Search API
(``https://www.treasurydirect.gov/TA_WS/securities/search``) with daily local
JSON caching, plus deterministic statutory CBOT delivery-basket eligibility rules
for TU, FV, TY, UXY (TN), US, and WN (UB).

All matching helpers operate purely in memory on ``TreasuryCalendar`` so unit
tests and offline runs never require network access.
"""

from __future__ import annotations

import calendar
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

import httpx

TREASURYDIRECT_URL = "https://www.treasurydirect.gov/TA_WS/securities/search"
CACHE_FILENAME = "treasury_securities.json"

_OTR_TERMS: dict[str, str] = {
    "2-Year": "2y",
    "3-Year": "3y",
    "5-Year": "5y",
    "7-Year": "7y",
    "10-Year": "10y",
    "20-Year": "20y",
    "30-Year": "30y",
}

_DELIVERY_MONTH_CODES: dict[int, str] = {3: "H", 6: "M", 9: "U", 12: "Z"}

# Statutory CBOT Treasury futures deliverable-grade remaining-maturity bands
# (months from the 1st of the delivery month), ordered so narrower/more-specific
# contracts (UXY) take precedence over overlapping broader baskets (TY).
# Each entry: (root, security_types, max_orig_years, min_rem_months, max_rem_months)
_CBOT_RULES: tuple[tuple[str, frozenset[str], Optional[float], int, Optional[int]], ...] = (
    ("TU", frozenset({"Note"}), 5.25, 21, 24),
    ("FV", frozenset({"Note"}), 5.25, 50, 63),
    ("UXY", frozenset({"Note"}), 10.25, 113, 120),
    ("TY", frozenset({"Note"}), 10.25, 78, 120),
    ("WN", frozenset({"Bond"}), None, 300, None),
    ("US", frozenset({"Bond"}), None, 180, 299),
)


@dataclass(frozen=True)
class TreasurySecurity:
    """One nominal fixed-rate US Treasury Note or Bond."""

    cusip: str
    security_type: str  # "Note" | "Bond"
    original_term: str  # e.g. "10-Year", "30-Year"
    tenor_label: Optional[str]  # "2y".."30y" for benchmark issues, else None
    issue_date: date
    maturity_date: date
    coupon_pct: float
    announcement_date: Optional[date] = None
    auction_date: Optional[date] = None

    @property
    def original_years(self) -> float:
        return (self.maturity_date - self.issue_date).days / 365.25

    def to_dict(self) -> dict:
        return {
            "cusip": self.cusip,
            "security_type": self.security_type,
            "original_term": self.original_term,
            "tenor_label": self.tenor_label,
            "issue_date": self.issue_date.isoformat(),
            "maturity_date": self.maturity_date.isoformat(),
            "coupon_pct": self.coupon_pct,
            "announcement_date": self.announcement_date.isoformat() if self.announcement_date else None,
            "auction_date": self.auction_date.isoformat() if self.auction_date else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TreasurySecurity":
        return cls(
            cusip=str(d["cusip"]),
            security_type=str(d["security_type"]),
            original_term=str(d["original_term"]),
            tenor_label=d.get("tenor_label"),
            issue_date=date.fromisoformat(d["issue_date"]),
            maturity_date=date.fromisoformat(d["maturity_date"]),
            coupon_pct=float(d["coupon_pct"]),
            announcement_date=date.fromisoformat(d["announcement_date"]) if d.get("announcement_date") else None,
            auction_date=date.fromisoformat(d["auction_date"]) if d.get("auction_date") else None,
        )


@dataclass(frozen=True)
class InvoiceMatch:
    contract: str  # e.g. "TYH7", "TUH7", "UXYH7"
    root: str  # "TU" | "FV" | "TY" | "UXY" | "US" | "WN"
    delivery_month: date  # 1st of delivery month
    maturity_date: date
    cusip: Optional[str] = None

    @property
    def ref(self) -> str:
        return f"{self.contract} Invoice"


@dataclass(frozen=True)
class MmsMatch:
    tenor_label: str  # "2y".."30y" or "OOTR"
    maturity_date: date
    cusip: str
    is_otr: bool  # True for active OTR / WI / recent roll benchmark

    @property
    def ref(self) -> str:
        mon = self.maturity_date.strftime("%b%y")
        return f"{self.tenor_label} MMS ({mon})"


def _is_us_federal_holiday(d: date) -> bool:
    """Fixed and observed US bond-market federal holidays affecting 1st/last business day of Mar/Jun/Sep/Dec."""
    # Juneteenth (Jun 19) and Christmas (Dec 25) don't fall on 1st or last day of Mar/Jun/Sep/Dec,
    # and New Year's Day is Jan 1 (observed Dec 31 if Jan 1 is Saturday).
    if d.month == 12 and d.day == 31 and d.weekday() == 4:
        return True
    # Labor Day (1st Monday of Sep) can fall on Sep 1!
    if d.month == 9 and d.weekday() == 0 and d.day <= 7:
        return True
    return False


def _is_business_day(d: date) -> bool:
    return d.weekday() < 5 and not _is_us_federal_holiday(d)


def first_business_day(year: int, month: int) -> date:
    d = date(year, month, 1)
    while not _is_business_day(d):
        d += timedelta(days=1)
    return d


def last_business_day(year: int, month: int) -> date:
    last_dom = calendar.monthrange(year, month)[1]
    d = date(year, month, last_dom)
    while not _is_business_day(d):
        d -= timedelta(days=1)
    return d


def delivery_dates_for_month(year: int, month: int) -> set[date]:
    """Valid CBOT invoice-swap effective dates for a quarterly delivery month.

    Includes first calendar/business day, last calendar/business day, and (for
    TU/FV) up to 3 business days after month-end.
    """
    last_dom = calendar.monthrange(year, month)[1]
    first_bd = first_business_day(year, month)
    last_bd = last_business_day(year, month)
    dates = {date(year, month, 1), first_bd, date(year, month, last_dom), last_bd}
    # TU/FV allow delivery up to the 3rd business day of the following month
    d = date(year, month, last_dom)
    bd_after = 0
    while bd_after < 3:
        d += timedelta(days=1)
        if _is_business_day(d):
            bd_after += 1
            if bd_after == 3:
                dates.add(d)
    return dates


def _contract_code(root: str, year: int, month: int) -> str:
    return f"{root}{_DELIVERY_MONTH_CODES[month]}{year % 10}"


def _months_between(start: date, end: date) -> int:
    """Whole calendar months from start (1st of delivery month) to end, rounded down to nearest month."""
    months = (end.year - start.year) * 12 + (end.month - start.month)
    # Treasury notes maturing on the 15th or month-end have >= 14 days into the month;
    # CME measures remaining term from the 1st of the delivery month, rounding down
    # to the nearest quarter/month boundary (e.g. 2027-03-01 to 2028-12-31 is 21m 30d -> 22m).
    if end.day >= 28:
        months += 1
    return months


def _parse_iso_date(val: object) -> Optional[date]:
    if not val or val == "null":
        return None
    s = str(val).strip()
    if len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _parse_treasurydirect_rows(rows: Iterable[dict]) -> list[TreasurySecurity]:
    """Deduplicate TreasuryDirect auction rows into one TreasurySecurity per nominal Note/Bond CUSIP."""
    by_cusip: dict[str, TreasurySecurity] = {}
    for row in rows:
        sec_type = str(row.get("securityType") or "").strip()
        if sec_type not in ("Note", "Bond"):
            continue
        if str(row.get("tips") or "").strip().lower() == "yes":
            continue
        if str(row.get("floatingRate") or "").strip().lower() == "yes":
            continue
        cusip = str(row.get("cusip") or "").strip()
        iss = _parse_iso_date(row.get("issueDate"))
        mat = _parse_iso_date(row.get("maturityDate"))
        if not cusip or iss is None or mat is None:
            continue
        rate_raw = row.get("interestRate")
        try:
            cpn = float(rate_raw) if rate_raw not in (None, "", "null") else 0.0
        except (TypeError, ValueError):
            cpn = 0.0
        orig_term = str(row.get("originalSecurityTerm") or row.get("securityTerm") or "").strip()
        tenor_label = _OTR_TERMS.get(orig_term)
        ann = _parse_iso_date(row.get("announcementDate"))
        auc = _parse_iso_date(row.get("recordDate")) or _parse_iso_date(row.get("auctionDate"))

        # Keep the earliest issue_date (original issue) for each CUSIP, updating coupon if newly set
        existing = by_cusip.get(cusip)
        if existing is None or iss < existing.issue_date:
            by_cusip[cusip] = TreasurySecurity(
                cusip=cusip,
                security_type=sec_type,
                original_term=orig_term,
                tenor_label=tenor_label,
                issue_date=iss,
                maturity_date=mat,
                coupon_pct=cpn if cpn > 0 else (existing.coupon_pct if existing else 0.0),
                announcement_date=ann or (existing.announcement_date if existing else None),
                auction_date=auc or (existing.auction_date if existing else None),
            )
        elif existing.coupon_pct == 0.0 and cpn > 0:
            by_cusip[cusip] = TreasurySecurity(
                cusip=existing.cusip,
                security_type=existing.security_type,
                original_term=existing.original_term,
                tenor_label=existing.tenor_label,
                issue_date=existing.issue_date,
                maturity_date=existing.maturity_date,
                coupon_pct=cpn,
                announcement_date=existing.announcement_date,
                auction_date=existing.auction_date,
            )
    return sorted(by_cusip.values(), key=lambda s: (s.maturity_date, s.issue_date, s.cusip))


class TreasuryCalendar:
    """In-memory Treasury OTR and CBOT delivery-basket matcher."""

    def __init__(self, securities: Iterable[TreasurySecurity]) -> None:
        self.securities: tuple[TreasurySecurity, ...] = tuple(securities)
        self._by_maturity: dict[date, list[TreasurySecurity]] = {}
        for sec in self.securities:
            self._by_maturity.setdefault(sec.maturity_date, []).append(sec)
        self._otr_cache: dict[date, dict[date, MmsMatch]] = {}
        self._delivery_cache: dict[int, dict[date, tuple[int, int]]] = {}

    def _delivery_lookup_for_year(self, year: int) -> dict[date, tuple[int, int]]:
        cached = self._delivery_cache.get(year)
        if cached is not None:
            return cached
        mapping: dict[date, tuple[int, int]] = {}
        for y in (year - 1, year, year + 1):
            for m in (3, 6, 9, 12):
                for d in delivery_dates_for_month(y, m):
                    mapping.setdefault(d, (y, m))
        self._delivery_cache[year] = mapping
        return mapping

    def otr_maturities(self, as_of: date) -> dict[date, MmsMatch]:
        """Active OTR + WI + recent-roll benchmark maturities on `as_of`."""
        cached = self._otr_cache.get(as_of)
        if cached is not None:
            return cached

        by_tenor: dict[str, list[TreasurySecurity]] = {}
        for sec in self.securities:
            if sec.tenor_label is None or sec.maturity_date <= as_of:
                continue
            # Active once issued, or when-issued (announced/auctioned within 14d prior to issue)
            wi_start = sec.announcement_date or (sec.issue_date - timedelta(days=10))
            if wi_start <= as_of:
                by_tenor.setdefault(sec.tenor_label, []).append(sec)

        result: dict[date, MmsMatch] = {}
        for tenor, secs in by_tenor.items():
            # Issued securities sorted newest first
            issued = sorted((s for s in secs if s.issue_date <= as_of), key=lambda s: s.issue_date, reverse=True)
            wi = [s for s in secs if s.issue_date > as_of]
            # Current OTR
            if issued:
                otr = issued[0]
                result[otr.maturity_date] = MmsMatch(
                    tenor_label=tenor, maturity_date=otr.maturity_date, cusip=otr.cusip, is_otr=True
                )
                # 1st off-the-run during the 15-day roll window after a new issue
                if len(issued) >= 2 and (as_of - otr.issue_date).days <= 15:
                    prev = issued[1]
                    result.setdefault(
                        prev.maturity_date,
                        MmsMatch(tenor_label=tenor, maturity_date=prev.maturity_date, cusip=prev.cusip, is_otr=True),
                    )
            # When-Issued (upcoming issue already announced/auctioned)
            for s in wi:
                result.setdefault(
                    s.maturity_date,
                    MmsMatch(tenor_label=tenor, maturity_date=s.maturity_date, cusip=s.cusip, is_otr=True),
                )

        self._otr_cache[as_of] = result
        return result

    def match_mms(self, as_of: date, maturity_date: date, *, allow_ootr: bool = False) -> Optional[MmsMatch]:
        """Match a spot-starting swap's maturity date to an active OTR/WI (or OOTR) Treasury."""
        otr = self.otr_maturities(as_of).get(maturity_date)
        if otr is not None:
            return otr
        if not allow_ootr:
            return None
        secs = [s for s in self._by_maturity.get(maturity_date, ()) if s.issue_date <= as_of]
        if not secs:
            return None
        # Prefer the most recently issued security on that maturity date
        best = max(secs, key=lambda s: s.issue_date)
        return MmsMatch(tenor_label="OOTR", maturity_date=maturity_date, cusip=best.cusip, is_otr=False)

    def match_invoice(self, as_of: date, effective_date: date, maturity_date: date) -> Optional[InvoiceMatch]:
        """Match `(effective_date, maturity_date)` to a CBOT Treasury futures invoice spread.

        Requires `effective_date` to be a valid first/last delivery date for a nearby
        quarterly contract (within -1m to +10m of `as_of`), and `maturity_date` to belong
        to an eligible deliverable Treasury in that contract's statutory basket.
        """
        ym = self._delivery_lookup_for_year(effective_date.year).get(effective_date)
        if ym is None:
            return None
        deliv_year, deliv_month = ym
        deliv_first = date(deliv_year, deliv_month, 1)
        # Contract must be active around as_of (current delivery month through ~3 quarters forward)
        gap_days = (deliv_first - as_of).days
        if gap_days < -35 or gap_days > 300:
            return None

        secs = self._by_maturity.get(maturity_date)
        if not secs:
            return None
        issued_secs = [s for s in secs if s.issue_date <= deliv_first]
        if not issued_secs:
            return None

        rem_months = _months_between(deliv_first, maturity_date)
        for root, allowed_types, max_orig_years, min_m, max_m in _CBOT_RULES:
            if rem_months < min_m or (max_m is not None and rem_months > max_m):
                continue
            for sec in issued_secs:
                if sec.security_type not in allowed_types:
                    continue
                if max_orig_years is not None and sec.original_years > max_orig_years:
                    continue
                return InvoiceMatch(
                    contract=_contract_code(root, deliv_year, deliv_month),
                    root=root,
                    delivery_month=deliv_first,
                    maturity_date=maturity_date,
                    cusip=sec.cusip,
                )
        return None


def fetch_treasury_securities(
    *,
    min_maturity: date,
    client: Optional[httpx.Client] = None,
    timeout: float = 20.0,
) -> list[TreasurySecurity]:
    """Fetch nominal US Treasury Notes and Bonds maturing on or after `min_maturity`."""
    own_client = client is None
    http = client or httpx.Client(timeout=timeout)
    rows: list[dict] = []
    try:
        for sec_type in ("Note", "Bond"):
            resp = http.get(
                TREASURYDIRECT_URL,
                params={
                    "format": "json",
                    "type": sec_type,
                    "dateFieldName": "maturityDate",
                    "startDate": min_maturity.isoformat(),
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, list):
                rows.extend(payload)
    finally:
        if own_client:
            http.close()
    return _parse_treasurydirect_rows(rows)


def load_treasury_calendar(
    cache_dir: Optional[Path] = None,
    *,
    min_maturity: Optional[date] = None,
    refresh: bool = False,
    client: Optional[httpx.Client] = None,
) -> Optional[TreasuryCalendar]:
    """Load the US Treasury calendar from local cache, refreshing at most daily from TreasuryDirect.

    Returns ``None`` if offline and no cache exists so callers degrade gracefully.
    """
    today = date.today()
    min_mat = min_maturity or date(today.year - 1, 1, 1)
    cache_file = (Path(cache_dir) / CACHE_FILENAME) if cache_dir is not None else None

    if cache_file is not None and cache_file.exists() and not refresh:
        try:
            payload = json.loads(cache_file.read_text())
            fetched_on = payload.get("fetched_on")
            cached_min = payload.get("min_maturity")
            # Reuse same-day cache if it covers the requested min_maturity
            if fetched_on == today.isoformat() and (cached_min is None or cached_min <= min_mat.isoformat()):
                return TreasuryCalendar(TreasurySecurity.from_dict(r) for r in payload.get("securities", []))
        except (OSError, ValueError, KeyError):
            pass

    try:
        secs = fetch_treasury_securities(min_maturity=min_mat, client=client)
        if secs and cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "fetched_on": today.isoformat(),
                        "min_maturity": min_mat.isoformat(),
                        "fetched_at": datetime.now(timezone.utc).isoformat(),
                        "securities": [s.to_dict() for s in secs],
                    }
                )
            )
            tmp.replace(cache_file)
        if secs:
            return TreasuryCalendar(secs)
    except Exception:
        # Fall back to stale cache if present, else None
        if cache_file is not None and cache_file.exists():
            try:
                payload = json.loads(cache_file.read_text())
                return TreasuryCalendar(TreasurySecurity.from_dict(r) for r in payload.get("securities", []))
            except (OSError, ValueError, KeyError):
                pass
    return None
