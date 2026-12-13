"""Small, versioned EPS reference set for the research-agent screencast.

Consensus values are frozen pre-release estimates; reported values come from
the issuer's release. Refresh deliberately by changing ``BENCHMARK_VERSION``.
"""

from __future__ import annotations

BENCHMARK_VERSION = "eps-2026-12-11-v1"

EPS_BENCHMARK: dict[tuple[str, str], dict[str, object]] = {
    ("AAPL", "FY2026 Q4"): {
        "reported": 2.10,
        "consensus": 1.99,
        "basis": "GAAP diluted",
        "accuracy_source": "https://apnews.com/article/9698be9e0226091a537611382144eb44",
        "reference_sources": [
            {
                "url": "https://www.sec.gov/Archives/edgar/data/320193/000032019326000024/a8-kex991q4202609262026.htm",
                "title": "Apple FY2026 Q4 earnings release (SEC Exhibit 99.1)",
                "retrieved_at": "2026-12-11T00:00:00Z",
            },
            {
                "url": "https://apnews.com/article/9698be9e0226091a537611382144eb44",
                "title": "AP: Apple FY2026 Q4 EPS and FactSet analyst estimate",
                "retrieved_at": "2026-12-11T00:00:00Z",
            },
        ],
    },
    ("MSFT", "FY2027 Q1"): {
        "reported": 4.92,
        "consensus": 4.72,
        "basis": "GAAP diluted",
        "accuracy_source": "https://bbn.kiwoom.com/rfCC1723",
        "reference_sources": [
            {
                "url": "https://www.microsoft.com/en-us/Investor/earnings/FY-2027-Q1/press-release-webcast",
                "title": "Microsoft FY27 Q1 earnings release",
                "retrieved_at": "2026-12-11T00:00:00Z",
            },
            {
                "url": "https://bbn.kiwoom.com/rfCC1723",
                "title": "Microsoft FY27 Q1 EPS and Bloomberg GAAP consensus",
                "retrieved_at": "2026-12-11T00:00:00Z",
            },
        ],
    },
    ("GOOG", "FY2026 Q3"): {
        "reported": 2.12,
        "consensus": 3.02,
        "basis": "GAAP diluted",
        "accuracy_source": "https://advantage.factset.com/hubfs/Website/Resources%20Section/Research%20Desk/Earnings%20Insight/EarningsInsight_103026.pdf",
        "reference_sources": [
            {
                "url": "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000080/googexhibit991q32026.htm",
                "title": "Alphabet Q3 2026 earnings release (SEC Exhibit 99.1)",
                "retrieved_at": "2026-12-11T00:00:00Z",
            },
            {
                "url": "https://advantage.factset.com/hubfs/Website/Resources%20Section/Research%20Desk/Earnings%20Insight/EarningsInsight_103026.pdf",
                "title": "FactSet Q3 2026 actual versus estimated EPS",
                "retrieved_at": "2026-12-11T00:00:00Z",
            },
        ],
    },
}
