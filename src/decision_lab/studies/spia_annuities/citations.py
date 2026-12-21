"""Verified primary-source citations for Study 03 (SPIAs & The Annuity Puzzle)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Citation:
    """Published actuarial, public-finance, or official government source backing Study 03."""

    id: str
    short: str
    full: str
    url: str | None = None


YAARI_1965 = Citation(
    id="yaari_1965",
    short="Yaari (1965), Rev. Econ. Stud.",
    full=(
        "Yaari, M. E. (1965). Uncertain Lifetime, Life Insurance, and the Theory of the Consumer. "
        "The Review of Economic Studies, 32(2), 137–150."
    ),
    url="https://academic.oup.com/restud/article-abstract/32/2/137/1555438",
)

MITCHELL_ET_AL_1999 = Citation(
    id="mitchell_et_al_1999",
    short="Mitchell et al. (1999), AER",
    full=(
        "Mitchell, O. S., Poterba, J. M., Warshawsky, M. J., & Brown, J. R. (1999). "
        "New Evidence on the Money's Worth of Individual Annuities. "
        "American Economic Review, 89(5), 1299–1318."
    ),
    url="https://www.aeaweb.org/articles?id=10.1257/aer.89.5.1299",
)

FINKELSTEIN_POTERBA_2002 = Citation(
    id="finkelstein_poterba_2002",
    short="Finkelstein & Poterba (2002), Econ. J.",
    full=(
        "Finkelstein, A., & Poterba, J. (2002). Selection Effects in the United Kingdom "
        "Individual Annuities Market. The Economic Journal, 112(476), 28–50."
    ),
    url="https://www.nber.org/papers/w7168",
)

FINKELSTEIN_POTERBA_2004 = Citation(
    id="finkelstein_poterba_2004",
    short="Finkelstein & Poterba (2004), JPE",
    full=(
        "Finkelstein, A., & Poterba, J. (2004). Adverse Selection in Insurance Markets: "
        "Policyholder Evidence from the U.K. Annuity Market. "
        "Journal of Political Economy, 112(1), 183–208."
    ),
    url="https://economics.mit.edu/sites/default/files/publications/379936.pdf",
)

DAVIDOFF_BROWN_DIAMOND_2005 = Citation(
    id="davidoff_brown_diamond_2005",
    short="Davidoff, Brown & Diamond (2005), AER",
    full=(
        "Davidoff, T., Brown, J. R., & Diamond, P. A. (2005). Annuities and Individual Welfare. "
        "American Economic Review, 95(5), 1573–1590."
    ),
    url="https://www.aeaweb.org/articles?id=10.1257/000282805775014281",
)

BROWN_2007 = Citation(
    id="brown_2007",
    short="Brown (2007), NBER w13537",
    full=(
        "Brown, J. R. (2007). Rational and Behavioral Perspectives on the Role of Annuities "
        "in Retirement Planning. NBER Working Paper No. 13537 (in Lusardi, ed., Overcoming the "
        "Saving Slump, University of Chicago Press, 2009)."
    ),
    url="https://www.nber.org/papers/w13537",
)

POTERBA_SOLOMON_2025 = Citation(
    id="poterba_solomon_2025",
    short="Poterba & Solomon (2025), NBER w28557",
    full=(
        "Poterba, J. M., & Solomon, A. (2021, rev. Oct. 2025). New Evidence on the Money's Worth "
        "of Immediate and Deferred Individual Annuities. NBER Working Paper No. 28557."
    ),
    url="https://www.nber.org/papers/w28557",
)

SSA_LIFE_TABLE_2023 = Citation(
    id="ssa_life_table_2023",
    short="SSA Period Life Table (2023 / 2026 Trustees Report)",
    full=(
        "Social Security Administration, Office of the Chief Actuary (2026). Actuarial Life Table: "
        "Period Life Table, 2023 (2026 Trustees Report)."
    ),
    url="https://www.ssa.gov/oact/STATS/table4c6.html",
)

SSA_DRC_RULES = Citation(
    id="ssa_drc_rules",
    short="SSA Delayed Retirement Credits",
    full=(
        "Social Security Administration. Delayed Retirement Credits & Early or Delayed Retirement "
        "Benefit Adjustments (Full Retirement Age 67 for 1960+ birth cohorts)."
    ),
    url="https://www.ssa.gov/benefits/retirement/planner/delayret.html",
)

SOA_2012_IAM = Citation(
    id="soa_2012_iam",
    short="Society of Actuaries (2011), 2012 Annuity Mortality",
    full=(
        "Society of Actuaries & American Academy of Actuaries Payout Annuity Table Team (2011). "
        "2012 Individual Annuity Reserving Report & Table (2012 IAM Basic Tables 2581/2582)."
    ),
    url="https://www.soa.org/resources/experience-studies/2011/2012-ind-annuity-reserving-rpt/",
)

GRUBER_MIT_14_41 = Citation(
    id="gruber_mit_14_41",
    short="Gruber (2024), Public Finance / MIT 14.41",
    full=(
        "Gruber, J. (2024). Public Finance and Public Policy (7th ed., Ch. 12–13) & MIT "
        "OpenCourseWare 14.41: Social Insurance Theory and Social Security."
    ),
    url="https://ocw.mit.edu/courses/14-41-public-finance-and-public-policy-fall-2024/",
)

METHODOLOGY_CITATIONS: tuple[Citation, ...] = (
    YAARI_1965,
    MITCHELL_ET_AL_1999,
    FINKELSTEIN_POTERBA_2004,
    DAVIDOFF_BROWN_DIAMOND_2005,
    BROWN_2007,
    POTERBA_SOLOMON_2025,
    SSA_LIFE_TABLE_2023,
    SOA_2012_IAM,
    SSA_DRC_RULES,
    GRUBER_MIT_14_41,
)

ALL_CITATIONS: tuple[Citation, ...] = (
    *METHODOLOGY_CITATIONS,
    FINKELSTEIN_POTERBA_2002,
)
