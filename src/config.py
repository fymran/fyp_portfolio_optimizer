"""
config.py
=========
Statutory boundaries and baseline parameters for the Shariah-compliant
retail portfolio optimisation framework.

All monetary amounts are in Malaysian Ringgit (MYR).
All rate/return values are expressed as decimals (e.g. 5.25 % → 0.0525).
"""

import numpy as np

# ---------------------------------------------------------------------------
# Asset universe
# ---------------------------------------------------------------------------
ASSETS: list[str] = ["ASB", "TH", "KWSP", "SSPN", "GO+"]
N_ASSETS: int = len(ASSETS)

# Index map for convenient look-up
ASSET_INDEX: dict[str, int] = {name: i for i, name in enumerate(ASSETS)}

# ---------------------------------------------------------------------------
# Expected annual returns vector R  (decimal form)
# Source: standardised historical gross yield means (DATASET/asset data.xlsx
#         and DATASET/TNG GO+.csv; rounded to 2 d.p. from dataset averages)
# ---------------------------------------------------------------------------
#   ASB  : 5.84 %   (2017–2025 9-yr mean, 5.8444%, DATASET/asset data.xlsx)
#   TH   : 3.11 %   (2017–2025 9-yr mean, 3.1056%, DATASET/asset data.xlsx)
#   KWSP : 5.61 %   (2017–2025 9-yr mean, 5.6056%, DATASET/asset data.xlsx)
#   SSPN : 3.76 %   (2017–2025 9-yr mean, 3.7556%, DATASET/asset data.xlsx)
#   GO+  : 2.76 %   (2021–2025 5-yr mean, 2.7560%, DATASET/asset data.xlsx & TNG GO+.csv)
RETURNS: np.ndarray = np.array([0.0584, 0.0311, 0.0561, 0.03760, 0.0276])

# ---------------------------------------------------------------------------
# Normalised liquidity scores  L ∈ [0, 1]^5
# Higher score → more liquid
#   ASB  : 0.7  (redeemable on demand, but subject to counter availability)
#   TH   : 0.7  (withdrawal allowed with notice)
#   KWSP : 0.1  (locked until retirement; limited early withdrawal)
#   SSPN : 0.2  (longer lock-in for tax benefit; partial early withdrawal)
#   GO+  : 1.0  (instant e-wallet redemption)
# ---------------------------------------------------------------------------
LIQUIDITY: np.ndarray = np.array([0.7, 0.7, 0.1, 0.2, 1.0])

# ---------------------------------------------------------------------------
# Statutory ceilings (MYR)
# ---------------------------------------------------------------------------
ASB_CEILING: float = 300_000.0   # Maximum permissible ASB investment per unit holder
GOPLUS_CEILING: float = 20_000.0  # TNG GO+ e-money wallet ceiling

# ---------------------------------------------------------------------------
# Tax-relief parameters
# ---------------------------------------------------------------------------
SSPN_RELIEF_CAP: float = 8_000.0  # Annual SSPN tax-relief statutory ceiling (MYR)

# ---------------------------------------------------------------------------
# Zakat parameters
# ---------------------------------------------------------------------------
ZAKAT_NISAB: float = 25_000.0   # Nisab threshold (MYR); below this, no Zakat liability
ZAKAT_RATE: float = 0.025       # 2.5 % of qualifying holdings

# Assets subject to Zakat (savings/investment instruments that are zakatable).
# Tabung Haji (TH) and KWSP are excluded:
#   • TH  — institution deducts Zakat internally; double-counting risk.
#   • KWSP — EPF contributions are not zakat-eligible until withdrawal.
ZAKAT_ELIGIBLE_ASSETS: list[str] = ["ASB", "SSPN", "GO+"]
ZAKAT_ELIGIBLE_INDICES: list[int] = [ASSET_INDEX[a] for a in ZAKAT_ELIGIBLE_ASSETS]
