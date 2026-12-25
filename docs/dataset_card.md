# Dataset card

## 1. Simulated payments (`synthetic-v1`)

| | |
| --- | --- |
| Purpose | Live demo, tests, drift benchmark |
| Source | `sentinel/simulation/generator.py`, deterministic for a given seed |
| Size | Any; 60,000 for the champion and 40,000 per benchmark run |
| Fraud | About 2% by default |
| Entities | 1,500 customers, 400 merchants, 10 categories |
| Licence | MIT, like the code |

Customers have stable spending habits, home locations and devices. Three fraud patterns are modelled: cloned cards (large, far away, high-value goods), account testing (small, rapid, online, new device) and social engineering (transfers). Legitimate lookalikes of each occur at a constant rate.

The design follows the idea of the simulator in the *Fraud Detection Handbook* (Le Borgne et al., 2022), extended with lookalikes and drift. No code or data was copied.

**Contains no real people, cards or payments.** Card numbers, CVV codes and PINs do not exist in the schema.

**Known weakness:** the amount relative to the customer's average separates fraud with a ROC-AUC of 0.93 by itself. Real fraud is harder.

## 2. ULB credit card fraud

| | |
| --- | --- |
| Purpose | Check that the models work on real transactions |
| Origin | Worldline and the Machine Learning Group of Université Libre de Bruxelles |
| Content | 284,807 European card payments from two days in September 2013, 492 of them fraud (0.17%) |
| Features | 28 principal components, amount, time |
| Obtained from | The public copy used by TensorFlow's tutorials, with `scripts/download_ulb.py` |
| Licence | Listed under the Open Database Licence and Database Contents Licence on Kaggle |
| Redistributed here? | No. The file is ignored by Git. |

1,081 exact duplicate rows are removed before the chronological split. The components are anonymous, so customer behaviour and SentiNel's own features cannot be computed.

## 3. Considered, not used

| Dataset | Reason |
| --- | --- |
| IEEE-CIS Fraud Detection | Requires a Kaggle account and acceptance of competition rules, which restrict redistribution |
| Sparkov simulated transactions | Requires Kaggle; also synthetic, so it adds little beyond the built-in generator |

## Leakage controls

- Rolling features use only earlier transactions and are updated after scoring.
- A merchant's fraud rate uses only labels that have already arrived.
- Splits are chronological. Resampling happens only on training data.
- The [notebook](../notebooks/01_eda.ipynb) checks each feature for suspicious separation.
