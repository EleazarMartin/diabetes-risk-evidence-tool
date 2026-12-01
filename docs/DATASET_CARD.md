# Dataset card

## Identity and provenance

- Dataset name: CDC Diabetes Health Indicators (BRFSS 2015), binary-target extract
- Source owner: Centers for Disease Control and Prevention (Behavioral Risk
  Factor Surveillance System); cleaned extract published on the UCI Machine
  Learning Repository as dataset 891 (doi:10.24432/C53919)
- Retrieval method and date: UCI's server is not reachable from the build
  environment; the identical public CSV
  (`diabetes_binary_health_indicators_BRFSS2015.csv`) was retrieved
  2026-12-01 from a public GitHub mirror and verified against the UCI
  documentation by schema (22 named columns), row count (253,680), and
  target distribution (218,334 / 35,346)
- License or access agreement: CC0 1.0 — CDC BRFSS public-use data
- Immutable version, checksum, or query: raw CSV SHA-256
  `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`;
  `scripts/prepare_diabetes_data.py` refuses any file that does not match
  the expected schema and row count

## Observation and sampling

- What does one row represent? One deidentified adult respondent to the CDC
  BRFSS 2015 random-digit-dial telephone survey
- What population or process produced the rows? Non-institutionalized U.S.
  adults reachable by telephone in 2015, as cleaned into the widely used
  253,680-row extract
- Which units repeat, interact, or depend on one another? None by design: a
  single cross-section with no repeated subjects. 24,206 rows are exact
  duplicates across all 22 columns — expected collisions of coarse
  integer-coded features among distinct respondents, retained as distinct
  observations and distinguished by the synthetic `respondent_id`
- Which time, site, batch, subject, or spatial boundaries matter? Single
  2015 snapshot; no geography is included in the extract, so no spatial
  splits are possible; random stratified splitting is appropriate

## Schema and measurement

All columns are numeric codes; there are no missing values in the extract.

| Column | Type / scale | Meaning |
| --- | --- | --- |
| respondent_id | synthetic int | Positional ID added by `scripts/prepare_diabetes_data.py`; NOT a stable subject key |
| Diabetes_binary | binary target | 1 = diagnosed diabetes or prediabetes, 0 = neither |
| HighBP, HighChol | binary | Told by a professional they have high blood pressure / cholesterol |
| CholCheck | binary | Cholesterol check within 5 years |
| BMI | integer 12–98 | Body mass index |
| Smoker | binary | Smoked ≥100 cigarettes in lifetime |
| Stroke, HeartDiseaseorAttack | binary | History of stroke / CHD or MI |
| PhysActivity | binary | Physical activity in past 30 days outside job |
| Fruits, Veggies | binary | Consumes ≥1/day |
| HvyAlcoholConsump | binary | Heavy drinker (>14/week men, >7/week women) |
| AnyHealthcare | binary | Has any health-care coverage |
| NoDocbcCost | binary | Needed doctor but could not afford it, past year |
| GenHlth | ordinal 1–5 | Self-rated general health (1 excellent – 5 poor) |
| MentHlth | count 0–30 | Days of poor mental health, past 30 days |
| PhysHlth | count 0–30 | Days of poor physical health, past 30 days — **regression target** |
| DiffWalk | binary | Serious difficulty walking/climbing stairs |
| Sex | binary | 0 = female, 1 = male |
| Age | ordinal 1–13 | 5-year age bands (1 = 18–24, 13 = 80+) |
| Education | ordinal 1–6 | Education level |
| Income | ordinal 1–8 | Income band (8 = ≥$75k) |

Leakage notes: all indicators are collected in the same interview, so none is
observed "after" the targets; however, several features are plausible
*consequences* of diabetes (HighBP, GenHlth, DiffWalk), so supervised results
are associational screening evidence, never causal claims. When PhysHlth is
the regression target, `Diabetes_binary` and `PhysHlth` are both excluded
from the shared feature list; `MentHlth` and `GenHlth` remain as features and
their dominance is examined in failure analysis.

## Data access and privacy

- Committed: the stratified 800-row fixture
  `data/fixtures/diabetes_brfss2015_fixture.csv` (public, deidentified,
  CC0 — lawful to commit) and `scripts/prepare_diabetes_data.py`
- Local only: the full 253,680-row analysis copy under git-ignored
  `data/local/`
- Credentials: none required; the data are public
- CI fixture: stratified sample of 400 rows per target class,
  `random_state = 438`, full schema preserved; verifies structure and
  transformations, not generalization

## Representativeness and limitations

- Self-reported survey measures with recall and social-desirability bias
- Captures only *diagnosed* diabetes/prediabetes; undiagnosed cases appear
  as negatives, so prevalence and recall are understated
- Telephone-survey frame under-represents households without phones and
  institutionalized adults
- 2015 cross-section; prevalence, behavior, and care access have shifted
  since
- Income/education bands are coarse; BMI is integer-truncated with a long
  right tail (max 98) containing probable measurement error
- The dataset is not evidence about children, non-U.S. populations, or
  clinical (laboratory-confirmed) diabetes status
