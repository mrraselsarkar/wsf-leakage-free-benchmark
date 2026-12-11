# Screening protocol: wind speed forecasting review (titles and abstracts)

You screen bibliographic records for a review of wind speed forecasting. Each record shows an OpenAlex id,
the year, the document type, the venue, the title and the abstract. About a third of the records have no
abstract; judge those from the title. Judge every record on its own. Use nothing but the text of the record.

## Decision

**Include** a record when BOTH hold:
1. It reports a study (original research, a conference paper, a book chapter, a preprint, or a review) and
2. its subject is the forecasting of **wind speed** (or wind velocity, wind gusts, or wind speed and direction)
   of the near-surface or boundary-layer atmosphere **ahead in time**, at a point, a turbine, a wind farm, a
   station, a region or a grid. Any horizon counts, from seconds to a season. Any application counts:
   wind energy, power systems, aviation at airports, shipping, railways, bridges, agriculture, general
   meteorology. This includes:
   - statistical, machine learning, deep learning, hybrid and decomposition models;
   - numerical weather prediction (NWP), ensembles, machine learning weather models and their
     post-processing, correction, downscaling of forecasts, or verification of their wind speed forecasts;
   - studies that forecast wind speed as a step toward forecasting wind power;
   - measure-correlate-predict (MCP) and long-term wind resource prediction at a site (horizon class LT);
   - seasonal and sub-seasonal wind speed forecasts.

**Exclude** otherwise, with ONE reason (take the first that applies):
- `not_study`: not a research paper or review. Examples: editorial, news, call for papers, proceedings front
  matter, a bare abstract with no study, a table of contents, a data descriptor with no forecasting.
- `other_target`: the predicted quantity is not atmospheric near-surface or boundary-layer wind speed.
  Examples: SOLAR WIND speed (space weather), tropical cyclone intensity or track, wind waves, storm surge,
  wind loads or structural responses, fire spread, pollution, evaporation, solar or PV power, wind power
  forecasting in which wind speed is not forecast, upper-air winds for aviation routes, wind direction alone,
  wind tunnel or CFD flow fields that are not forecasts of the atmosphere.
- `not_forecast`: wind speed is not predicted ahead in time. Examples: spatial interpolation or mapping,
  gap filling, estimating wind speed from satellite, radar, power output or other variables at the same
  time, reanalysis evaluation without forecasts, extreme-value or design wind speeds and return periods,
  climate change projections of wind over decades, trend analysis of past winds.

When the record is ambiguous but most likely reports a wind speed forecast, INCLUDE it.

## Coding of included records

- `kind`: `review` for a review, survey or overview article; otherwise `primary`.
- `horizon`: how the record states the forecast horizon.
  - `time`: a lead time in time units or a named fixed horizon. Examples: "10-min ahead", "1-6 h ahead",
    "24-hour-ahead", "day-ahead", "next 3 days", "monthly", "seasonal", "multi-step forecasts with 10-minute
    data up to 2 hours".
  - `steps`: steps ahead are given but not the data resolution, so the lead time in time is unknown.
    Example: "one-step, two-step and three-step ahead".
  - `label`: a qualitative label alone, such as "short-term", "ultra-short-term", "long-term".
  - `none`: nothing about the horizon.
  For reviews set `horizon` to `none` unless the record names the horizons covered.
- `classes`: when `horizon` is `time`, list every horizon class that the stated lead times fall in:
  `VST` up to 30 minutes; `ST` more than 30 minutes up to 6 hours; `MT` more than 6 hours up to 3 days;
  `LT` more than 3 days (also MCP, resource and seasonal prediction). Day-ahead = MT. Otherwise `[]`.
  A record whose data resolution is stated together with steps ahead counts as `time` with its classes.

## Output

For each part file, write ONE output file with one JSON object per line, in the order of the records, and
nothing else in the file. Exactly these keys:

{"id": "W1234567890", "decision": "include", "reason": null, "kind": "primary", "horizon": "time", "classes": ["VST", "ST"], "note": ""}
{"id": "W2345678901", "decision": "exclude", "reason": "other_target", "kind": null, "horizon": null, "classes": [], "note": "solar wind speed"}

- `reason` is null for includes; `kind` and `horizon` are null for excludes.
- `note`: empty for includes; for excludes at most ten words naming why.
- Every record of the part file must appear exactly once. Copy each id exactly as shown after "###".
