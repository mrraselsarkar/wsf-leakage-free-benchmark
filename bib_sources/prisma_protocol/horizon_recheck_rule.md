# Horizon re-coding (final rule)

Every record below was already judged eligible for a review of wind speed forecasting. Re-code ONLY how
the record states the forecast horizon, from its title and abstract alone.

`horizon`:
- `time`: the record states a lead time in time units ("10-min ahead", "1-6 h ahead", "24 h", "next 3 days"),
  or a named fixed horizon ("day-ahead", "hour-ahead", "intraday", "seasonal", "one month ahead"), or a
  NUMBER of steps ahead together with the data resolution ("1-3 steps ahead with 10-min data").
- `steps`: steps ahead are named but the lead time in time cannot be derived: a number of steps without the
  data resolution, or "multi-step" without a number of steps.
- `label`: a qualitative label alone, such as "short-term", "ultra-short-term", "long-term", "medium-term".
- `none`: nothing about the horizon.

A data resolution ALONE ("hourly data", "daily wind speed", "10-min series", "monthly mean wind speed") is
NOT a lead time. "Daily wind speed forecasting" without "day-ahead" or a stated lead time is `label` if a
label such as short-term appears, otherwise `none`. Judge the forecast lead time, not the length of the data.

`classes` (only when `time`): every class the stated lead times fall in: `VST` up to 30 minutes; `ST` more
than 30 minutes up to 6 hours; `MT` more than 6 hours up to 3 days; `LT` more than 3 days. Day-ahead = MT.
Otherwise `[]`.

Output: one JSON object per line, in the order of the part file, nothing else:
{"id": "W1234567890", "horizon": "label", "classes": []}
