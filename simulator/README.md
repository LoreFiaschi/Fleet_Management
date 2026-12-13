# simulator (steps 1 to 4)

Authority: `spec/simulator_spec.tex`. Confidentiality: the twin's files and everything derived from them stay out of git (project `CLAUDE.md`, rule "Confidential data of the Zurich digital twin").

## Set up

1. Copy `paths.local.yaml.example` to `paths.local.yaml` (git-ignored) and fill in `twin_data` and `out_dir`. An optional key `max_events` stops the events reader after that many events (checks only).
2. Python 3.10 or later with `numpy`, `pandas`, `pyyaml`. For `.xml.zst`, the module `zstandard` or the command `zstd` is needed.

## Run

```
python -m simulator {blocks,segments,times,sumo,all} [--line L] [--max-events N]
```

`--max-events 0` skips the events (schedule-only step 1). `sumo` imports `simulator.sumo_run` only when it is called. Each step writes its counts to `<out_dir>/line<L>/report.md`; running a step again replaces its section.

## Outputs (all under `<out_dir>/line<L>/`)

| File | Columns |
|---|---|
| `trips.csv` | departure_id, route_id, first_stop, last_stop, dep_s, arr_s, dep_source, arr_source |
| `blocks.csv` | bus, order, departure_id, route_id, dep_s, arr_s, from_terminus, to_terminus, layover_before_s |
| `segments.csv` | route_id, order, link_id, length_m, freespeed_mps, speed_factor, traffic_light, lanes, from_node, to_node, x_from, y_from, z_from, x_to, y_to, z_to, grade, z_missing |
| `stops.csv` | route_id, order, stop_id, link_id, dist_m, arr_offset_s, dep_offset_s |
| `link_times.csv` | departure_id, route_id, order, link_id, t_enter_s, t_leave_s, dwell_s |
| `dwell_times.csv` | departure_id, stop_id, t_arrive_s, t_depart_s |
| `link_hour_times.csv` | link_id, hour, n, median_drive_s, median_link_s, freeflow_s |
| `events_line.pkl` | cache of the events of the line's vehicles (read once by step 1 or 3, reused by the other) |

Conventions: `order` counts from 0 (position in the route, or in the block); `bus` counts from 1; `layover_before_s` is empty for the first trip of a bus; terminus labels are `T1`, `T2`, ... (by smallest facility id); `z_missing` is 1 when an end node of the link has an interpolated height (0 otherwise); `z_from`, `z_to` and `grade` use the interpolated heights; `lanes` is `max(1, round(permlanes))`; `freespeed_mps` is the twin's effective free speed, the link attribute `freespeed` times the link attribute `speedFactor` (1 if absent); `traffic_light` is the link attribute of that name (false if absent). Step 3's `freeflow_s` uses `freespeed_mps`.

## Behaviour to know

- `link_times.csv` holds complete traversals only (an `entered link` followed by the `left link` of the same link). The first and the last link of a trip have no such pair and are absent. The time on the link includes the dwell time at the stops on that link; `dwell_s` is that dwell, and the driving time is `t_leave_s - t_enter_s - dwell_s`. `link_hour_times.csv` gives the median driving time (`median_drive_s`) and the median time on the link (`median_link_s`); step 4 reads it for the congested link-hours.
- A node without a height takes the height interpolated linearly along the distance of the route between the nearest nodes of the route with a height (the nearest one if there is none on one side). `report.md` (step 2) gives the share of the route length with an interpolated height (links with an interpolated end node) and the longest interpolated stretch (consecutive such links of one route).
- Step 4 (one run, no calibration): the extra delay `delta` of a link is the mean twin driving time minus the free-flow time (at least 0). A fixed-time light stands only at the end node of every link with `traffic_light` true (one light per node, the largest R of its links, random offset from `seed`); its program is green, yellow (`signal_yellow_s`), red `R = min(sqrt(2 C delta), signal_red_max_s)`; a light link without traversals takes `signal_red_default_s`. Edges have the free speed. A link-hour is congested when the link has no light, is at least `congestion_min_length_m` long, has at least `congestion_min_traversals` traversals in that hour, and its median driving time exceeds both `(1 + congestion_rel)` times the free-flow time and the free-flow time plus `congestion_abs_s`; a variable speed sign (`sumo/speeds.add.xml`) then sets `max(length/median, min_speed_mps)` for that hour. Each stop has `duration=min_dwell_s` and `until` the twin's departure time from the stop, except the last stop of a trip, which has no `until` (the twin's departure from it is the layover). Connections run from every lane `i` of a link to lane `min(i, n-1)` of the next link (`n` its lanes). SUMO runs with `--time-to-teleport time_to_teleport_s` (default 900); the check reports the teleports (SUMO's statistics line `Teleports: N`), the skipped stops (SUMO warnings) and the mean departure delay (`departDelay` of `tripinfo.xml`). The speed-dependent acceleration (`accel_profile`) is written only if SUMO is 1.23 or later (SUMO's ChangeLog: 1.23.0 added `speedTable` and `desAccelProfile` for all car-following models); with SUMO 1.22 (Euler) the vehicle type has the constant `accel`. A signal stop is a halt (speed below 0.1 m/s for at least 2 s) within 30 m before the end of an edge with a light, outside the time of the bus's stops at bus stops. Extra files in `sumo/`: `tls.tll.xml` (the light programs), `speeds.add.xml` (the variable speed signs), `stops_out.xml`, `tripinfo.xml` (SUMO outputs read by the check).
- `order` in `link_times.csv` is the forward match of the traversal to the route's links (-1 if none).
- The dwell of a departure at its first stop includes the wait for the scheduled departure.
- A stop whose link occurs more than once in the route takes the first occurrence at or after the previous stop (forward search).
- Only `transportMode` bus routes of the line are used.

## Tests

```
python -m pytest simulator/tests -q -p no:cacheprovider
```

Synthetic fixtures in `tests/fixtures/` (written by hand; no data of the twin). The test of the `zstd -dc` fallback is skipped where the command is missing.
