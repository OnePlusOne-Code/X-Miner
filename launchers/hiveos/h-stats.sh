#!/usr/bin/env bash
# HiveOS stats: reads the X-Miner API (/api/summary) and sets $khs and $stats for the agent.
# Sourced by the agent, so only variables are set; no exit.
. "$(dirname "${BASH_SOURCE[0]}")/h-manifest.conf"

summary=$(curl -s --max-time 3 "http://127.0.0.1:${WEB_PORT}/api/summary")
if [[ -z $summary ]] || ! echo "$summary" | jq -e .x >/dev/null 2>&1; then
  khs=0
  stats=""
else
  # Hash units: Pearl reports MAC/s as H/s; HiveOS shows hs_units, so send kH/s for both algorithms.
  # CPU algorithms (randomx): one row of type "cpu", with no PCI bus (null) and no temperature or fan (0).
  # Swap modes (nebhash+pearlhash) have a row per GPU and algorithm (.group): the first algorithm is the main one
  # (one row per GPU for temp/fan/bus), the second goes to HiveOS's dual-algorithm fields (hs2, total_khs2, ...).
  khs=$(echo "$summary" | jq '.x.hr["1m"] / 1000')
  stats=$(echo "$summary" | jq -c --arg ver "$CUSTOM_VERSION" '
    [.x.devices[] | select((.group // 0) == 0)] as $d0 |
    [.x.devices[] | select((.group // 0) == 1)] as $d1 |
    {
      hs: [$d0[].hr_1m / 1000],
      hs_units: "khs",
      temp: [$d0[].temp | if . < 0 then 0 else (. | floor) end],
      fan: [$d0[].fan | if . < 0 then 0 else (. | floor) end],
      bus_numbers: [$d0[] | if (.type // "gpu") == "cpu" then null else .bus end],
      uptime: (.x.uptime | floor),
      ar: [.x.shares.accepted, (.x.shares.rejected + .x.shares.stale)],
      algo: (if ((.x.groups // []) | length) > 1 then .x.groups[0].name else .x.algorithm end),
      ver: $ver
    } + (if ($d1 | length) > 0 then {
      hs2: [$d1[].hr_1m / 1000],
      hs_units2: "khs",
      total_khs2: ([$d1[].hr_1m] | add / 1000),
      ar2: [.x.groups[1].shares.accepted, (.x.groups[1].shares.rejected + .x.groups[1].shares.stale)],
      algo2: .x.groups[1].name
    } else {} end)')
fi
[[ -z $khs ]] && khs=0
