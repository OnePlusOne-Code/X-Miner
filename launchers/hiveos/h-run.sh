#!/usr/bin/env bash
cd "$(dirname "$0")"
. h-manifest.conf

[[ ! -f $CUSTOM_CONFIG_FILENAME ]] && echo "No config $CUSTOM_CONFIG_FILENAME (run h-config.sh)" && exit 1
mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"
export LD_LIBRARY_PATH=/opt/rocm/lib:${LD_LIBRARY_PATH}

# RandomX (CPU): 2 MiB huge pages for the 2080 MiB dataset and 256 MiB cache (1168 pages) plus one 2 MiB scratchpad
# per CPU thread, reserved only when at least 4 GB of RAM stays available afterwards.
if grep -qiE -- '(^|[[:space:]])(-a|--algorithm)[[:space:]=]+(randomx|rx/0|rx0|monero|xmr)([[:space:]]|$)' "$CUSTOM_CONFIG_FILENAME"; then
  want=$((1168 + $(nproc)))
  have=$(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo 0)
  avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if (( have >= want )); then
    :
  elif (( avail_kb - (want - have) * 2048 >= 4 * 1024 * 1024 )); then
    sysctl -w vm.nr_hugepages=$want >/dev/null && echo "x-miner: reserved $want huge pages for RandomX"
  else
    echo "x-miner: not enough free RAM to reserve huge pages for RandomX (needs about 2.4 GB + 4 GB left); mining with normal pages"
  fi
fi

./x-miner $(< "$CUSTOM_CONFIG_FILENAME") 2>&1 | tee --append "${CUSTOM_LOG_BASENAME}.log"
