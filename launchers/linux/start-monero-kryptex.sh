#!/bin/sh
# X-Miner - Monero (XMR, RandomX) on the CPU, on Kryptex (payouts in BTC/USDT to your Kryptex account; use your krx... username)
# Edit WALLET and WORKER below, then run: ./start-monero-kryptex.sh
# Pools: xmr-us.kryptex.network:7029!xmr.kryptex.network:7029
cd "$(dirname "$0")"

WALLET="YOUR_KRYPTEX_ADDRESS"
WORKER="$(hostname)"
POOL="xmr-us.kryptex.network:7029!xmr.kryptex.network:7029"

# Optional CPU settings (see README, "CPU mining"). Default: one thread per 2 MiB of L3, lowest priority (nice 19).
# On a dedicated miner, --cpu-priority 5 is about 5% faster. Large pages: sudo sysctl -w vm.nr_hugepages=1168
#   CPU="--cpu-priority 5"
CPU=""

trap 'exit 0' INT TERM
while true; do
  ./x-miner --algorithm randomx --pool "$POOL" --wallet "$WALLET" --worker "$WORKER" --api-port 21551 $CPU
  echo "X-Miner exited (code $?). Restarting in 10 seconds... (Ctrl+C to stop)"
  sleep 10
done
