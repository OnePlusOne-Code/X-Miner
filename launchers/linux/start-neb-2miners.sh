#!/bin/sh
# X-Miner - NEB (Neural Engine Byte) on 2Miners (your neb1... address; TLS)
# Edit WALLET and WORKER below, then run: ./start-neb-2miners.sh
# Pool: stratum+ssl://neb.2miners.com:19494
cd "$(dirname "$0")"

WALLET="YOUR_NEB_ADDRESS"
WORKER="$(hostname)"
POOL="stratum+ssl://neb.2miners.com:19494"

# Optional GPU tuning, one value per GPU or a comma list (see README, "GPU tuning"; needs root).
TUNING=""

trap 'exit 0' INT TERM   # Ctrl+C: the miner restores the GPU and exits, then the loop ends too
while true; do
  ./x-miner --algorithm nebhash --pool "$POOL" --wallet "$WALLET" --worker "$WORKER" $TUNING
  echo "X-Miner exited (code $?). Restarting in 10 seconds... (Ctrl+C to stop)"
  sleep 10
done
