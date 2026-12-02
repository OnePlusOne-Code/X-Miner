#!/bin/sh
# X-Miner - NEB + Pearl swap: NEB on TESS blocks (Rabid Pool, your neb1... address), Pearl on Kepler blocks
# (Kryptex, your krx... username). One GPU, two pools; the miner switches with every NEB block.
# Edit NEB_WALLET, PRL_WALLET and WORKER below, then run: ./start-neb-pearl-swap.sh
cd "$(dirname "$0")"

NEB_WALLET="YOUR_NEB_ADDRESS"
PRL_WALLET="YOUR_KRYPTEX_USERNAME"
WORKER="$(hostname)"
NEB_POOL="neb.rabidmining.com:3470"
PRL_POOL="prl-us.kryptex.network:7048!prl.kryptex.network:7048"

# Optional GPU tuning, one value per GPU or a comma list (see README, "GPU tuning"; needs root).
TUNING=""

trap 'exit 0' INT TERM   # Ctrl+C: the miner restores the GPU and exits, then the loop ends too
while true; do
  ./x-miner --algorithm nebhash+pearlhash --pool "$NEB_POOL" --wallet "$NEB_WALLET" --worker "$WORKER"     --pool2 "$PRL_POOL" --wallet2 "$PRL_WALLET" $TUNING
  echo "X-Miner exited (code $?). Restarting in 10 seconds... (Ctrl+C to stop)"
  sleep 10
done
