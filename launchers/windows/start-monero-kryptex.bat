@echo off
REM X-Miner - Monero (XMR, RandomX) on the CPU, on Kryptex (payouts in BTC/USDT to your Kryptex account; use your krx... username)
REM Edit WALLET and WORKER below, then double-click this file.
REM Pools: xmr-us.kryptex.network:7029!xmr.kryptex.network:7029
cd /d "%~dp0"

set WALLET=YOUR_KRYPTEX_ADDRESS
set WORKER=%COMPUTERNAME%
set POOL=xmr-us.kryptex.network:7029!xmr.kryptex.network:7029

REM Optional CPU settings (see README, "CPU mining"). Default: one thread per 2 MiB of L3, idle priority, so the
REM PC stays responsive. On a dedicated miner, --cpu-priority 5 is about 5%% faster. Large pages need the
REM "Lock pages in memory" right (README).
REM   set CPU=--cpu-priority 5
REM   set CPU=--cpu-threads 8
set CPU=

:loop
x-miner.exe --algorithm randomx --pool %POOL% --wallet %WALLET% --worker %WORKER% --api-port 21551 %CPU%
echo X-Miner exited (code %ERRORLEVEL%). Restarting in 10 seconds... (close this window to stop)
timeout /t 10 >nul
goto loop
