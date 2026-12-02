@echo off
REM X-Miner - NEB + Pearl swap: NEB on TESS blocks (Rabid Pool, your neb1... address), Pearl on Kepler blocks
REM (Kryptex, your krx... username). One GPU, two pools; the miner switches with every NEB block.
REM Edit NEB_WALLET, PRL_WALLET and WORKER below, then double-click this file.
cd /d "%~dp0"

set NEB_WALLET=YOUR_NEB_ADDRESS
set PRL_WALLET=YOUR_KRYPTEX_USERNAME
set WORKER=%COMPUTERNAME%
set NEB_POOL=neb.rabidmining.com:3470
set PRL_POOL=prl-us.kryptex.network:7048!prl.kryptex.network:7048

REM Optional GPU tuning, one value per GPU or a comma list (see README, "GPU tuning").
set TUNING=

:loop
x-miner.exe --algorithm nebhash+pearlhash --pool %NEB_POOL% --wallet %NEB_WALLET% --worker %WORKER% --pool2 %PRL_POOL% --wallet2 %PRL_WALLET% %TUNING%
echo X-Miner exited (code %ERRORLEVEL%). Restarting in 10 seconds... (close this window to stop)
timeout /t 10 >nul
goto loop
