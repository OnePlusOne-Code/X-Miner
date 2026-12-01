@echo off
REM X-Miner - NEB (Neural Engine Byte) on 2Miners (your neb1... address; TLS)
REM Edit WALLET and WORKER below, then double-click this file.
REM Pool: stratum+ssl://neb.2miners.com:19494
cd /d "%~dp0"

set WALLET=YOUR_NEB_ADDRESS
set WORKER=%COMPUTERNAME%
set POOL=stratum+ssl://neb.2miners.com:19494

REM Optional GPU tuning, one value per GPU or a comma list (see README, "GPU tuning").
set TUNING=

:loop
x-miner.exe --algorithm nebhash --pool %POOL% --wallet %WALLET% --worker %WORKER% %TUNING%
echo X-Miner exited (code %ERRORLEVEL%). Restarting in 10 seconds... (close this window to stop)
timeout /t 10 >nul
goto loop
