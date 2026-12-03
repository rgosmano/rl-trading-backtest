@echo off
rem Paper trading: double-click this once after each US market close
rem (4:20 pm New York time or later, Monday to Friday).
rem It places no orders. Results go to the "paper" folder next to this file.

cd /d "%~dp0"
python paper_trade.py %*
echo.
pause
