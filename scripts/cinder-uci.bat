@echo off
rem Starts Cinder's UCI engine in WSL, for a chess GUI on Windows such as Cute Chess or Arena:
rem add this file to the GUI as a UCI engine. Set the repository, as a path from your Linux home
rem folder, and the run and generation to play. It uses WSL's default distro; add -d and a name
rem after wsl.exe for another. A GPU compiles kernels for a few seconds before the first readyok.
set REPO=cinder-chess-zero
set NETWORK=runs/long 300
wsl.exe --cd ~ -- sh -c "cd '%REPO%' && exec ./target/release/cinder uci %NETWORK% --backend cuda-bf16"
