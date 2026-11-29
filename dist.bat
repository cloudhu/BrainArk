@echo off
setlocal
cd /d "%~dp0"

set "SHARDS=2"
set "TICKS=200"
set "STIMULUS=face"
set "ADDR=127.0.0.1:7100"
set "MODE=auto"
set "CHECK=0"
set "SCALE=1"
set "FANOUT=0"
set "FANIN=0"
set "PARTITION="

:parse
if "%~1"=="" goto after_parse
set "ARG=%~1"
if /i "%ARG%"=="--check" (set "CHECK=1" & shift & goto parse)
if /i "%ARG%"=="-r" (set "MODE=release" & shift & goto parse)
if /i "%ARG%"=="-d" (set "MODE=debug" & shift & goto parse)
if /i "%ARG%"=="-h" goto usage
if /i "%ARG%"=="--help" goto usage
if /i "%ARG%"=="face" (set "STIMULUS=face" & shift & goto parse)
if /i "%ARG%"=="voice" (set "STIMULUS=voice" & shift & goto parse)
if /i "%ARG%"=="object" (set "STIMULUS=object" & shift & goto parse)
if /i "%ARG%"=="none" (set "STIMULUS=none" & shift & goto parse)
if /i "%ARG%"=="balance" (set "PARTITION=--balance" & shift & goto parse)
echo %ARG%|findstr /r "^scale=[0-9][0-9]*$" >nul
if not errorlevel 1 (
    set "SCALE=%ARG:scale=%"
    shift
    goto parse
)
echo %ARG%|findstr /r "^fanout=[0-9][0-9]*$" >nul
if not errorlevel 1 (
    set "FANOUT=%ARG:fanout=%"
    shift
    goto parse
)
echo %ARG%|findstr /r "^fanin=[0-9][0-9]*$" >nul
if not errorlevel 1 (
    set "FANIN=%ARG:fanin=%"
    shift
    goto parse
)
echo %ARG%|findstr /r "^[0-9][0-9]*$" >nul
if errorlevel 1 goto unknown
if not defined N_SET (set "SHARDS=%ARG%" & set "N_SET=1" & shift & goto parse)
if not defined T_SET (set "TICKS=%ARG%" & set "T_SET=1" & shift & goto parse)
goto unknown

:unknown
echo 无法识别的参数：%ARG%
echo 用 dist.bat -h 查看用法。
exit /b 1

:usage
echo 脑舟分布式启动器
echo   dist.bat                2 个分片，跑 200 tick，视觉刺激
echo   dist.bat 4              4 个分片
echo   dist.bat 4 500          4 个分片，跑 500 tick
echo   dist.bat 2 200 voice    改用听觉刺激
echo   dist.bat 4 300 face balance            按神经元数均衡分区
echo   dist.bat 4 300 face balance scale=30   每片约 600 个神经元（整脑约 2342）
echo   dist.bat 4 300 face balance scale=300 fanout=128
echo                                          整脑约 2.3 万神经元；fanout 限制每神经元
echo                                          出突触数，不加它耗时随规模平方增长
echo   dist.bat 4 300 face balance scale=300 fanin=8
echo                                          扇入比扇出更根本：规模一大就必须加，
echo                                          它稳住驱动强度，也让每个细胞读不同上游
echo   dist.bat -d             指定 debug 构建（首次编译快得多）
echo   dist.bat --check        只体检，不启动
echo.
echo 默认优先用 release，没有则退回 debug。
echo 协调器与每个分片各占一个窗口，日志直接看得到。
exit /b 0

:after_parse
if not "%MODE%"=="auto" goto mode_forced
rem 自动挑一个已存在的构建：release 更快，debug 通常先编好。
set "EXE=target\release\brain-ark-cli.exe"
if exist "%EXE%" goto exe_ready
set "EXE=target\debug\brain-ark-cli.exe"
goto exe_ready

:mode_forced
if "%MODE%"=="release" set "EXE=target\release\brain-ark-cli.exe"
if "%MODE%"=="debug" set "EXE=target\debug\brain-ark-cli.exe"

:exe_ready
if not exist "%EXE%" (
    echo 未找到 brain-ark-cli 可执行文件。
    echo 先编译一次：cargo build -p brain-ark-cli
    exit /b 1
)
if %SHARDS% LSS 1 (
    echo 分片数必须大于 0。
    exit /b 1
)
if %SHARDS% GTR 16 (
    echo 分片数上限 16：再多应当改分区策略，而不是继续切脑区。
    exit /b 1
)

if "%CHECK%"=="1" (
    echo 构建产物：%EXE%
    echo 分片数：%SHARDS%    tick：%TICKS%    刺激：%STIMULUS%    规模：x%SCALE%    扇入：%FANIN%    扇出：%FANOUT%    分区：%PARTITION%
    echo 监听地址：%ADDR%
    echo 体检通过。
    exit /b 0
)

echo 启动协调器与 %SHARDS% 个分片，监听 %ADDR% ...
start "脑舟协调器" cmd /k ""%EXE%" coordinator --listen %ADDR% --shards %SHARDS% --ticks %TICKS% --scale %SCALE% --fanin %FANIN% --fanout %FANOUT% %PARTITION%"
timeout /t 1 /nobreak >nul

set /a LAST=%SHARDS%-1
for /l %%i in (0,1,%LAST%) do (
    start "脑舟分片 %%i" cmd /k ""%EXE%" shard --connect %ADDR% --index %%i --shards %SHARDS% --ticks %TICKS% --scale %SCALE% --fanin %FANIN% --fanout %FANOUT% --stimulus %STIMULUS% %PARTITION%"
    timeout /t 1 /nobreak >nul
)

echo 已拉起 %SHARDS% 个分片窗口。关掉窗口即停止。
exit /b 0
