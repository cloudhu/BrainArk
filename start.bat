@echo off
rem ===========================================================================
rem  BrainArk 脑舟 - 一键启动
rem
rem  双击即可运行。可选参数：
rem    -r, --release   用 release 构建，帧率更稳，首次编译约 5 到 10 分钟
rem    -m, --model     直接进入模型检视页，看调度耗时与每个实体的组件
rem    --check         只检查工具链与工程结构，不编译也不启动
rem    -h, --help      显示帮助
rem
rem  这个文件必须存成 GBK（系统 ANSI）编码，中文控制台才不会花。
rem  改用 UTF-8 保存需要同步加 chcp 65001，否则第一屏中文就会乱。
rem ===========================================================================

setlocal EnableExtensions
cd /d "%~dp0"
title BrainArk 脑舟

set "PROFILE=debug"
set "START="
set "CHECK=0"

:parse
if "%~1"=="" goto ready
set "ARG=%~1"
if /i "%ARG%"=="-r"        goto arg_release
if /i "%ARG%"=="--release" goto arg_release
if /i "%ARG%"=="-m"        goto arg_model
if /i "%ARG%"=="--model"   goto arg_model
if /i "%ARG%"=="--check"   goto arg_check
if /i "%ARG%"=="-h"        goto usage_ok
if /i "%ARG%"=="--help"    goto usage_ok
if /i "%ARG%"=="/?"        goto usage_ok

echo [错误] 无法识别的参数：%ARG%
echo.
call :usage
exit /b 1

:arg_release
set "PROFILE=release"
shift
goto parse

:arg_model
set "START=inspector"
shift
goto parse

:arg_check
set "CHECK=1"
shift
goto parse

:usage_ok
call :usage
exit /b 0

:usage
echo 用法：start.bat [-r] [-m] [--check]
echo.
echo   -r, --release  release 构建，运行更流畅，首次编译更久
echo   -m, --model    直接进入模型检视页
echo   --check        只检查环境，不启动
echo   -h, --help     显示本帮助
echo.
goto :eof

:ready
rem 双击时当前目录就是脚本目录，但从快捷方式或别处调用时不是。
rem 钉死在脚本目录，免得 Cargo 一路向上找不到工程。
if not exist "Cargo.toml" (
    echo [错误] 当前目录没有 Cargo.toml：%CD%
    echo        请把 start.bat 放在 BrainArk 仓库根目录再运行。
    goto fail
)
if not exist "crates\brain-ark-viz\Cargo.toml" (
    echo [错误] 找不到 crates\brain-ark-viz，工程不完整：%CD%
    goto fail
)

where cargo >nul 2>nul
if errorlevel 1 (
    echo [错误] 找不到 cargo，本机没有可用的 Rust 工具链。
    echo        先装 https://rustup.rs ，装完重开一个窗口再运行。
    echo        若刚在别的窗口装过，那是 PATH 尚未刷新。
    goto fail
)

rem 产物在就说明依赖已经编过，能秒开；不在就老老实实等第一次。
set "EXE=target\%PROFILE%\brain-ark-viz.exe"
set "FIRST=0"
if not exist "%EXE%" set "FIRST=1"

if "%CHECK%"=="1" (
    echo [检查] 工程目录  %CD%
    echo [检查] 构建模式  %PROFILE%
    echo [检查] 目标产物  %EXE%
    if "%FIRST%"=="1" (
        echo [检查] 产物状态  尚未生成，正式启动时会先编译
    ) else (
        echo [检查] 产物状态  已存在，通常可以秒开
    )
    if defined START echo [检查] 首屏      %START%
    echo [检查] 结论      环境就绪，去掉 --check 即可启动
    exit /b 0
)

if "%FIRST%"=="1" (
    echo.
    echo   首次构建：正在编译 Bevy 与全部依赖，通常要几分钟。
    echo   屏幕会刷很多行，属于正常；长时间停在某一行才是问题。
    echo.
)

if defined START (
    set "BRAIN_ARK_START=%START%"
    echo   首屏：%START%
)

rem 崩溃时留下调用栈，工程师排查能快一点。
if not defined RUST_BACKTRACE set "RUST_BACKTRACE=1"

if /i "%PROFILE%"=="release" (
    cargo run --release -p brain-ark-viz
) else (
    cargo run -p brain-ark-viz
)
set "CODE=%ERRORLEVEL%"

if not "%CODE%"=="0" (
    echo.
    echo   [失败] brain-ark-viz 以退出码 %CODE% 结束，上面应有具体原因。
    echo   出现 wgpu 或 adapter 字样：先更新显卡驱动。
    echo   出现 error[E 开头：属于编译错误，请把这一段发给开发。
    pause
)
exit /b %CODE%

:fail
echo.
pause
exit /b 1
