@echo off
rem Qwen4-35B-A3B (IQ4_XS) + Qwen4 DFlash2 drafter (Q8_0) on one RX 7900 XTX over Vulkan.
rem Needs the winjw7/llama.cpp eba0494 patch on the target model (qwen4exp.cpp taps
rem attn_mix.cur instead of hc_stream_mean) and a build of that tree: build-dflash2.
rem build-dflash2 is separate because build-vk\bin\llama-server.exe is locked while
rem a server started from it runs.
rem
rem Measured on this machine 2026-12-05, IQ4_XS, Vulkan, greedy, one slot:
rem   409600 ctx, q8_0 K + q4_0 V, no drafter      95 tok/s short, 62.7 after a 140K prompt
rem   409600 ctx, q8_0 K + q4_0 V, drafter width 4  130 tok/s short, 85.5 after a 140K prompt
rem                                                 23.78 GB dedicated, no spill
rem   224K ctx,   q8_0 K + q8_0 V, drafter width 4  132 tok/s  (same speed, smaller context)
rem   409600 ctx, q8_0 K + q8_0 V                   does not fit: decode collapses to ~22 tok/s
rem   needle at 10% and 75% of a 108K prompt: both retrieved correctly with q4_0 V
rem   prefill is unchanged by the drafter (739 vs 740 tok/s at 108K)
rem
rem The V cache has to be q4_0 for 400K: the 395M drafter plus its layer-input buffers
rem cost about 1.1 GB, and q8_0 V for the extra 150K tokens costs about 1.1 GB more.
rem
rem Draft width: 4. Widths 5 and 6 segfault on the first request, width 7 on the third,
rem in most builds; on one binary that happened to survive them the gain was only about
rem 5%. See README.md: the crash is layout dependent, so do not treat 5-7 as usable
rem even if a particular build does not crash.
rem Usage: start-qwen4-dflash2.bat [ctx] [port] [draft-n]
rem NOTE: build-dbg2 is a RELWITHDEBINFO build on purpose. A Release build of the same source
rem segfaults on /v1/chat/completions requests that carry `tools` (the model's own jinja template),
rem while this build does not. See README for the details and for the crash handler in
rem tools/server/main.cpp (env-gated by Q4_CRASH_HANDLER).
setlocal

if "%1"=="" (set "CTX=409600") else (set "CTX=%1")
if "%2"=="" (set "PORT=8091") else (set "PORT=%2")
if "%3"=="" (set "DRAFTN=4") else (set "DRAFTN=%3")

set "BIN=D:\software\llamacpp-main\build-dbg2\bin\llama-server.exe"
set "MODEL=D:\software\llama_cpp\model\qwen4\iq4xs\Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf"
set "MMPROJ=D:\software\llama_cpp\model\qwen4\mmproj-Qwen4-35B-A3B-BF16.gguf"
set "DRAFTER=D:\software\llama_cpp\model\qwen4\dflash2-Qwen4-35B-A3B-Q8_0.gguf"

if not exist "%BIN%"     (echo [error] llama-server not found: %BIN% & exit /b 1)
if not exist "%MODEL%"   (echo [error] model not found: %MODEL% & exit /b 1)
if not exist "%DRAFTER%" (echo [error] drafter not found: %DRAFTER% & exit /b 1)

netstat -ano | findstr /r /c:"LISTENING" | findstr /c:":%PORT% " >nul 2>&1
if not errorlevel 1 (
  echo [error] something already listens on port %PORT%.
  echo         Run stop-qwen4-dflash2.bat %PORT% first, or pass another port.
  exit /b 1
)

echo Starting Qwen4-35B-A3B + DFlash2 draft width %DRAFTN% on 127.0.0.1:%PORT% with %CTX% context ...
start "qwen4-dflash2" "%BIN%" -m "%MODEL%" --mmproj "%MMPROJ%" --alias qwen4-35b-a3b ^
  -c %CTX% -ngl 99 -ncmoe 0 -fa on -ctk q8_0 -ctv q4_0 ^
  -lm none -lzm auto --cache-ram 0 --ctx-checkpoints 1 -dev Vulkan1 ^
  --spec-type draft-dflash2 --spec-draft-model "%DRAFTER%" --spec-draft-n-max %DRAFTN% ^
  --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 ^
  --host 127.0.0.1 --port %PORT% -np 1 --jinja --metrics
echo.
echo   endpoint  http://127.0.0.1:%PORT%/v1
echo   stop      stop-qwen4-dflash2.bat %PORT%
echo.
echo First load takes about 40 s plus the drafter, and the first request is cold: ignore it.
endlocal