@echo off
rem One-line launcher for llama-server: Inkling 2 Mini with the DFlash2 drafter and image input, in the best
rem configuration measured on this machine on 2026-11-29 -- 160.7 tok/s writing at a 22,676-token prompt, 78.9 %
rem of the drafts accepted (DFlash2 mean accept length 4.85 against 2.61 for DSpark).
rem Same build and the same command line as the README section; only paths, port and context are variables.
rem
rem The ubatch is the one knob that moves prompt reading: -b 8192 -ub 1536 reads a 25,675-token prompt at 2,525 tok/s
rem against 2,350 at -ub 2048 and 2,710 at -ub 1024 (262144 tier), and raw prefill with llama-bench reads pp8192
rem 3,802 against 2,974 at 2048 and 3,833 at 1024. Writing was first compared only at -ub 2048 against 1024, which is
rem why 2048 stood here; at 1536 writing is the same or better (122.6 against 112.0 tok/s at the 262144 tier, 105.0
rem against 108.4 at 65536) so it wins on both sides. -ub 1024 buys another 7 % of prompt reading and loses 14 % of
rem writing: use it for one-shot long documents. Do not raise -ub to 8192: its compute buffer is 3000 MiB instead of
rem 355, and a 22k-token prompt then takes the server down (the fit leaves 15 % of the card free instead of 29 %).
rem
rem The KV cache follows the context: F16 up to 65536, q8_0/q8_0 at 131072, q8_0/q4_0 above. The asymmetric pair
rem is what fits 262144 on a 24 GB card next to the vision encoder -- 22.3 GB dedicated, no spill. --spec-draft-n-ubatch
rem 256 (not 512) is required from 131072 up: at 512 the drafter's own cache pushes the buffers into shared memory and
rem reading a prompt falls from ~2900 to ~77 tok/s with no error.
rem
rem Usage:  start.bat                  context 262144, port 8080
rem         start.bat 65536            another context
rem         start.bat 65536 8081       another context and port
rem         set INK_MODEL, INK_DRAFT, INK_MMPROJ before start.bat to use other files
rem         set INK_NO_VISION=1        start without the vision encoder (frees about 0.33 GB)
rem         set INK_UB=1024             another target ubatch (1536 is the default; 1024 reads prompts faster)
rem         set INK_SPEC=ngram           no drafter at all: n-gram drafting, measured +7.9 % on a mixed set (see below)
rem         set INK_TEMP=1.0             the temperature the model recommends; 0.6 is measured 20 % faster here
rem
rem Temperature, measured on 2026-12-01 on the same three prompts (code / prose / Chinese, 256 tokens each), DFlash2:
rem   --temp 1.0   82.2 / 67.4 / 63.8 tok/s, 36.3 % of the drafts accepted
rem   --temp 0.8   86.8 / 76.7 / 68.8,      38.9 %                     total +8.9 %
rem   --temp 0.6  102.0 / 82.9 / 72.3,      52.1 %                     total +20.5 %
rem A lower temperature makes the draft easier to guess, so the acceptance rises for free; what makes this a real gain
rem rather than a degenerate one is that the reasoning length does not shrink (916 characters at 1.0 against 1,044 at
rem 0.6 on a prose task) and the two answers are both correct.
rem
rem Across context tiers the gain fades with depth: 65536 reads 88.4 -> 102.1 tok/s at ~2k (+15.5 %) and 87.5 -> 98.4 at
rem ~30k (+12.5 %), 131072 80.8 -> 88.6 at ~30k (+9.7 %), and at 262144 the spread of three repeats (12 to 17 %) is
rem wider than the difference. 0.6 is the default below; INK_TEMP=1.0 restores the value the model card recommends.
rem
rem Speculation, measured on 2026-11-30 on three short prompts (code / prose / Chinese, 256 tokens each), one knob at a
rem time, same binary:
rem   DFlash2, the default here            82.2 / 67.4 / 63.8 tok/s, 36.3 % accepted, mean draft 4.85
rem   ngram-mod with its default n_min=48  73.8 / 67.3 / 71.4,      28.7 %, total 212.5 (-0.4 %)
rem   ngram-mod with n_min=0               85.4 / 71.5 / 73.4,      42.9 %, total 230.3 (+7.9 %)
rem   --spec-draft-sampling probabilistic  41.3 / 33.7 / 34.8,      51.3 %, total -48.5 %: do not use it, it forces
rem     every block position to emit logits (speculative.cpp:1605), which costs more than the acceptance wins
rem
rem Draft width (--spec-draft-n-max), INK_TEMP=0.6, same three prompts:
rem   1   78.4 / 85.9 / 86.7, 57.4 % accepted, total 251.0
rem   2   92.0 / 91.4 / 88.5, 55.9 %,             total 271.9
rem   3   85.4 / 102.5 / 92.1, 50.4 %,            total 280.0  <- default
rem   4   85.1 / 101.2 / 89.1, 42.2 %,            total 275.4
rem   5   90.1 / 79.4 / 87.0,  42.5 %,            total 256.5  <- the old default
rem   6   73.5 / 95.0 / 76.6,  30.9 %,            total 245.1
rem Acceptance falls monotonically with the width while throughput peaks at 3: a longer draft mostly adds verify work.
rem A code prompt prefers 5 (90.1 against 85.4); the other two prefer 3 by a wide margin.
rem So the n_min default of 48 is a trap and 0 is worth having, but ngram drafts shorter (mean 2.57) and gives up the
rem model: it wins on mixed prose and Chinese, DFlash2 stays better on long predictable text. INK_SPEC=ngram switches.
rem
rem WARNING: INK_SPEC=ngram was measured on 256-token outputs only. On realistic tasks (200-900 token answers) it
rem produced EMPTY content on all five tried, with finish_reason=length and 2048 tokens generated: the drafting and the
rem reasoning mode do not get along. Do not use it until that is understood; DFlash2 is the working path.
setlocal

set "CTX=%~1"
set "PORT=%~2"
if "%CTX%"==""  set "CTX=%INK_CTX%"
if "%CTX%"==""  set "CTX=262144"
if "%PORT%"=="" set "PORT=%INK_PORT%"
if "%PORT%"=="" set "PORT=8080"

rem KV cache and drafter ubatch by context (see the header)
set "KVT="
set "KVU=512"
if %CTX% GTR 65536 set "KVT=-ctk q8_0 -ctv q8_0" & set "KVU=256"
if %CTX% GTR 131072 set "KVT=-ctk q8_0 -ctv q4_0" & set "KVU=256" & set "INKLING2_DRAFT_KV_WINDOW=32768" & set "INKLING2_FAR_Q8_HEADS=2"

set "HERE=%~dp0"
for %%d in ("%HERE%..\..") do set "ROOT=%%~fd"
set "EXE=%ROOT%\build-hip\bin\llama-server.exe"
set "RUN=%ROOT%\run"
set "LOG=%RUN%\llama-server.log"
set "ERRLOG=%RUN%\llama-server.err.log"
rem LLAMA_SERVER_LOG_REQUEST=1 prints one line per chat request (messages, content chars, tools, max_tokens).
set "LLAMA_SERVER_LOG_REQUEST=1"
rem A client that asks for 1 token (a liveness probe) would have its answer cut after one token; raise it.
set "LLAMA_SERVER_MIN_MAX_TOKENS=2048"
rem Prompt-reading batch, see the header: 1536 is the measured best on both sides.
if not defined INK_UB set "INK_UB=1536"
rem Temperature: 0.6 is measured 20 % faster than the 1.0 the model card recommends, with no loss in the answers checked.
if not defined INK_TEMP set "INK_TEMP=0.6"
rem Draft width: 3 is measured +9.2 % over 5 on three prompts (see the header), and the acceptance rate falls monotonically
rem with the width (57.4 % at 1 down to 30.9 % at 6) while throughput peaks at 3, because a longer draft mostly adds verify
rem work. Only a code prompt prefers 5; INK_NMAX=5 restores it.
if not defined INK_NMAX set "INK_NMAX=3"

if defined INK_MODEL (set "MODEL=%INK_MODEL%") else (set "MODEL=D:\software\llama_cpp\model\inkling2\Inkling-2-Mini-UD-Q4_K_XL-old.gguf")
if defined INK_DRAFT (set "DRAFT=%INK_DRAFT%") else (set "DRAFT=D:\software\llama_cpp\model\inkling2\dflash2\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf")
if defined INK_MMPROJ (set "MMPROJ=%INK_MMPROJ%") else (set "MMPROJ=D:\software\llama_cpp\model\inkling2\mmproj-Inkling-2-Mini-Q8_0.gguf")
if defined INK_NO_VISION (set "MMARG=") else (set "MMARG=--mmproj %MMPROJ%")

if not exist "%EXE%" (
    echo ERROR: no llama-server at "%EXE%"
    echo        build it first: scripts\inkling2-amd\build-hip.cmd
    exit /b 1
)
if not exist "%MODEL%" (
    echo ERROR: model not found: "%MODEL%"
    echo        set INK_MODEL to the Inkling 2 GGUF with the old 'inkling2' architecture
    echo        a file that says 'inkling2_loop' will not load on this branch
    exit /b 1
)
if not exist "%DRAFT%" (
    echo ERROR: drafter not found: "%DRAFT%"
    echo        set INK_DRAFT to dflash2\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf
    echo        from huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF
    exit /b 1
)
if not defined MMARG goto :no_vision_check
if exist "%MMPROJ%" goto :no_vision_check
echo ERROR: vision encoder not found: "%MMPROJ%"
echo        set INK_MMPROJ, or set INK_NO_VISION=1 to start without it
exit /b 1
:no_vision_check
if not exist "%RUN%" mkdir "%RUN%"

netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo ERROR: port %PORT% is already in use; run stop.bat first
    exit /b 1
)

rem -dev ROCm0 has to be the RX 7900 XTX: this machine also enumerates the Ryzen 780M next to it, and the model
rem does not fit on the iGPU. Ask the build first rather than trusting the index.
"%EXE%" --list-devices > "%RUN%\devices.txt" 2>&1
findstr /c:"ROCm0:" "%RUN%\devices.txt" >nul
if errorlevel 1 (
    echo ERROR: the build reports no ROCm0 device. Is the eGPU connected?
    type "%RUN%\devices.txt"
    exit /b 1
)
findstr /c:"ROCm0:" "%RUN%\devices.txt" | findstr /i "7900" >nul
if errorlevel 1 (
    echo WARNING: ROCm0 is not the RX 7900 XTX:
    findstr /c:"ROCm0:" "%RUN%\devices.txt"
    echo          the weights do not fit on the iGPU; reconnect the eGPU and run start.bat again
)

rem The first stream holds the tokens and the sampling lines, the second the log of llama.cpp itself (that is where
rem the device and the draft statistics go). The window is minimised; stop.bat closes it.
echo starting llama-server -- context %CTX%, port %PORT%, KV %KVT%
rem INK_SPEC=ngram drops the drafter for n-gram drafting (see the header); anything else keeps DFlash2.
set SPEC=-md "%DRAFT%" -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max %INK_NMAX% --spec-draft-n-ubatch %KVU%
if /i "%INK_SPEC%"=="ngram" set "SPEC=--spec-type ngram-mod --spec-ngram-mod-n-min 0 --spec-ngram-mod-n-max 8"
start "Inkling2 llama-server :%PORT%" /min cmd /c ""%EXE%" -m "%MODEL%" -dev ROCm0 -ngl 99 -fa 1 -c %CTX% -np 1 -b 8192 -ub %INK_UB% %KVT% --alias inkling-2-mini --jinja --no-reasoning-preserve --chat-template-kwargs "{\"reasoning_effort\":\"none\"}" %SPEC% %MMARG% --backend-sampling --temp %INK_TEMP% --top-p 1.0 --top-k 0 --min-p 0.0 --host 127.0.0.1 --port %PORT% 1>"%LOG%" 2>"%ERRLOG%""

rem The weights are 16.4 GiB and the drafter 384 MiB: a cold start needs about 30-60 s, so wait up to 240 s.
set /a TRIES=0
:wait
curl -sf -o nul --max-time 2 "http://127.0.0.1:%PORT%/health" >nul 2>&1
if not errorlevel 1 goto ready
set /a TRIES+=1
if %TRIES% GEQ 240 goto timeout
ping -n 2 127.0.0.1 >nul
goto wait

:ready
echo.
echo ready: http://127.0.0.1:%PORT%
echo stop with: stop.bat %PORT%
echo log:       %ERRLOG%
endlocal
exit /b 0

:timeout
echo ERROR: not healthy after 240 s. The log is %ERRLOG%
exit /b 1
