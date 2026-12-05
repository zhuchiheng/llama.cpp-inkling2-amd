int llama_server(int argc, char ** argv);

#ifdef _WIN32
#include <windows.h>
#include <dbghelp.h>
#include <cstdio>
#include <cstdarg>

#pragma comment(lib, "dbghelp.lib")

static void crash_log(FILE * f, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(f);
    fflush(stderr);
}

static LONG WINAPI crash_filter(EXCEPTION_POINTERS * ep) {
    FILE * f = fopen("crash-stack.txt", "w");
    if (!f) {
        return EXCEPTION_EXECUTE_HANDLER;
    }

    const EXCEPTION_RECORD * er = ep->ExceptionRecord;
    crash_log(f, "[crash] code=0x%08lx address=%p\n", (unsigned long) er->ExceptionCode, er->ExceptionAddress);

    HANDLE proc = GetCurrentProcess();
    SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
    if (!SymInitialize(proc, nullptr, TRUE)) {
        crash_log(f, "[crash] SymInitialize failed: %lu\n", GetLastError());
        fclose(f);
        return EXCEPTION_EXECUTE_HANDLER;
    }

    CONTEXT ctx = *ep->ContextRecord;
    STACKFRAME64 frame = {};
    frame.AddrPC.Offset    = ctx.Rip;
    frame.AddrPC.Mode      = AddrModeFlat;
    frame.AddrStack.Offset = ctx.Rsp;
    frame.AddrStack.Mode   = AddrModeFlat;
    frame.AddrFrame.Offset = ctx.Rbp;
    frame.AddrFrame.Mode   = AddrModeFlat;

    for (int depth = 0; depth < 64; ++depth) {
        if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, GetCurrentThread(), &frame, &ctx,
                         nullptr, SymFunctionTableAccess64, SymGetModuleBase64, nullptr)) {
            break;
        }
        const DWORD64 addr = frame.AddrPC.Offset;
        if (addr == 0) {
            break;
        }

        char sym_buf[sizeof(SYMBOL_INFO) + 512] = {};
        SYMBOL_INFO * sym = reinterpret_cast<SYMBOL_INFO *>(sym_buf);
        sym->SizeOfStruct = sizeof(SYMBOL_INFO);
        sym->MaxNameLen   = 512;

        DWORD64 disp = 0;
        const char * name = "<unknown>";
        if (SymFromAddr(proc, addr, &disp, sym)) {
            name = sym->Name;
        }

        IMAGEHLP_LINE64 line = {};
        line.SizeOfStruct = sizeof(line);
        DWORD line_disp = 0;
        char loc[512] = "";
        if (SymGetLineFromAddr64(proc, addr, &line_disp, &line)) {
            snprintf(loc, sizeof(loc), "  (%s:%lu)", line.FileName, (unsigned long) line.LineNumber);
        }

        IMAGEHLP_MODULE64 mod = {};
        mod.SizeOfStruct = sizeof(mod);
        const char * mod_name = "?";
        if (SymGetModuleInfo64(proc, addr, &mod)) {
            mod_name = mod.ModuleName;
        }

        crash_log(f, "  #%02d %p %s!%s+0x%llx%s\n", depth, (void *) addr, mod_name, name,
                  (unsigned long long) disp, loc);
    }

    SymCleanup(proc);
    crash_log(f, "[crash] end\n");
    fclose(f);
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

int main(int argc, char ** argv) {
#ifdef _WIN32
    if (getenv("Q4_CRASH_HANDLER") != nullptr) {
        SetUnhandledExceptionFilter(crash_filter);
        fprintf(stderr, "[crash] handler installed\n");
    }
#endif
    return llama_server(argc, argv);
}