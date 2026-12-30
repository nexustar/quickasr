//go:build !quickasr_system

/*
 * quickasr_cpu.c - the CPU check (see quickasr_cpu.h)
 *
 * What is needed follows from the compiler's own macros, so it is right for any -march.
 */

#include "quickasr_cpu.h"

/* The tables come before QA_ANY_CPU_BEGIN: GCC's target pragma undefines __AVX2__ and the
 * like, which would leave nothing to check */
#if defined(__linux__) && defined(__aarch64__)
#include <asm/hwcap.h>
#endif

#if defined(__x86_64__)

enum { L1_ECX, L7_EBX, EXT_ECX, N_REGS };
#define YMM 0x06u   /* the registers the OS must save, as bits of XCR0 */
#define ZMM 0xe6u

static const struct {
    const char *name;
    int reg, bit;
    unsigned os;
} needed[] = {
#ifdef __AVX2__
    {"AVX2", L7_EBX, 5, YMM},
#endif
#ifdef __FMA__
    {"FMA", L1_ECX, 12, YMM},
#endif
#ifdef __F16C__
    {"F16C", L1_ECX, 29, YMM},
#endif
#ifdef __BMI__
    {"BMI1", L7_EBX, 3, 0},
#endif
#ifdef __BMI2__
    {"BMI2", L7_EBX, 8, 0},
#endif
#ifdef __LZCNT__
    {"LZCNT", EXT_ECX, 5, 0},
#endif
#ifdef __MOVBE__
    {"MOVBE", L1_ECX, 22, 0},
#endif
#ifdef __AVX512F__
    {"AVX512F", L7_EBX, 16, ZMM},
#endif
#ifdef __AVX512DQ__
    {"AVX512DQ", L7_EBX, 17, ZMM},
#endif
#ifdef __AVX512BW__
    {"AVX512BW", L7_EBX, 30, ZMM},
#endif
#ifdef __AVX512VL__
    {"AVX512VL", L7_EBX, 31, ZMM},
#endif
    {NULL, 0, 0, 0}
};

#elif defined(__linux__) && defined(__aarch64__)

static const struct {
    const char *name;
    unsigned long hwcap;
} needed[] = {
    /* The release's OpenBLAS is built for ARMv8.2, which no macro here tells;
     * LSE atomics stand for it, as in the npm and Python packages */
#if defined(__ARM_FEATURE_ATOMICS) || defined(QUICKASR_BLAS_ARMV8_2)
    {"LSE atomics (ARMv8.2)", HWCAP_ATOMICS},
#endif
#ifdef __ARM_FEATURE_DOTPROD
    {"DOTPROD", HWCAP_ASIMDDP},
#endif
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    {"FP16", HWCAP_ASIMDHP},
#endif
#ifdef __ARM_FEATURE_SVE
    {"SVE", HWCAP_SVE},
#endif
    {NULL, 0}
};

#endif

QA_ANY_CPU_BEGIN

#include <stdio.h>
#include <string.h>
#if defined(__x86_64__)
#include <cpuid.h>
#ifdef __APPLE__
#include <stdlib.h>
#include <sys/sysctl.h>
#endif
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

#if defined(__x86_64__)

#ifdef __APPLE__
/* Rosetta has run AVX2 and the rest of x86-64-v3 since macOS 15 (Darwin 24), but cpuid
 * denies it unless ROSETTA_ADVERTISE_AVX is set */
static int rosetta_v3(void) {
    int translated = 0;
    char release[32] = "";
    size_t n = sizeof(translated), m = sizeof(release) - 1;
    return sysctlbyname("sysctl.proc_translated", &translated, &n, NULL, 0) == 0 && translated == 1 &&
           sysctlbyname("kern.osrelease", release, &m, NULL, 0) == 0 && atoi(release) >= 24;
}
#endif

static void read_cpu(unsigned regs[N_REGS], unsigned *os) {
    unsigned a, b, c, d;
    memset(regs, 0, N_REGS * sizeof(regs[0]));
    *os = 0;
    if (__get_cpuid(1, &a, &b, &c, &d)) regs[L1_ECX] = c;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) regs[L7_EBX] = b;
    if (__get_cpuid(0x80000001u, &a, &b, &c, &d)) regs[EXT_ECX] = c;
    if (regs[L1_ECX] & (1u << 27)) {   /* OSXSAVE: xgetbv works */
        __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
        *os = a;
    }
#ifdef __APPLE__
    if (*os & 4u) *os |= ZMM;   /* macOS turns AVX-512 on at a thread's first use */
    if (rosetta_v3()) {
        regs[L1_ECX] |= 1u << 12 | 1u << 22 | 1u << 29;          /* FMA, MOVBE, F16C */
        regs[L7_EBX] |= 1u << 3 | 1u << 5 | 1u << 8;             /* BMI1, AVX2, BMI2 */
        regs[EXT_ECX] |= 1u << 5;                                /* LZCNT */
        *os |= YMM;
    }
#endif
}

#define HAS(n) ((regs[(n).reg] >> (n).bit & 1u) && (os & (n).os) == (n).os)

#elif defined(__linux__) && defined(__aarch64__)

#define HAS(n) (hwcap & (n).hwcap)

#endif

const char *qa_cpu_missing(char *buf, size_t cap) {
    size_t len = 0;
    buf[0] = '\0';
#ifdef HAS
#if defined(__x86_64__)
    unsigned regs[N_REGS], os;
    read_cpu(regs, &os);
#else
    unsigned long hwcap = getauxval(AT_HWCAP);
#endif
    for (int i = 0; needed[i].name; i++) {
        if (HAS(needed[i]) || len >= cap) continue;
        len += (size_t)snprintf(buf + len, cap - len, "%s%s", len ? ", " : "", needed[i].name);
    }
#else
    (void)cap;
#endif
    return len ? buf : NULL;
}

QA_ANY_CPU_END
