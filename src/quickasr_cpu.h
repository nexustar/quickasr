/*
 * quickasr_cpu.h - whether this CPU has the instructions the library was built for
 */
#ifndef QUICKASR_CPU_H
#define QUICKASR_CPU_H

#include <stddef.h>

/* The features this build uses that the CPU (or the OS) lacks, "AVX2, FMA", in buf;
 * NULL when it has them all. Without the check they end in SIGILL. */
const char *qa_cpu_missing(char *buf, size_t cap);

/* What is between the two is compiled for any x86-64 CPU, whatever -march says: the
 * functions that run before qa_cpu_missing() was asked, or report what it said. Before
 * the system headers, whose always_inline functions must match the callers. GCC undefines
 * __AVX2__ and the like in between. Only on
 * x86-64, where the released builds need more than the baseline. */
#define QA_PRAGMA(x) _Pragma(#x)
#if defined(__x86_64__) && defined(__clang__)
#define QA_ANY_CPU_BEGIN QA_PRAGMA(clang attribute push(__attribute__((target( \
    "arch=x86-64,no-avx,no-bmi,no-bmi2,no-lzcnt,no-popcnt,no-movbe"))), apply_to = function))
#define QA_ANY_CPU_END _Pragma("clang attribute pop")
#elif defined(__x86_64__) && defined(__GNUC__)
#define QA_ANY_CPU_BEGIN QA_PRAGMA(GCC push_options) \
    QA_PRAGMA(GCC target("arch=x86-64,no-avx,no-bmi,no-bmi2,no-lzcnt,no-popcnt,no-movbe"))
#define QA_ANY_CPU_END _Pragma("GCC pop_options")
#else
#define QA_ANY_CPU_BEGIN
#define QA_ANY_CPU_END
#endif

#endif
