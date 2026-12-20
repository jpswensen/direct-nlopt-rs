/* Minimal nlopt_config.h for compiling DIRECT algorithm files standalone */
#ifndef NLOPT_CONFIG_H
#define NLOPT_CONFIG_H

#define HAVE_COPYSIGN 1
#define HAVE_GETTIMEOFDAY 1
#define HAVE_TIME 1
#define HAVE_SYS_TIME_H 1
#define HAVE_UNISTD_H 1
#define HAVE_STDINT_H 1
#define HAVE_ISNAN 1
#define HAVE_ISINF 1
#define HAVE_FPCLASSIFY 1

/* HAVE_QSORT_R is intentionally NOT defined. nlopt_qsort_r then always uses the
   portable qsort_r_fallback, so the order of equal keys is the same on every
   platform. Defining it would switch to the libc qsort_r and can change results. */

#define THREADLOCAL _Thread_local

#define SIZEOF_UNSIGNED_INT 4
#define SIZEOF_UNSIGNED_LONG 8

#define MAJOR_VERSION 2
#define MINOR_VERSION 10
#define BUGFIX_VERSION 1

#endif /* NLOPT_CONFIG_H */
