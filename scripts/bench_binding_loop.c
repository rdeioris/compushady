/* Native-only loops for scripts/bench_binding.py: the same C API calls the Python binding makes,
 * repeated in C, so the difference is what the binding (ctypes and the Python layers) adds.
 * Build: cc -O2 -shared -fPIC -o bench_binding_loop.so bench_binding_loop.c */
#include <stddef.h>
#include <stdint.h>
#include <time.h>

typedef int32_t (*dispatch_fn)(void *, const void *, uint32_t, uint32_t, uint32_t, const uint8_t *, size_t);
typedef uint32_t (*cap_fn)(const void *);
typedef int32_t (*upload_fn)(const void *, const uint8_t *, size_t, uint64_t);

static uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* Every loop returns the elapsed nanoseconds, or UINT64_MAX when a call failed. */

uint64_t loop_dispatch(dispatch_fn f, void *list, const void *compute, const uint8_t *push, size_t push_len, uint32_t n)
{
    uint64_t start = now_ns();
    for (uint32_t i = 0; i < n; i++)
        if (f(list, compute, 1, 1, 1, push, push_len) != 0)
            return UINT64_MAX;
    return now_ns() - start;
}

uint64_t loop_cap(cap_fn f, const void *device, uint32_t n)
{
    volatile uint32_t sink = 0;
    uint64_t start = now_ns();
    for (uint32_t i = 0; i < n; i++)
        sink += f(device);
    (void)sink;
    return now_ns() - start;
}

uint64_t loop_upload(upload_fn f, const void *resource, const uint8_t *data, size_t len, uint32_t n)
{
    uint64_t start = now_ns();
    for (uint32_t i = 0; i < n; i++)
        if (f(resource, data, len, 0) != 0)
            return UINT64_MAX;
    return now_ns() - start;
}
