// Standalone test of two things pirate relies on, on whatever machine it runs on:
//
//   1. CUDA pinned memory (cudaHostAlloc() and cudaHostRegister()) is not limited by
//      the memlock ulimit (RLIMIT_MEMLOCK).
//   2. A kernel can write directly to pinned host memory, through the host pointer.
//
// Compile and run (needs only the CUDA toolkit):
//
//   nvcc -O2 -std=c++17 -o pinned_host_memory pinned_host_memory.cu
//   ./pinned_host_memory [SIZE_IN_GiB]        (default 1; CUDA_VISIBLE_DEVICES picks the GPU)
//
// If the CUDA driver is older than the toolkit, this binary may fail to start; use the
// machine's own nvcc. To target only the local GPU, add '-arch=native'.
//
// The program lowers its own memlock limit to 64 KiB, so no 'ulimit' command is needed.
// A plain mlock() is included as a control: it should FAIL, which shows that the limit
// really is in force. (It succeeds for root, or with CAP_IPC_LOCK, and then the test
// says nothing about the limit.)
//
// Exit status: 0 if the CUDA checks pass, 1 if not.

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/utsname.h>

#include <cuda_runtime.h>


__global__ void write_kernel(uint32_t *out, long n)
{
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += long(gridDim.x) * blockDim.x)
        out[i] = uint32_t(i) ^ 0x5a5a5a5aU;
}


static int nfail = 0;

static bool check(cudaError_t err, const char *what)
{
    if (err == cudaSuccess)
        return true;
    printf("    FAIL: %s: %s\n", what, cudaGetErrorString(err));
    cudaGetLastError();
    nfail++;
    return false;
}


static void print_memlock(const char *label)
{
    struct rlimit r;
    getrlimit(RLIMIT_MEMLOCK, &r);
    auto str = [](rlim_t x) { return (x == RLIM_INFINITY) ? std::string("unlimited") : std::to_string((unsigned long long) x / 1024) + " KiB"; };
    printf("%s: soft %s, hard %s\n", label, str(r.rlim_cur).c_str(), str(r.rlim_max).c_str());
}


// Checks the pointer attributes, then has a kernel fill 'p' and verifies it on the host.
static void check_kernel_write(uint32_t *p, long nbytes)
{
    cudaPointerAttributes attr;
    if (!check(cudaPointerGetAttributes(&attr, p), "cudaPointerGetAttributes"))
        return;

    // A kernel write through any other host pointer would kill the CUDA context.
    if ((attr.type != cudaMemoryTypeHost) || (attr.devicePointer != p)) {
        printf("    FAIL: the device pointer is not equal to the host pointer\n");
        nfail++;
        return;
    }

    long n = nbytes / sizeof(uint32_t);
    memset(p, 0, nbytes);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    write_kernel<<<1024, 256>>>(p, n);
    cudaEventRecord(e1);

    if (!check(cudaDeviceSynchronize(), "kernel write to host memory"))
        return;

    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    for (long i = 0; i < n; i++) {
        if (p[i] != (uint32_t(i) ^ 0x5a5a5a5aU)) {
            printf("    FAIL: wrong value at index %ld\n", i);
            nfail++;
            return;
        }
    }

    printf("    OK: kernel wrote the buffer (%.2f GB/s, contiguous 4-byte stores)\n", nbytes / (ms * 1.0e6));
}


int main(int argc, char **argv)
{
    double gib = (argc > 1) ? atof(argv[1]) : 1.0;
    if (!(gib > 0)) {
        fprintf(stderr, "usage: %s [SIZE_IN_GiB]\n", argv[0]);
        return 2;
    }
    long nbytes = long(gib * (1L << 30)) / 4 * 4;

    // Lower the limit before the first CUDA call.
    print_memlock("memlock limit at startup");
    struct rlimit r;
    getrlimit(RLIMIT_MEMLOCK, &r);
    r.rlim_cur = (r.rlim_max < 65536) ? r.rlim_max : 65536;
    if (setrlimit(RLIMIT_MEMLOCK, &r) != 0) {
        perror("setrlimit");
        return 1;
    }
    print_memlock("memlock limit for test  ");

    struct utsname u;
    uname(&u);
    cudaDeviceProp prop;
    int driver = 0, runtime = 0;
    if (!check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties"))
        return 1;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    printf("host %s, kernel %s\n", u.nodename, u.release);
    printf("GPU %s, driver CUDA %d.%d, runtime CUDA %d.%d\n", prop.name,
           driver / 1000, (driver % 1000) / 10, runtime / 1000, (runtime % 1000) / 10);
    printf("buffer size %.3f GiB\n\n", nbytes / double(1L << 30));

    printf("control: plain mlock() (expected to fail)\n");
    void *m = mmap(nullptr, nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    if (mlock(m, nbytes) == 0)
        printf("    WARNING: mlock() succeeded, so the limit is not being enforced (root or CAP_IPC_LOCK?)\n\n");
    else
        printf("    OK: mlock() failed (%s), so the limit is in force\n\n", strerror(errno));
    munmap(m, nbytes);

    printf("cudaHostAlloc()\n");
    void *p = nullptr;
    if (check(cudaHostAlloc(&p, nbytes, cudaHostAllocDefault), "cudaHostAlloc")) {
        printf("    OK: allocated\n");
        check_kernel_write((uint32_t *) p, nbytes);
        check(cudaFreeHost(p), "cudaFreeHost");
    }

    // The path used by pirate's BumpAllocator for large host buffers.
    printf("\nmmap() + cudaHostRegister()\n");
    m = mmap(nullptr, nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    if (check(cudaHostRegister(m, nbytes, cudaHostRegisterDefault), "cudaHostRegister")) {
        printf("    OK: registered\n");
        check_kernel_write((uint32_t *) m, nbytes);
        check(cudaHostUnregister(m), "cudaHostUnregister");
    }
    munmap(m, nbytes);

    printf("\n%s\n", nfail ? "FAILED" : "PASSED");
    return nfail ? 1 : 0;
}
