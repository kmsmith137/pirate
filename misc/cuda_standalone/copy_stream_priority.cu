// Standalone test: does CUDA stream priority affect the order of cudaMemcpyAsync()?
//
// The question: if a lot of large copies are queued on a normal-priority stream, and then a
// small copy in the same direction is submitted on a high-priority stream, does the small
// copy jump the queue, or does it wait for all the large ones?
//
// Compile and run (needs only the CUDA toolkit):
//
//   nvcc -O2 -std=c++17 -o copy_stream_priority copy_stream_priority.cu
//   ./copy_stream_priority            (CUDA_VISIBLE_DEVICES picks the GPU)
//
// Allocates about 100 MB on the GPU and in pinned host memory, and takes a few seconds.
// The GPU should be otherwise idle, or the timings will be noisy.
//
// Reading the output: each line queues 'nbulk' copies of 16 MiB, then times one small copy.
// "done first" is the number of queued copies which had finished when the small copy did:
//
//   done first = all of them (or all but one)  ->  the small copy waited its turn (FIFO)
//   done first = a few                         ->  the small copy jumped the queue
//
// Each small-copy size is tried separately, since a driver may send very small copies by a
// different path. Compare the "HIGH priority" line with the "normal priority" line above it:
// priority matters only if they differ.
//
// "bulk on 4 streams" shows whether the small copy waits behind everything that was queued
// before it (done first = 128), or only behind part of it. "per stream" is the number of
// finished copies on each of the 4 bulk streams.
//
// The last line of each direction queues the large copies in the OPPOSITE direction. It is
// a control: PCIe is full duplex, so there the small copy should not wait.

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>

#include <cuda_runtime.h>


#define CUDA_CHECK(x) do { cudaError_t err = (x); if (err != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(err)); exit(1); } } while (0)

static const long bulk_nbytes = 16L << 20;
static const int nbulk = 128;             // 2 GiB queued
static const int nslots = 4;              // bulk copies cycle through this many buffers
static const long max_small_nbytes = 1L << 20;


struct Buffers {
    char *gpu_bulk, *host_bulk, *gpu_small, *host_small;

    void copy(cudaStream_t s, bool to_host, bool small, long nbytes, int i) const
    {
        char *g = small ? gpu_small : gpu_bulk + (i % nslots) * bulk_nbytes;
        char *h = small ? host_small : host_bulk + (i % nslots) * bulk_nbytes;
        if (to_host)
            CUDA_CHECK(cudaMemcpyAsync(h, g, nbytes, cudaMemcpyDeviceToHost, s));
        else
            CUDA_CHECK(cudaMemcpyAsync(g, h, nbytes, cudaMemcpyHostToDevice, s));
    }
};


static double now_ms()
{
    return std::chrono::duration<double, std::milli> (std::chrono::steady_clock::now().time_since_epoch()).count();
}


// Queues the bulk copies (round-robin over 'bulk_streams'), then one small copy on 'small_stream'.
static void run_case(const char *label, const Buffers &buf, const std::vector<cudaStream_t> &bulk_streams,
                     bool bulk_to_host, int nqueue, cudaStream_t small_stream, bool small_to_host, long small_nbytes)
{
    std::vector<cudaEvent_t> events(nqueue);
    for (cudaEvent_t &e: events)
        CUDA_CHECK(cudaEventCreate(&e));

    double t0 = now_ms();

    for (int i = 0; i < nqueue; i++) {
        cudaStream_t s = bulk_streams[i % bulk_streams.size()];
        buf.copy(s, bulk_to_host, false, bulk_nbytes, i);
        CUDA_CHECK(cudaEventRecord(events[i], s));
    }

    double t1 = now_ms();
    buf.copy(small_stream, small_to_host, true, small_nbytes, 0);
    CUDA_CHECK(cudaStreamSynchronize(small_stream));
    double t2 = now_ms();

    int ndone = 0;
    std::vector<int> ndone_stream(bulk_streams.size(), 0);
    for (int i = 0; i < nqueue; i++) {
        if (cudaEventQuery(events[i]) == cudaSuccess) {
            ndone++;
            ndone_stream[i % bulk_streams.size()]++;
        }
    }
    cudaGetLastError();     // cudaEventQuery() leaves cudaErrorNotReady behind

    CUDA_CHECK(cudaDeviceSynchronize());
    double t3 = now_ms();

    for (cudaEvent_t e: events)
        CUDA_CHECK(cudaEventDestroy(e));

    printf("    %-52s %6ld KiB  small copy %9.3f ms", label, small_nbytes >> 10, t2 - t1);
    if (nqueue > 0) {
        printf("   done first %3d/%d   all bulk %7.1f ms   (submit %.1f ms)", ndone, nqueue, t3 - t0, t1 - t0);
        if (bulk_streams.size() > 1) {
            printf("   per stream:");
            for (int n: ndone_stream)
                printf(" %d", n);
        }
    }
    printf("\n");
}


int main()
{
    cudaDeviceProp prop;
    int driver = 0, runtime = 0, least = 0, greatest = 0;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    printf("GPU %s, driver CUDA %d.%d, runtime CUDA %d.%d, async copy engines %d\n", prop.name,
           driver / 1000, (driver % 1000) / 10, runtime / 1000, (runtime % 1000) / 10, prop.asyncEngineCount);
    printf("stream priorities: least %d, greatest %d (lower number = higher priority)\n", least, greatest);

    Buffers buf;
    CUDA_CHECK(cudaMalloc(&buf.gpu_bulk, nslots * bulk_nbytes));
    CUDA_CHECK(cudaMalloc(&buf.gpu_small, max_small_nbytes));
    CUDA_CHECK(cudaHostAlloc(&buf.host_bulk, nslots * bulk_nbytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&buf.host_small, max_small_nbytes, cudaHostAllocDefault));

    // bulk[2][...] are the normal-priority streams, one set per direction (0 = to GPU).
    // 'other' is normal priority, 'high' is the greatest priority the device offers.
    std::vector<cudaStream_t> bulk[2];
    cudaStream_t other[2], high[2];
    for (int d = 0; d < 2; d++) {
        bulk[d].resize(4);
        for (cudaStream_t &s: bulk[d])
            CUDA_CHECK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, 0));
        CUDA_CHECK(cudaStreamCreateWithPriority(&other[d], cudaStreamNonBlocking, 0));
        CUDA_CHECK(cudaStreamCreateWithPriority(&high[d], cudaStreamNonBlocking, greatest));
    }

    // Warm-up.
    for (int d = 0; d < 2; d++) {
        bool to_host = (d == 1);
        for (int i = 0; i < nslots; i++)
            buf.copy(bulk[d][0], to_host, false, bulk_nbytes, i);
        buf.copy(high[d], to_host, true, max_small_nbytes, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int d = 0; d < 2; d++) {
        bool to_host = (d == 1);
        const char *dir = to_host ? "GPU to host" : "host to GPU";

        for (long small_nbytes: { 4L << 10, 64L << 10, 256L << 10, 1L << 20 }) {
            printf("\n%s, small copy of %ld KiB\n", dir, small_nbytes >> 10);
            std::vector<cudaStream_t> one = { bulk[d][0] };

            run_case("idle, high-priority stream", buf, one, to_host, 0, high[d], to_host, small_nbytes);
            run_case("bulk on 1 stream, small on normal priority", buf, one, to_host, nbulk, other[d], to_host, small_nbytes);
            run_case("bulk on 1 stream, small on HIGH priority", buf, one, to_host, nbulk, high[d], to_host, small_nbytes);
            run_case("bulk on 4 streams, small on normal priority", buf, bulk[d], to_host, nbulk, other[d], to_host, small_nbytes);
            run_case("bulk on 4 streams, small on HIGH priority", buf, bulk[d], to_host, nbulk, high[d], to_host, small_nbytes);
            run_case("control: bulk in opposite direction", buf, { bulk[1-d][0] }, !to_host, nbulk, high[d], to_host, small_nbytes);
        }
    }

    return 0;
}
