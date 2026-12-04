#include <cuda_runtime.h>
#include <rdma/rdma_cma.h>
#include <rdma/rdma_verbs.h>
#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>
#include <cstdint>
#include <cerrno>

static constexpr size_t chunk = 4U << 20, window = 8, bytes = chunk * window;
static constexpr unsigned words = bytes / sizeof(unsigned);
static void fail(const char *msg) {
    perror(msg);
    std::exit(1);
}
static void checked(int rc, const char *msg) {
    if (rc) {
        if (rc > 0)
            errno = rc;
        fail(msg);
    }
}
static void cuda_ok(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}
static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1.e-9 * t.tv_nsec;
}
__global__ void pattern(unsigned *buf, unsigned seed, unsigned *errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) {
        unsigned value = (i * 2654435761u) ^ seed;
        if (!errors)
            buf[i] = value;
        else if (buf[i] != value)
            atomicAdd(errors, 1);
    }
}

struct Info {
    uint64_t address;
    uint32_t key, token;
};
static void completion(rdma_cm_id *id, bool sending) {
    ibv_wc wc{};
    int n = sending ? rdma_get_send_comp(id, &wc) : rdma_get_recv_comp(id, &wc);
    if (n != 1)
        fail("get completion");
    if (wc.status != IBV_WC_SUCCESS) {
        std::fprintf(stderr, "completion: %s\n", ibv_wc_status_str(wc.status));
        std::exit(1);
    }
}
int main(int argc, char **argv) {
    if (argc != 6)
        return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool server = !strcmp(argv[1], "recv");
    const char *local = argv[2], *remote = argv[3], *port = argv[4];
    unsigned seed = strtoul(argv[5], nullptr, 10);
    cuda_ok(cudaSetDevice(0));
    unsigned *host = nullptr, *dev = nullptr, *dev_errors = nullptr;
    cuda_ok(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
    cuda_ok(cudaHostGetDevicePointer(&dev, host, 0));
    pattern<<<(words + 255) / 256, 256>>>(dev, server ? ~seed : seed, nullptr);
    cuda_ok(cudaDeviceSynchronize());
    rdma_addrinfo hints{}, *res = nullptr;
    hints.ai_port_space = RDMA_PS_TCP;
    hints.ai_family = AF_INET;
    hints.ai_flags = server ? RAI_PASSIVE : 0;
    checked(rdma_getaddrinfo(const_cast<char *>(server ? local : remote), const_cast<char *>(port),
                             &hints, &res),
            "rdma_getaddrinfo");
    ibv_qp_init_attr attrs{};
    attrs.cap.max_send_wr = window + 4;
    attrs.cap.max_recv_wr = 4;
    attrs.cap.max_send_sge = attrs.cap.max_recv_sge = 1;
    attrs.qp_type = IBV_QPT_RC;
    rdma_cm_id *ep = nullptr, *id = nullptr;
    checked(rdma_create_ep(&ep, res, nullptr, &attrs), "rdma_create_ep");
    rdma_freeaddrinfo(res);
    if (server) {
        checked(rdma_listen(ep, 1), "rdma_listen");
        std::printf("LISTEN %s\n", local);
        checked(rdma_get_request(ep, &id), "rdma_get_request");
    } else
        id = ep;
    Info tx{}, rx{};
    ibv_mr *data = server ? rdma_reg_write(id, host, bytes) : rdma_reg_msgs(id, host, bytes);
    ibv_mr *txmr = rdma_reg_msgs(id, &tx, sizeof tx), *rxmr = rdma_reg_msgs(id, &rx, sizeof rx);
    if (!data || !txmr || !rxmr)
        fail("register pinned buffer / control");
    auto receive = [&]() {
        checked(rdma_post_recv(id, nullptr, &rx, sizeof rx, rxmr), "post receive");
    };
    auto send = [&]() {
        checked(rdma_post_send(id, nullptr, &tx, sizeof tx, txmr, IBV_SEND_SIGNALED), "post send");
        completion(id, true);
    };
    receive();
    rdma_conn_param param{};
    param.retry_count = 7;
    param.rnr_retry_count = 7;
    if (!server)
        checked(rdma_connect(id, &param), "RDMA connect");
    char lip[INET_ADDRSTRLEN]{}, rip[INET_ADDRSTRLEN]{};
    inet_ntop(AF_INET, &((sockaddr_in *)rdma_get_local_addr(id))->sin_addr, lip, sizeof lip);
    inet_ntop(AF_INET, &((sockaddr_in *)rdma_get_peer_addr(id))->sin_addr, rip, sizeof rip);
    if (strcmp(local, lip) || strcmp(remote, rip)) {
        std::fprintf(stderr, "Unexpected RDMA route %s %s\n", lip, rip);
        return 1;
    }
    if (server)
        checked(rdma_accept(id, &param), "RDMA accept");
    int rc = 0;
    if (server) {
        tx.address = (uintptr_t)host;
        tx.key = data->rkey;
        tx.token = seed;
        send();
        completion(id, false);
        if (rx.token != seed)
            return 1;
        cuda_ok(cudaMalloc(&dev_errors, sizeof(unsigned)));
        cuda_ok(cudaMemset(dev_errors, 0, sizeof(unsigned)));
        pattern<<<(words + 255) / 256, 256>>>(dev, seed, dev_errors);
        cuda_ok(cudaDeviceSynchronize());
        unsigned errors;
        cuda_ok(cudaMemcpy(&errors, dev_errors, sizeof errors, cudaMemcpyDeviceToHost));
        std::printf("CHECK %s %s words=%u mismatches=%u\n", lip,
                    ibv_get_device_name(id->verbs->device), words, errors);
        tx.token = errors;
        send();
        rc = errors ? 1 : 0;
        cuda_ok(cudaFree(dev_errors));
    } else {
        completion(id, false);
        if (rx.token != seed)
            return 1;
        uint64_t base = rx.address;
        uint32_t key = rx.key;
        receive();
        std::puts("READY");
        if (std::getchar() != 'G')
            return 1;
        uint64_t transferred = 0;
        double begin = now(), end;
        do {
            for (unsigned i = 0; i < window; ++i) {
                size_t off = i * chunk;
                checked(rdma_post_write(id, nullptr, (char *)host + off, chunk, data,
                                        i + 1 == window ? IBV_SEND_SIGNALED : 0, base + off, key),
                        "post RDMA write");
            }
            completion(id, true);
            transferred += bytes;
            end = now();
        } while (end - begin < 12.0);
        tx.token = seed;
        send();
        completion(id, false);
        if (rx.token)
            return 1;
        std::printf("RESULT %s %s %llu %.9f %.9f\n", lip, ibv_get_device_name(id->verbs->device),
                    (unsigned long long)transferred, begin, end);
    }
    rdma_dereg_mr(rxmr);
    rdma_dereg_mr(txmr);
    rdma_dereg_mr(data);
    rdma_destroy_ep(id);
    if (server)
        rdma_destroy_ep(ep);
    cuda_ok(cudaFreeHost(host));
    return rc;
}
