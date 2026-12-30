#define _GNU_SOURCE
#include <arpa/inet.h>
#include <math.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include "vision_vk.h"

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y);
}
static int http_connect(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0); int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct sockaddr_in sa = {.sin_family=AF_INET, .sin_port=htons(18089)};
    inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
    return connect(fd, (struct sockaddr *)&sa, sizeof(sa)) == 0 ? fd : -1;
}
static double parse_num(const char *s, const char *k) {
    const char *p = strstr(s, k); if (!p) return -1;
    p += strlen(k); while (*p == ' ' || *p == ':') p++; return strtod(p, NULL);
}
static int http_req(int fd, const char *hdr, size_t hl, const char *body, size_t bl, double *pms) {
    if (send(fd, hdr, hl, MSG_NOSIGNAL) != (ssize_t)hl) return -1;
    if (send(fd, body, bl, MSG_NOSIGNAL) != (ssize_t)bl) return -1;
    char buf[16384]; size_t got = 0, he = 0; int cl = -1;
    while (got < sizeof(buf)-1) {
        ssize_t n = recv(fd, buf+got, sizeof(buf)-1-got, 0); if (n <= 0) return -1;
        got += (size_t)n; buf[got] = 0;
        if (!he) { char *e = strstr(buf, "\r\n\r\n"); if (e) { he = (size_t)(e-buf)+4; char *c = strcasestr(buf,"Content-Length:"); if (c) cl = atoi(c+15); } }
        if (he && cl >= 0 && (int)(got-he) >= cl) break;
    }
    if (pms) *pms = parse_num(buf+he, "\"prompt_ms\"");
    return strstr(buf, "200 OK") ? 0 : -2;
}

typedef struct {
    VisionVK *v;
    int fd;
    const char *hdr, *body;
    size_t hl, bl;
    double vis_ms, bb_ms, bb_srv;
    int v_rc, b_rc;
} Args;

static void *run_vis(void *p) {
    Args *a = p;
    VisionTiming t;
    double t0 = now_ms();
    a->v_rc = vision_vk_encode(a->v, VK_NULL_HANDLE, 0, 256, 128, 1.0f, 0.0f, &t);
    a->vis_ms = now_ms() - t0;
    return NULL;
}
static void *run_bb(void *p) {
    Args *a = p;
    double t0 = now_ms();
    a->b_rc = http_req(a->fd, a->hdr, a->hl, a->body, a->bl, &a->bb_srv);
    a->bb_ms = now_ms() - t0;
    return NULL;
}

int main(void) {
    VisionVK *v = vision_vk_create_standalone(
        "<scratch>/helix-desktop/models/mmproj-LFM3-VL-2B-F16.gguf",
        "<scratch>/helix-desktop/runtime/shaders", 256);
    float *img = calloc(256*128*3, sizeof(float));
    vision_vk_upload_rgb(v, img, 256, 128);
    free(img);

    char content[128] = {0}; for (int i = 0; i < 21; i++) strcat(content, "a ");
    char body[512]; int bl = snprintf(body, sizeof(body),
        "{\"model\":\"LiquidAI/LFM3-VL-2B\",\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],\"max_tokens\":1,\"temperature\":0.0,\"stream\":false}", content);
    char hdr[256]; int hl = snprintf(hdr, sizeof(hdr),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:18089\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: keep-alive\r\n\r\n", bl);
    int fd = http_connect();
    if (fd < 0) return 1;

    // warmup
    for (int i = 0; i < 10; i++) {
        vision_vk_encode(v, VK_NULL_HANDLE, 0, 256, 128, 1.0f, 0.0f, NULL);
        if (http_req(fd, hdr, hl, body, bl, NULL) == -1) { close(fd); fd = http_connect(); http_req(fd, hdr, hl, body, bl, NULL); }
    }

    const int N = 40;
    double step_ms[40], vis_ms[40], bb_ms[40], bbs_ms[40];
    int ok = 0;
    for (int i = 0; i < N; i++) {
        Args a = { .v = v, .fd = fd, .hdr = hdr, .body = body, .hl = hl, .bl = bl };
        double t0 = now_ms();
        pthread_t tv, tb;
        pthread_create(&tv, NULL, run_vis, &a);
        pthread_create(&tb, NULL, run_bb, &a);
        pthread_join(tv, NULL);
        pthread_join(tb, NULL);
        if (a.b_rc != 0) {
            close(fd); fd = http_connect();
            a.fd = fd;
            t0 = now_ms();
            pthread_create(&tv, NULL, run_vis, &a);
            pthread_create(&tb, NULL, run_bb, &a);
            pthread_join(tv, NULL);
            pthread_join(tb, NULL);
        }
        if (a.v_rc != 0 || a.b_rc != 0 || a.bb_srv <= 0) { fprintf(stderr, "overlap req failed v=%d b=%d srv=%.3f\n", a.v_rc, a.b_rc, a.bb_srv); return 2; }
        step_ms[ok] = now_ms() - t0;
        vis_ms[ok] = a.vis_ms;
        bb_ms[ok] = a.bb_ms;
        bbs_ms[ok] = a.bb_srv;
        ok++;
    }
    qsort(step_ms, N, sizeof(double), cmp_d);
    qsort(vis_ms, N, sizeof(double), cmp_d);
    qsort(bb_ms, N, sizeof(double), cmp_d);
    qsort(bbs_ms, N, sizeof(double), cmp_d);
    printf("CONCURRENT OVERLAP [VisionVK M=32 || loom-serve pp32+tg1] (n=%d):\n", N);
    printf("  concurrent VisionVK wall : p50=%.3f ms  p95=%.3f ms\n", vis_ms[N/2], vis_ms[(int)(N*0.95)]);
    printf("  concurrent loom-serve    : p50=%.3f ms  p95=%.3f ms  (srv prompt p50=%.3f ms)\n", bb_ms[N/2], bb_ms[(int)(N*0.95)], bbs_ms[N/2]);
    printf("  step wall max(vis, bb)   : p50=%.3f ms  p95=%.3f ms  (%.1f Hz p50 / %.1f Hz p95)\n",
        step_ms[N/2], step_ms[(int)(N*0.95)], 1000.0/step_ms[N/2], 1000.0/step_ms[(int)(N*0.95)]);
    close(fd);
    vision_vk_destroy(v);
    return 0;
}
