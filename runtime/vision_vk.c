#define _GNU_SOURCE
#include "vision_vk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define CHECK_VK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "Vulkan error %d at %s:%d\n", (int)_r, __FILE__, __LINE__); exit(1); } } while(0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t r = (mant >> shift) + ((mant >> (shift - 1)) & 1u);
        return (uint16_t)(sign | r);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t r = (exp << 10) | (mant >> 13);
    if ((mant & 0x1000u) && ((mant & 0x2FFFu) != 0 || (r & 1u))) r++;
    return (uint16_t)(sign | r);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

typedef struct {
    char name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t rel_off;
    size_t n_elems;
    size_t n_bytes;
} GgufTensor;

static uint64_t rd_u64(FILE *f) { uint64_t v; if (fread(&v, 8, 1, f) != 1) exit(2); return v; }
static uint32_t rd_u32(FILE *f) { uint32_t v; if (fread(&v, 4, 1, f) != 1) exit(2); return v; }

static void skip_gguf_val(FILE *f, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: fseek(f, 1, SEEK_CUR); break;
        case 2: case 3: fseek(f, 2, SEEK_CUR); break;
        case 4: case 5: case 6: fseek(f, 4, SEEK_CUR); break;
        case 10: case 11: case 12: fseek(f, 8, SEEK_CUR); break;
        case 8: { uint64_t n = rd_u64(f); fseek(f, (long)n, SEEK_CUR); break; }
        case 9: {
            uint32_t et = rd_u32(f);
            uint64_t ln = rd_u64(f);
            for (uint64_t i = 0; i < ln; i++) skip_gguf_val(f, et);
            break;
        }
        default: fprintf(stderr, "unknown gguf kv type %u\n", t); exit(2);
    }
}

static size_t align_up(size_t x, size_t a) { return (x + a - 1) & ~(a - 1); }

static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    fprintf(stderr, "no mem type for flags 0x%x\n", (unsigned)req);
    exit(1);
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *mapped;
    VkDeviceSize size;
} GpuBuf;

static GpuBuf create_buf(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, int map_it) {
    GpuBuf b = {0};
    b.size = sz;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    CHECK_VK(vkCreateBuffer(dev, &bi, NULL, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(phys, mr.memoryTypeBits, props),
    };
    CHECK_VK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
    CHECK_VK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (map_it) CHECK_VK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
    return b;
}

static void destroy_buf(VkDevice dev, GpuBuf *b) {
    if (b->mapped) vkUnmapMemory(dev, b->mem);
    if (b->buf) vkDestroyBuffer(dev, b->buf, NULL);
    if (b->mem) vkFreeMemory(dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static VkShaderModule load_spv(VkDevice dev, const char *dir, const char *name) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc((size_t)sz);
    if (fread(code, 1, (size_t)sz, f) != (size_t)sz) { perror(path); exit(1); }
    fclose(f);
    VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)sz,
        .pCode = code,
    };
    VkShaderModule mod;
    CHECK_VK(vkCreateShaderModule(dev, &ci, NULL, &mod));
    free(code);
    return mod;
}

static VkDescriptorSetLayout make_dsl(VkDevice dev, uint32_t n_bufs) {
    VkDescriptorSetLayoutBinding bindings[8];
    for (uint32_t i = 0; i < n_bufs; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = n_bufs,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout dsl;
    CHECK_VK(vkCreateDescriptorSetLayout(dev, &ci, NULL, &dsl));
    return dsl;
}

static VkPipelineLayout make_pl(VkDevice dev, VkDescriptorSetLayout dsl, uint32_t pc_bytes) {
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = pc_bytes };
    VkPipelineLayoutCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = pc_bytes ? 1 : 0,
        .pPushConstantRanges = pc_bytes ? &pcr : NULL,
    };
    VkPipelineLayout pl;
    CHECK_VK(vkCreatePipelineLayout(dev, &ci, NULL, &pl));
    return pl;
}

static VkPipeline make_pipe(VkDevice dev, VkShaderModule mod, VkPipelineLayout pl, const VkSpecializationInfo *spec, int req_sg32) {
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32,
    };
    VkPipelineShaderStageCreateInfo st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = req_sg32 ? &sg : NULL,
        .flags = req_sg32 ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = mod,
        .pName = "main",
        .pSpecializationInfo = spec,
    };
    VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = st,
        .layout = pl,
    };
    VkPipeline pipe;
    CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe));
    return pipe;
}

static VkPipeline make_fast_pipe(VkDevice dev, VkShaderModule mod, VkPipelineLayout pl,
    uint32_t bm, uint32_t bn, uint32_t bk, uint32_t sgm, uint32_t sgn, uint32_t mode, uint32_t threads)
{
    uint32_t vals[7] = { bm, bn, bk, sgm, sgn, mode, threads };
    VkSpecializationMapEntry map[7];
    for (uint32_t i = 0; i < 7; i++) map[i] = (VkSpecializationMapEntry){ i, i * 4, 4 };
    VkSpecializationInfo si = { 7, map, sizeof(vals), vals };
    return make_pipe(dev, mod, pl, &si, 1);
}

static VkPipeline make_dir_pipe(VkDevice dev, VkShaderModule mod, VkPipelineLayout pl,
    uint32_t sm, uint32_t sn, uint32_t wgm, uint32_t wgn, uint32_t mode, uint32_t threads, uint32_t kunroll)
{
    uint32_t vals[7] = { sm, sn, wgm, wgn, mode, threads, kunroll };
    VkSpecializationMapEntry map[7];
    for (uint32_t i = 0; i < 7; i++) map[i] = (VkSpecializationMapEntry){ i, i * 4, 4 };
    VkSpecializationInfo si = { 7, map, sizeof(vals), vals };
    return make_pipe(dev, mod, pl, &si, 1);
}

static VkPipeline make_small_m_pipe(VkDevice dev, VkShaderModule mod, VkPipelineLayout pl, uint32_t mode) {
    uint32_t val = mode;
    VkSpecializationMapEntry map = { 0, 0, 4 };
    VkSpecializationInfo si = { 1, &map, 4, &val };
    return make_pipe(dev, mod, pl, &si, 1);
}

typedef struct {
    VkDeviceSize off;     // F16 weight offset, or Q8_0 qs offset
    VkDeviceSize ds_off;  // Q8_0 fp16 scales offset (0 if F16)
    VkDeviceSize qs_sz;   // byte size of off buffer
    VkDeviceSize ds_sz;   // byte size of ds buffer (0 if F16)
} WtRef;

typedef struct {
    int is_conv;
    VkDeviceSize ln1_w, ln2_w;
    WtRef conv_in, conv_out;
    VkDeviceSize conv_dw;
    WtRef attn_q, attn_k, attn_v, attn_o;
    VkDeviceSize q_norm, k_norm;
    WtRef ffn_gate, ffn_up, ffn_down;
} LayerOff;

struct VisionVK {
    int owns_vk;
    int is_q8;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qf;
    float ts_period_ns;

    uint32_t max_m;
    uint32_t max_m_pad;
    uint32_t max_pos;
    uint32_t max_pos_pad;

    GpuBuf weights;
    VkDeviceSize w_patch, w_emb_norm;
    VkDeviceSize mm_in_norm_w, mm_in_norm_b;
    WtRef mm0_w, mm2_w;
    VkDeviceSize mm0_b, mm2_b;
    LayerOff layers[14];

    GpuBuf buf_img;
    GpuBuf buf_x, buf_x2, buf_n, buf_proj, buf_q, buf_k, buf_v, buf_attn;
    GpuBuf buf_gate, buf_up, buf_merge, buf_mm0, buf_out, buf_dummy;
    size_t scratch_bytes;

    VkShaderModule sm_patch, sm_rms, sm_fast, sm_dir, sm_small, sm_conv, sm_swiglu, sm_swiglu_f, sm_rope, sm_attn, sm_attn_v2, sm_lnm;
    VkShaderModule sm_q8_fast, sm_q8_small, sm_q8_f3;
    VkDescriptorSetLayout dsl_patch, dsl_rms, dsl_gemm, dsl_q8, dsl_small, dsl_conv, dsl_swiglu, dsl_swiglu_f, dsl_rope, dsl_attn, dsl_lnm;
    VkPipelineLayout pl_patch, pl_rms, pl_gemm, pl_q8, pl_small, pl_conv, pl_swiglu, pl_swiglu_f, pl_rope, pl_attn, pl_lnm;

    VkPipeline p_patch, p_rms, p_conv, p_swiglu, p_swiglu_f, p_rope, p_attn, p_attn_v2, p_lnm;
    // Shape-optimal GEMM pipelines
    VkPipeline p_dir64_plain, p_dir64_res;       // 64x64 (2x2, 2x2) direct global coopmat (best for M=128)
    VkPipeline p_fast128x32_plain;               // 128x32x64 (8x1) (best for 128x3072x1024)
    VkPipeline p_fast128x64_plain, p_fast128x64_res, p_fast128x64_gelu, p_fast128x64_f32b; // best for M>=256
    VkPipeline p_fast64_gelu, p_fast64_f32b;     // fallback for M=64 projector
    VkPipeline p_small_gelu, p_small_f32b;       // coalesced uvec4 streaming for M=32 projector
    // Split Q8_0 GEMM pipelines
    VkPipeline p_q8_128x32_plain, p_q8_128x32_res;
    VkPipeline p_q8_128x64_plain, p_q8_128x64_res, p_q8_128x64_gelu, p_q8_128x64_f32b;
    VkPipeline p_q8_64x64_gelu, p_q8_64x64_f32b;
    VkPipeline p_q8_s32_gelu, p_q8_s32_f32b;
    VkPipeline p_q8_s64_gelu, p_q8_s64_f32b;
    VkPipeline p_q8_f3_128x64_p, p_q8_f3_128x64_r, p_q8_f3_128x32_p, p_q8_f3_128x32_r, p_q8_f3_128x16_p, p_q8_f3_32x64_g, p_q8_f3_32x64_b;

    VkCommandPool cpool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool qpool;
    VkDescriptorPool dpool;

    int cached_valid;
    uint32_t cached_w, cached_h;
    VkBuffer cached_ext_rgb;
    float cached_scale, cached_bias;
};

static int find_tensor(const GgufTensor *ts, uint32_t nt, const char *name) {
    for (uint32_t i = 0; i < nt; i++) if (strcmp(ts[i].name, name) == 0) return (int)i;
    return -1;
}

static VkPipeline make_q8_f3_pipe(VkDevice dev, VkShaderModule mod, VkPipelineLayout pl,
    uint32_t bm, uint32_t bn, uint32_t sgm, uint32_t sgn, uint32_t mode, uint32_t threads)
{
    uint32_t vals[6] = { bm, bn, sgm, sgn, mode, threads };
    VkSpecializationMapEntry map[6];
    for (uint32_t i = 0; i < 6; i++) map[i] = (VkSpecializationMapEntry){ i, i * 4, 4 };
    VkSpecializationInfo si = { 6, map, sizeof(vals), vals };
    return make_pipe(dev, mod, pl, &si, 1);
}

static VkPipeline make_q8_small_pipe(VkDevice dev, VkShaderModule mod, VkPipelineLayout pl,
    uint32_t bn, uint32_t mode, uint32_t sgm, uint32_t sgn)
{
    uint32_t vals[4] = { bn, mode, sgm, sgn };
    VkSpecializationMapEntry map[4];
    for (uint32_t i = 0; i < 4; i++) map[i] = (VkSpecializationMapEntry){ i, i * 4, 4 };
    VkSpecializationInfo si = { 4, map, sizeof(vals), vals };
    return make_pipe(dev, mod, pl, &si, 1);
}

static VkDeviceSize copy_tensor(FILE *f, uint64_t data_base, const GgufTensor *t, uint8_t *dst_base, VkDeviceSize *cur_off) {
    VkDeviceSize off = align_up(*cur_off, 256);
    if (fseek(f, (long)(data_base + t->rel_off), SEEK_SET) != 0) { perror("fseek"); exit(1); }
    if (fread(dst_base + off, 1, t->n_bytes, f) != t->n_bytes) { fprintf(stderr, "short read %s\n", t->name); exit(1); }
    *cur_off = off + t->n_bytes;
    return off;
}

static WtRef copy_wt(FILE *f, uint64_t data_base, const GgufTensor *t, uint8_t *dst_base, VkDeviceSize *cur_off) {
    WtRef r = {0};
    if (t->type == 1) {
        r.off = copy_tensor(f, data_base, t, dst_base, cur_off);
        r.qs_sz = t->n_bytes;
        return r;
    }
    if (t->type == 8) {
        size_t nb = t->n_elems / 32;
        uint8_t *raw = malloc(t->n_bytes);
        if (fseek(f, (long)(data_base + t->rel_off), SEEK_SET) != 0) { perror("fseek"); exit(1); }
        if (fread(raw, 1, t->n_bytes, f) != t->n_bytes) { fprintf(stderr, "short read %s\n", t->name); exit(1); }
        VkDeviceSize qs_off = align_up(*cur_off, 256);
        uint8_t *qs_dst = dst_base + qs_off;
        VkDeviceSize ds_off = align_up(qs_off + t->n_elems, 256);
        uint16_t *ds_dst = (uint16_t *)(dst_base + ds_off);
        for (size_t b = 0; b < nb; b++) {
            memcpy(&ds_dst[b], raw + b * 34, 2);
            memcpy(qs_dst + b * 32, raw + b * 34 + 2, 32);
        }
        free(raw);
        r.off = qs_off;
        r.qs_sz = t->n_elems;
        r.ds_off = ds_off;
        r.ds_sz = nb * 2;
        *cur_off = ds_off + r.ds_sz;
        return r;
    }
    fprintf(stderr, "unsupported wt type %u for %s\n", t->type, t->name);
    exit(1);
}

static void load_mmproj_weights(VisionVK *v, const char *gguf_path) {
    FILE *f = fopen(gguf_path, "rb");
    if (!f) { perror(gguf_path); exit(1); }
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fprintf(stderr, "bad GGUF\n"); exit(1); }
    (void)rd_u32(f);
    uint64_t nt = rd_u64(f);
    uint64_t nkv = rd_u64(f);
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = rd_u64(f);
        fseek(f, (long)kl, SEEK_CUR);
        uint32_t kt = rd_u32(f);
        skip_gguf_val(f, kt);
    }
    GgufTensor *ts = calloc(nt, sizeof(GgufTensor));
    size_t total_bytes = 0;
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nl = rd_u64(f);
        if (fread(ts[i].name, 1, nl, f) != nl) exit(2);
        ts[i].name[nl] = 0;
        ts[i].n_dims = rd_u32(f);
        ts[i].n_elems = 1;
        for (uint32_t d = 0; d < ts[i].n_dims; d++) { ts[i].dims[d] = rd_u64(f); ts[i].n_elems *= ts[i].dims[d]; }
        ts[i].type = rd_u32(f);
        ts[i].rel_off = rd_u64(f);
        size_t nb = 0;
        if (ts[i].type == 0) { nb = ts[i].n_elems * 4; total_bytes += align_up(nb, 256); }
        else if (ts[i].type == 1) { nb = ts[i].n_elems * 2; total_bytes += align_up(nb, 256); }
        else if (ts[i].type == 8) {
            if ((ts[i].n_elems % 32) != 0) { fprintf(stderr, "q8_0 elems not mult 32: %s\n", ts[i].name); exit(1); }
            size_t nblk = ts[i].n_elems / 32;
            nb = nblk * 34;
            v->is_q8 = 1;
            total_bytes += align_up(ts[i].n_elems, 256) + align_up(nblk * 2, 256);
        } else { fprintf(stderr, "unsupported tensor type %u for %s\n", ts[i].type, ts[i].name); exit(1); }
        ts[i].n_bytes = nb;
    }
    uint64_t data_base = align_up((size_t)ftell(f), 32);

    // Stage into temporary host buffer? On UMA, upload straight to DEVICE_LOCAL|HOST_VIS|COH or copy to DEVICE_LOCAL_ONLY (mt=0 = +7% BW!)
    VkDeviceSize alloc_sz = total_bytes + 4096;
    GpuBuf staging = create_buf(v->phys, v->dev, alloc_sz,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    uint8_t *dst = (uint8_t *)staging.mapped;
    VkDeviceSize cur_off = 0;

    int ip0 = find_tensor(ts, (uint32_t)nt, "v.patch_embd.weight");
    int ip1 = find_tensor(ts, (uint32_t)nt, "v.patch_embd.weight.1");
    {
        size_t ne = ts[ip0].n_elems;
        uint16_t *p0 = malloc(ne * 2), *p1 = malloc(ne * 2);
        fseek(f, (long)(data_base + ts[ip0].rel_off), SEEK_SET);
        if (fread(p0, 2, ne, f) != ne) exit(2);
        fseek(f, (long)(data_base + ts[ip1].rel_off), SEEK_SET);
        if (fread(p1, 2, ne, f) != ne) exit(2);
        VkDeviceSize off = align_up(cur_off, 256);
        uint16_t *po = (uint16_t *)(dst + off);
        for (size_t i = 0; i < ne; i++) po[i] = f32_to_f16(f16_to_f32(p0[i]) + f16_to_f32(p1[i]));
        v->w_patch = off;
        cur_off = off + ne * 2;
        free(p0); free(p1);
    }

    v->w_emb_norm   = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, "v.embedding_norm.weight")], dst, &cur_off);
    v->mm_in_norm_w = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, "mm.input_norm.weight")], dst, &cur_off);
    v->mm_in_norm_b = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, "mm.input_norm.bias")], dst, &cur_off);
    v->mm0_w        = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, "mm.0.weight")], dst, &cur_off);
    v->mm0_b        = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, "mm.0.bias")], dst, &cur_off);
    v->mm2_w        = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, "mm.2.weight")], dst, &cur_off);
    v->mm2_b        = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, "mm.2.bias")], dst, &cur_off);

    char nm[128];
    for (int il = 0; il < 14; il++) {
        LayerOff *L = &v->layers[il];
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.weight", il); L->ln1_w = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.weight", il); L->ln2_w = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_gate.weight", il); L->ffn_gate = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", il);   L->ffn_up   = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", il); L->ffn_down = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
        snprintf(nm, sizeof(nm), "v.blk.%d.conv2d_in_proj.weight", il);
        int ci = find_tensor(ts, (uint32_t)nt, nm);
        if (ci >= 0) {
            L->is_conv = 1;
            L->conv_in = copy_wt(f, data_base, &ts[ci], dst, &cur_off);
            snprintf(nm, sizeof(nm), "v.blk.%d.conv2d_spatial.weight", il);  L->conv_dw  = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
            snprintf(nm, sizeof(nm), "v.blk.%d.conv2d_out_proj.weight", il); L->conv_out = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
        } else {
            L->is_conv = 0;
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_q.weight", il);      L->attn_q = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_k.weight", il);      L->attn_k = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_v.weight", il);      L->attn_v = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", il);    L->attn_o = copy_wt(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_q_norm.weight", il); L->q_norm = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_k_norm.weight", il); L->k_norm = copy_tensor(f, data_base, &ts[find_tensor(ts, (uint32_t)nt, nm)], dst, &cur_off);
        }
    }
    free(ts);
    fclose(f);

    // Copy into pure DEVICE_LOCAL memory (mt=0 -> +7.2% raw DRAM BW: 240.0 GB/s vs 223.8 GB/s!)
    v->weights = create_buf(v->phys, v->dev, alloc_sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);

    VkCommandBuffer tcmd;
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = v->cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    CHECK_VK(vkAllocateCommandBuffers(v->dev, &cbai, &tcmd));
    CHECK_VK(vkBeginCommandBuffer(tcmd, &(VkCommandBufferBeginInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }));
    VkBufferCopy cp = { 0, 0, cur_off };
    vkCmdCopyBuffer(tcmd, staging.buf, v->weights.buf, 1, &cp);
    CHECK_VK(vkEndCommandBuffer(tcmd));
    CHECK_VK(vkResetFences(v->dev, 1, &v->fence));
    CHECK_VK(vkQueueSubmit(v->queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tcmd }, v->fence));
    CHECK_VK(vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX));
    vkFreeCommandBuffers(v->dev, v->cpool, 1, &tcmd);
    destroy_buf(v->dev, &staging);
}

static void init_common(VisionVK *v, const char *gguf_path, const char *shader_dir, uint32_t max_tokens_merged) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(v->phys, &props);
    v->ts_period_ns = props.limits.timestampPeriod;

    v->max_m = max_tokens_merged;
    v->max_m_pad = align_up(max_tokens_merged, 128);
    v->max_pos = max_tokens_merged * 4;
    v->max_pos_pad = align_up(v->max_pos, 128);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = v->qf,
    };
    CHECK_VK(vkCreateCommandPool(v->dev, &cpci, NULL, &v->cpool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = v->cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    CHECK_VK(vkAllocateCommandBuffers(v->dev, &cbai, &v->cmd));
    CHECK_VK(vkCreateFence(v->dev, &(VkFenceCreateInfo){ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &v->fence));
    CHECK_VK(vkCreateQueryPool(v->dev, &(VkQueryPoolCreateInfo){ .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 }, NULL, &v->qpool));

    load_mmproj_weights(v, gguf_path);

    VkMemoryPropertyFlags uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    size_t img_bytes = (size_t)v->max_pos * 256 * 3 * 4;
    if (img_bytes < 1024u * 1024u * 3u * 4u) img_bytes = 1024u * 1024u * 3u * 4u;
    v->buf_img   = create_buf(v->phys, v->dev, img_bytes, su, uma, 1);
    v->buf_x     = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 1024 * 2, su, dl, 0);
    v->buf_x2    = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 1024 * 2, su, dl, 0);
    v->buf_n     = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 1024 * 2, su, dl, 0);
    v->buf_proj  = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 3072 * 2, su, dl, 0);
    v->buf_q     = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 1024 * 2, su, dl, 0);
    v->buf_k     = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 512  * 2, su, dl, 0);
    v->buf_v     = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 512  * 2, su, dl, 0);
    v->buf_attn  = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 1024 * 2, su, dl, 0);
    v->buf_gate  = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 2560 * 2, su, dl, 0);
    v->buf_up    = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_pos_pad * 2560 * 2, su, dl, 0);
    v->buf_merge = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_m_pad   * 4096 * 2, su, dl, 0);
    v->buf_mm0   = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_m_pad   * 4096 * 2, su, dl, 0);
    v->buf_out   = create_buf(v->phys, v->dev, (VkDeviceSize)v->max_m_pad   * 2048 * 4, su, uma, 1);
    v->buf_dummy = create_buf(v->phys, v->dev, 4096, su, uma, 1);
    memset(v->buf_dummy.mapped, 0, 4096);

    v->scratch_bytes = img_bytes + v->buf_x.size + v->buf_x2.size + v->buf_n.size + v->buf_proj.size +
        v->buf_q.size + v->buf_k.size + v->buf_v.size + v->buf_attn.size + v->buf_gate.size +
        v->buf_up.size + v->buf_merge.size + v->buf_mm0.size + v->buf_out.size + v->buf_dummy.size;

    v->sm_patch  = load_spv(v->dev, shader_dir, "patch_embd_vec.spv");
    v->sm_rms    = load_spv(v->dev, shader_dir, "rmsnorm.spv");
    v->sm_fast   = load_spv(v->dev, shader_dir, "gemm_fast.spv");
    v->sm_dir    = load_spv(v->dev, shader_dir, "gemm_direct.spv");
    v->sm_small  = load_spv(v->dev, shader_dir, "gemm_small_m32.spv");
    v->sm_conv   = load_spv(v->dev, shader_dir, "conv_dw3x3_mul.spv");
    v->sm_swiglu   = load_spv(v->dev, shader_dir, "swiglu_mul.spv");
    v->sm_swiglu_f = load_spv(v->dev, shader_dir, "swiglu_dir64.spv");
    v->sm_rope     = load_spv(v->dev, shader_dir, "qk_norm_rope.spv");
    v->sm_attn     = load_spv(v->dev, shader_dir, "flash_attn_coop.spv");
    v->sm_attn_v2  = load_spv(v->dev, shader_dir, "flash_attn_coop_v2.spv");
    v->sm_lnm      = load_spv(v->dev, shader_dir, "ln_merge.spv");
    v->sm_q8_fast  = load_spv(v->dev, shader_dir, "gemm_q8_fast.spv");
    v->sm_q8_small = load_spv(v->dev, shader_dir, "gemm_q8_small.spv");
    v->sm_q8_f3    = load_spv(v->dev, shader_dir, "gemm_q8_direct.spv");

    v->dsl_patch  = make_dsl(v->dev, 3);
    v->dsl_rms    = make_dsl(v->dev, 3);
    v->dsl_gemm   = make_dsl(v->dev, 6);
    v->dsl_q8     = make_dsl(v->dev, 7);
    v->dsl_small  = make_dsl(v->dev, 5);
    v->dsl_conv   = make_dsl(v->dev, 3);
    v->dsl_swiglu   = make_dsl(v->dev, 3);
    v->dsl_swiglu_f = make_dsl(v->dev, 4);
    v->dsl_rope     = make_dsl(v->dev, 4);
    v->dsl_attn   = make_dsl(v->dev, 4);
    v->dsl_lnm    = make_dsl(v->dev, 4);

    v->pl_patch  = make_pl(v->dev, v->dsl_patch,  24);
    v->pl_rms    = make_pl(v->dev, v->dsl_rms,    12);
    v->pl_gemm   = make_pl(v->dev, v->dsl_gemm,   16);
    v->pl_q8     = make_pl(v->dev, v->dsl_q8,     16);
    v->pl_small  = make_pl(v->dev, v->dsl_small,  16);
    v->pl_conv   = make_pl(v->dev, v->dsl_conv,    8);
    v->pl_swiglu   = make_pl(v->dev, v->dsl_swiglu,   4);
    v->pl_swiglu_f = make_pl(v->dev, v->dsl_swiglu_f, 16);
    v->pl_rope     = make_pl(v->dev, v->dsl_rope,    16);
    v->pl_attn   = make_pl(v->dev, v->dsl_attn,    8);
    v->pl_lnm    = make_pl(v->dev, v->dsl_lnm,    12);

    v->p_patch  = make_pipe(v->dev, v->sm_patch,  v->pl_patch,  NULL, 1);
    v->p_rms    = make_pipe(v->dev, v->sm_rms,    v->pl_rms,    NULL, 0);
    v->p_conv   = make_pipe(v->dev, v->sm_conv,   v->pl_conv,   NULL, 0);
    v->p_swiglu   = make_pipe(v->dev, v->sm_swiglu,   v->pl_swiglu,   NULL, 0);
    v->p_swiglu_f = make_pipe(v->dev, v->sm_swiglu_f, v->pl_swiglu_f, NULL, 1);
    v->p_rope     = make_pipe(v->dev, v->sm_rope,     v->pl_rope,     NULL, 1);
    v->p_attn    = make_pipe(v->dev, v->sm_attn,    v->pl_attn, NULL, 1);
    v->p_attn_v2 = make_pipe(v->dev, v->sm_attn_v2, v->pl_attn, NULL, 1);
    v->p_lnm    = make_pipe(v->dev, v->sm_lnm,    v->pl_lnm,    NULL, 0);

    // Shape-tuned GEMM pipelines
    v->p_dir64_plain      = make_dir_pipe(v->dev, v->sm_dir, v->pl_gemm, 2, 2, 2, 2, 0, 128, 2);
    v->p_dir64_res        = make_dir_pipe(v->dev, v->sm_dir, v->pl_gemm, 2, 2, 2, 2, 1, 128, 2);
    v->p_fast128x32_plain = make_fast_pipe(v->dev, v->sm_fast, v->pl_gemm, 128, 32, 64, 8, 1, 0, 256);
    v->p_fast128x64_plain = make_fast_pipe(v->dev, v->sm_fast, v->pl_gemm, 128, 64, 64, 4, 2, 0, 256);
    v->p_fast128x64_res   = make_fast_pipe(v->dev, v->sm_fast, v->pl_gemm, 128, 64, 64, 4, 2, 1, 256);
    v->p_fast128x64_gelu  = make_fast_pipe(v->dev, v->sm_fast, v->pl_gemm, 128, 64, 64, 4, 2, 2, 256);
    v->p_fast128x64_f32b  = make_fast_pipe(v->dev, v->sm_fast, v->pl_gemm, 128, 64, 64, 4, 2, 3, 256);
    v->p_fast64_gelu      = make_fast_pipe(v->dev, v->sm_fast, v->pl_gemm, 64,  64, 64, 2, 2, 2, 128);
    v->p_fast64_f32b      = make_fast_pipe(v->dev, v->sm_fast, v->pl_gemm, 64,  64, 64, 2, 2, 3, 128);
    v->p_small_gelu       = make_small_m_pipe(v->dev, v->sm_small, v->pl_small, 2);
    v->p_small_f32b       = make_small_m_pipe(v->dev, v->sm_small, v->pl_small, 3);

    // Split Q8_0 GEMM pipelines
    v->p_q8_128x32_plain = make_fast_pipe(v->dev, v->sm_q8_fast, v->pl_q8, 128, 32, 64, 8, 1, 0, 256);
    v->p_q8_128x32_res   = make_fast_pipe(v->dev, v->sm_q8_fast, v->pl_q8, 128, 32, 64, 8, 1, 1, 256);
    v->p_q8_128x64_plain = make_fast_pipe(v->dev, v->sm_q8_fast, v->pl_q8, 128, 64, 64, 4, 2, 0, 256);
    v->p_q8_128x64_res   = make_fast_pipe(v->dev, v->sm_q8_fast, v->pl_q8, 128, 64, 64, 4, 2, 1, 256);
    v->p_q8_128x64_gelu  = make_fast_pipe(v->dev, v->sm_q8_fast, v->pl_q8, 128, 64, 64, 4, 2, 2, 256);
    v->p_q8_128x64_f32b  = make_fast_pipe(v->dev, v->sm_q8_fast, v->pl_q8, 128, 64, 64, 4, 2, 3, 256);
    v->p_q8_64x64_gelu   = make_fast_pipe(v->dev, v->sm_q8_fast, v->pl_q8,  64, 64, 64, 2, 2, 2, 128);
    v->p_q8_64x64_f32b   = make_fast_pipe(v->dev, v->sm_q8_fast, v->pl_q8,  64, 64, 64, 2, 2, 3, 128);
    v->p_q8_s32_gelu     = make_q8_small_pipe(v->dev, v->sm_q8_small, v->pl_q8, 32, 2, 2, 2);
    v->p_q8_s32_f32b     = make_q8_small_pipe(v->dev, v->sm_q8_small, v->pl_q8, 32, 3, 2, 2);
    v->p_q8_s64_gelu     = make_q8_small_pipe(v->dev, v->sm_q8_small, v->pl_q8, 64, 2, 2, 2);
    v->p_q8_s64_f32b     = make_q8_small_pipe(v->dev, v->sm_q8_small, v->pl_q8, 64, 3, 2, 2);
    v->p_q8_f3_128x64_p  = make_q8_f3_pipe(v->dev, v->sm_q8_f3, v->pl_q8, 2, 1, 2, 1, 0, 64);  // 64x16 best for M=32
    v->p_q8_f3_128x64_r  = make_q8_f3_pipe(v->dev, v->sm_q8_f3, v->pl_q8, 2, 1, 2, 1, 1, 64);
    v->p_q8_f3_128x32_p  = make_q8_f3_pipe(v->dev, v->sm_q8_f3, v->pl_q8, 2, 1, 2, 2, 0, 128); // 64x32 best for M=208
    v->p_q8_f3_128x32_r  = make_q8_f3_pipe(v->dev, v->sm_q8_f3, v->pl_q8, 2, 1, 2, 2, 1, 128);
    v->p_q8_f3_128x16_p  = make_q8_f3_pipe(v->dev, v->sm_q8_f3, v->pl_q8, 2, 2, 1, 2, 0, 64);
    v->p_q8_f3_32x64_g   = make_q8_f3_pipe(v->dev, v->sm_q8_f3, v->pl_q8, 2, 1, 1, 4, 2, 128);
    v->p_q8_f3_32x64_b   = make_q8_f3_pipe(v->dev, v->sm_q8_f3, v->pl_q8, 2, 1, 1, 4, 3, 128);

    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2048 };
    CHECK_VK(vkCreateDescriptorPool(v->dev, &(VkDescriptorPoolCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 512, .poolSizeCount = 1, .pPoolSizes = &ps
    }, NULL, &v->dpool));
}

VisionVK *vision_vk_create_attached(
    VkInstance inst, VkPhysicalDevice phys, VkDevice dev, VkQueue queue, uint32_t queue_family,
    const char *gguf_path, const char *shader_dir, uint32_t max_tokens_merged)
{
    VisionVK *v = calloc(1, sizeof(VisionVK));
    v->owns_vk = 0;
    v->inst = inst; v->phys = phys; v->dev = dev; v->queue = queue; v->qf = queue_family;
    init_common(v, gguf_path, shader_dir, max_tokens_merged);
    return v;
}

VisionVK *vision_vk_create_standalone(const char *gguf_path, const char *shader_dir, uint32_t max_tokens_merged) {
    VisionVK *v = calloc(1, sizeof(VisionVK));
    v->owns_vk = 1;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    CHECK_VK(vkCreateInstance(&(VkInstanceCreateInfo){ .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app }, NULL, &v->inst));
    uint32_t nd = 0;
    CHECK_VK(vkEnumeratePhysicalDevices(v->inst, &nd, NULL));
    VkPhysicalDevice *devs = calloc(nd, sizeof(*devs));
    CHECK_VK(vkEnumeratePhysicalDevices(v->inst, &nd, devs));
    v->phys = devs[0];
    free(devs);
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &nqf, NULL);
    VkQueueFamilyProperties *qfs = calloc(nqf, sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &nqf, qfs);
    for (uint32_t i = 0; i < nqf; i++) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { v->qf = i; break; }
    free(qfs);
    float prio = 1.0f;
    const char *exts[] = {
        "VK_KHR_cooperative_matrix", "VK_KHR_shader_float16_int8",
        "VK_KHR_16bit_storage", "VK_EXT_subgroup_size_control",
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE };
    VkPhysicalDeviceSubgroupSizeControlFeatures sgf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, .pNext = &cmf, .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE };
    VkPhysicalDeviceShaderFloat16Int8Features f16f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, .pNext = &sgf, .shaderFloat16 = VK_TRUE };
    VkPhysicalDevice16BitStorageFeatures s16f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &f16f, .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceFeatures2 feat2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s16f };
    CHECK_VK(vkCreateDevice(v->phys, &(VkDeviceCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &feat2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){ .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = v->qf, .queueCount = 1, .pQueuePriorities = &prio },
        .enabledExtensionCount = 4, .ppEnabledExtensionNames = exts,
    }, NULL, &v->dev));
    vkGetDeviceQueue(v->dev, v->qf, 0, &v->queue);
    init_common(v, gguf_path, shader_dir, max_tokens_merged);
    return v;
}

static VkDescriptorSet alloc_update_ds(VisionVK *v, VkDescriptorSetLayout dsl, uint32_t n, const VkDescriptorBufferInfo *bis) {
    VkDescriptorSet ds;
    CHECK_VK(vkAllocateDescriptorSets(v->dev, &(VkDescriptorSetAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = v->dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl
    }, &ds));
    VkWriteDescriptorSet w[8];
    for (uint32_t i = 0; i < n; i++) {
        w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bis[i],
        };
    }
    vkUpdateDescriptorSets(v->dev, n, w, 0, NULL);
    return ds;
}

static void barrier_compute(VkCommandBuffer cmd) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, NULL, 0, NULL);
}

static void emit_gemm(VisionVK *v, VkCommandBuffer cmd,
    VkBuffer a, VkDeviceSize a_sz, WtRef wt,
    VkBuffer aux, VkDeviceSize aux_off, VkDeviceSize aux_sz,
    VkBuffer res, VkDeviceSize res_sz, VkBuffer c16, VkDeviceSize c16_sz, VkBuffer c32, VkDeviceSize c32_sz,
    uint32_t M, uint32_t N, uint32_t K, uint32_t mode)
{
    if (v->is_q8) {
        uint32_t bm, bn;
        VkPipeline pipe;
        if (M == 32u) {
            pipe = (mode == 2u) ? v->p_q8_f3_32x64_g : v->p_q8_f3_32x64_b;
            bm = 32u; bn = 64u;
        } else if (M == 64u) {
            pipe = (mode == 2u) ? v->p_q8_64x64_gelu : v->p_q8_64x64_f32b;
            bm = 64u; bn = 64u;
        } else if (M == 128u) {
            pipe = (mode == 0u) ? v->p_q8_f3_128x64_p : v->p_q8_f3_128x64_r;
            bm = 64u; bn = 16u;
        } else if (M > 128u && mode <= 1u) {
            pipe = (mode == 0u) ? v->p_q8_128x64_plain : v->p_q8_128x64_res;
            bm = 128u; bn = 64u;
        } else {
            pipe = (mode == 0u) ? v->p_q8_128x64_plain : (mode == 1u) ? v->p_q8_128x64_res :
                   (mode == 2u) ? v->p_q8_128x64_gelu  : v->p_q8_128x64_f32b;
            bm = 128u; bn = 64u;
        }
        VkDescriptorBufferInfo bis[7] = {
            { a, 0, a_sz }, { v->weights.buf, wt.off, wt.qs_sz }, { v->weights.buf, wt.ds_off, wt.ds_sz },
            { aux, aux_off, aux_sz }, { res, 0, res_sz }, { c16, 0, c16_sz }, { c32, 0, c32_sz },
        };
        VkDescriptorSet ds = alloc_update_ds(v, v->dsl_q8, 7, bis);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q8, 0, 1, &ds, 0, NULL);
        uint32_t pc[4] = { M, N, K, 0 };
        vkCmdPushConstants(cmd, v->pl_q8, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd, (N + bn - 1u) / bn, (M + bm - 1u) / bm, 1);
        return;
    }
    uint32_t bm, bn;
    VkPipeline pipe;
    if (M == 128u) {
        if (mode == 0u && N == 3072u) {
            pipe = v->p_fast128x32_plain; bm = 128u; bn = 32u;
        } else {
            pipe = (mode == 0u) ? v->p_dir64_plain : v->p_dir64_res;
            bm = 64u; bn = 64u;
        }
    } else if (M >= 128u) {
        pipe = (mode == 0u) ? v->p_fast128x64_plain : (mode == 1u) ? v->p_fast128x64_res :
               (mode == 2u) ? v->p_fast128x64_gelu  : v->p_fast128x64_f32b;
        bm = 128u; bn = 64u;
    } else {
        pipe = (mode == 2u) ? v->p_fast64_gelu : v->p_fast64_f32b;
        bm = 64u; bn = 64u;
    }
    VkDescriptorBufferInfo bis[6] = {
        { a, 0, a_sz }, { v->weights.buf, wt.off, wt.qs_sz }, { aux, aux_off, aux_sz },
        { res, 0, res_sz }, { c16, 0, c16_sz }, { c32, 0, c32_sz },
    };
    VkDescriptorSet ds = alloc_update_ds(v, v->dsl_gemm, 6, bis);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_gemm, 0, 1, &ds, 0, NULL);
    uint32_t pc[4] = { M, N, K, 0 };
    vkCmdPushConstants(cmd, v->pl_gemm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(cmd, (N + bn - 1u) / bn, (M + bm - 1u) / bm, 1);
}

static void emit_proj_m32(VisionVK *v, VkCommandBuffer cmd,
    VkBuffer a, VkDeviceSize a_sz, VkDeviceSize w_off, VkDeviceSize w_sz,
    VkDeviceSize b_off, VkDeviceSize b_sz, VkBuffer c16, VkDeviceSize c16_sz, VkBuffer c32, VkDeviceSize c32_sz,
    uint32_t M, uint32_t N, uint32_t K, uint32_t mode)
{
    VkDescriptorBufferInfo bis[5] = {
        { a, 0, a_sz }, { v->weights.buf, w_off, w_sz }, { v->weights.buf, b_off, b_sz },
        { c16, 0, c16_sz }, { c32, 0, c32_sz },
    };
    VkDescriptorSet ds = alloc_update_ds(v, v->dsl_small, 5, bis);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, (mode == 2u) ? v->p_small_gelu : v->p_small_f32b);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_small, 0, 1, &ds, 0, NULL);
    uint32_t pc[4] = { M, N, K, 0 };
    vkCmdPushConstants(cmd, v->pl_small, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(cmd, (N + 3u) / 4u, 1, 1);
}

static void emit_rms(VisionVK *v, VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, VkDeviceSize w_off, uint32_t N, uint32_t D) {
    VkDescriptorBufferInfo bis[3] = {
        { src, 0, (VkDeviceSize)N * D * 2 }, { v->weights.buf, w_off, (VkDeviceSize)D * 4 }, { dst, 0, (VkDeviceSize)N * D * 2 },
    };
    VkDescriptorSet ds = alloc_update_ds(v, v->dsl_rms, 3, bis);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_rms);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_rms, 0, 1, &ds, 0, NULL);
    struct { uint32_t N, D; float eps; } pc = { N, D, 1e-5f };
    vkCmdPushConstants(cmd, v->pl_rms, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, N, 1, 1);
}

int vision_vk_record(
    VisionVK *v, VkCommandBuffer cmd, VkBuffer ext_rgb, VkDeviceSize ext_rgb_size,
    uint32_t img_w, uint32_t img_h, float pix_scale, float pix_bias,
    VkQueryPool qpool, uint32_t q_start, uint32_t q_end)
{
    if ((img_w % 32) != 0 || (img_h % 32) != 0) return -1;
    uint32_t pw = img_w / 16u, ph = img_h / 16u, n_pos = pw * ph, M = n_pos / 4u;
    if (M > v->max_m) return -1;

    CHECK_VK(vkResetDescriptorPool(v->dev, v->dpool, 0));
    if (qpool != VK_NULL_HANDLE) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, q_start);

    VkBuffer in_rgb = (ext_rgb != VK_NULL_HANDLE) ? ext_rgb : v->buf_img.buf;
    VkDeviceSize in_rgb_sz = (ext_rgb != VK_NULL_HANDLE) ? ext_rgb_size : v->buf_img.size;
    VkBuffer dum = v->buf_dummy.buf;

    // 1. Vectorized patch_embd -> buf_x2
    {
        VkDescriptorBufferInfo bis[3] = {
            { in_rgb, 0, in_rgb_sz }, { v->weights.buf, v->w_patch, 1024u * 768u * 2u }, { v->buf_x2.buf, 0, v->buf_x2.size },
        };
        VkDescriptorSet ds = alloc_update_ds(v, v->dsl_patch, 3, bis);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_patch);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_patch, 0, 1, &ds, 0, NULL);
        struct { uint32_t w, h, pw, ph; float sc, bi; } pc = { img_w, img_h, pw, ph, pix_scale, pix_bias };
        vkCmdPushConstants(cmd, v->pl_patch, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1024u / 32u, n_pos, 1);
    }
    barrier_compute(cmd);

    emit_rms(v, cmd, v->buf_x2.buf, v->buf_x.buf, v->w_emb_norm, n_pos, 1024u);
    barrier_compute(cmd);

    VkBuffer cur_x = v->buf_x.buf, nxt_x = v->buf_x2.buf;
    for (int il = 0; il < 14; il++) {
        const LayerOff *L = &v->layers[il];
        emit_rms(v, cmd, cur_x, v->buf_n.buf, L->ln1_w, n_pos, 1024u);
        barrier_compute(cmd);

        if (L->is_conv) {
            emit_gemm(v, cmd, v->buf_n.buf, v->buf_n.size, L->conv_in,
                dum, 0, 4096, dum, 4096, v->buf_proj.buf, v->buf_proj.size, dum, 4096, n_pos, 3072u, 1024u, 0u);
            barrier_compute(cmd);
            {
                VkDescriptorBufferInfo bis[3] = {
                    { v->buf_proj.buf, 0, v->buf_proj.size }, { v->weights.buf, L->conv_dw, 1024u * 9u * 4u }, { v->buf_q.buf, 0, v->buf_q.size },
                };
                VkDescriptorSet ds = alloc_update_ds(v, v->dsl_conv, 3, bis);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_conv);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_conv, 0, 1, &ds, 0, NULL);
                uint32_t pc[2] = { pw, ph };
                vkCmdPushConstants(cmd, v->pl_conv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatch(cmd, 1024u / 128u, n_pos, 1);
            }
            barrier_compute(cmd);
            emit_gemm(v, cmd, v->buf_q.buf, v->buf_q.size, L->conv_out,
                dum, 0, 4096, cur_x, v->buf_x.size, nxt_x, v->buf_x.size, dum, 4096, n_pos, 1024u, 1024u, 1u);
            barrier_compute(cmd);
        } else {
            emit_gemm(v, cmd, v->buf_n.buf, v->buf_n.size, L->attn_q,
                dum, 0, 4096, dum, 4096, v->buf_q.buf, v->buf_q.size, dum, 4096, n_pos, 1024u, 1024u, 0u);
            emit_gemm(v, cmd, v->buf_n.buf, v->buf_n.size, L->attn_k,
                dum, 0, 4096, dum, 4096, v->buf_k.buf, v->buf_k.size, dum, 4096, n_pos, 512u, 1024u, 0u);
            emit_gemm(v, cmd, v->buf_n.buf, v->buf_n.size, L->attn_v,
                dum, 0, 4096, dum, 4096, v->buf_v.buf, v->buf_v.size, dum, 4096, n_pos, 512u, 1024u, 0u);
            barrier_compute(cmd);
            {
                VkDescriptorBufferInfo bis[4] = {
                    { v->buf_q.buf, 0, v->buf_q.size }, { v->buf_k.buf, 0, v->buf_k.size },
                    { v->weights.buf, L->q_norm, 64u * 4u }, { v->weights.buf, L->k_norm, 64u * 4u },
                };
                VkDescriptorSet ds = alloc_update_ds(v, v->dsl_rope, 4, bis);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_rope);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_rope, 0, 1, &ds, 0, NULL);
                struct { uint32_t pw, ph; float eps, theta; } pc = { pw, ph, 1e-5f, 1000000.0f };
                vkCmdPushConstants(cmd, v->pl_rope, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, 24u, n_pos, 1);
            }
            barrier_compute(cmd);
            {
                VkDescriptorBufferInfo bis[4] = {
                    { v->buf_q.buf, 0, v->buf_q.size }, { v->buf_k.buf, 0, v->buf_k.size },
                    { v->buf_v.buf, 0, v->buf_v.size }, { v->buf_attn.buf, 0, v->buf_attn.size },
                };
                VkDescriptorSet ds = alloc_update_ds(v, v->dsl_attn, 4, bis);
                if ((n_pos & 63u) == 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_attn_v2);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_attn, 0, 1, &ds, 0, NULL);
                    struct { uint32_t n_pos; float scale; } pc = { n_pos, 0.125f };
                    vkCmdPushConstants(cmd, v->pl_attn, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, 16u, n_pos / 64u, 1);
                } else {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_attn);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_attn, 0, 1, &ds, 0, NULL);
                    struct { uint32_t n_pos; float scale; } pc = { n_pos, 0.125f };
                    vkCmdPushConstants(cmd, v->pl_attn, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, 16u, n_pos / 16u, 1);
                }
            }
            barrier_compute(cmd);
            emit_gemm(v, cmd, v->buf_attn.buf, v->buf_attn.size, L->attn_o,
                dum, 0, 4096, cur_x, v->buf_x.size, nxt_x, v->buf_x.size, dum, 4096, n_pos, 1024u, 1024u, 1u);
            barrier_compute(cmd);
        }
        { VkBuffer t = cur_x; cur_x = nxt_x; nxt_x = t; }

        emit_rms(v, cmd, cur_x, v->buf_n.buf, L->ln2_w, n_pos, 1024u);
        barrier_compute(cmd);
        // Fused ffn_gate + ffn_up + SwiGLU -> buf_gate
        if (0 && (n_pos == 128u || n_pos == 256u || n_pos == 832u)) {
            VkDescriptorBufferInfo bis[4] = {
                { v->buf_n.buf, 0, v->buf_n.size },
                { v->weights.buf, L->ffn_gate.off, 2560u*1024u*2u },
                { v->weights.buf, L->ffn_up.off, 2560u*1024u*2u },
                { v->buf_gate.buf, 0, v->buf_gate.size },
            };
            VkDescriptorSet ds = alloc_update_ds(v, v->dsl_swiglu_f, 4, bis);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_swiglu_f);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_swiglu_f, 0, 1, &ds, 0, NULL);
            uint32_t pc[4] = { n_pos, 2560u, 1024u, 0 };
            vkCmdPushConstants(cmd, v->pl_swiglu_f, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            vkCmdDispatch(cmd, 2560u / 64u, (n_pos + 63u) / 64u, 1);
            barrier_compute(cmd);
        } else {
            emit_gemm(v, cmd, v->buf_n.buf, v->buf_n.size, L->ffn_gate,
                dum, 0, 4096, dum, 4096, v->buf_gate.buf, v->buf_gate.size, dum, 4096, n_pos, 2560u, 1024u, 0u);
            emit_gemm(v, cmd, v->buf_n.buf, v->buf_n.size, L->ffn_up,
                dum, 0, 4096, dum, 4096, v->buf_up.buf, v->buf_up.size, dum, 4096, n_pos, 2560u, 1024u, 0u);
            barrier_compute(cmd);
            {
                uint32_t cnt = n_pos * 2560u;
                VkDescriptorBufferInfo bis[3] = {
                    { v->buf_gate.buf, 0, v->buf_gate.size }, { v->buf_up.buf, 0, v->buf_up.size }, { v->buf_gate.buf, 0, v->buf_gate.size },
                };
                VkDescriptorSet ds = alloc_update_ds(v, v->dsl_swiglu, 3, bis);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_swiglu);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_swiglu, 0, 1, &ds, 0, NULL);
                vkCmdPushConstants(cmd, v->pl_swiglu, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &cnt);
                vkCmdDispatch(cmd, (cnt + 255u) / 256u, 1, 1);
            }
            barrier_compute(cmd);
        }
        emit_gemm(v, cmd, v->buf_gate.buf, v->buf_gate.size, L->ffn_down,
            dum, 0, 4096, cur_x, v->buf_x.size, nxt_x, v->buf_x.size, dum, 4096, n_pos, 1024u, 2560u, 1u);
        barrier_compute(cmd);
        { VkBuffer t = cur_x; cur_x = nxt_x; nxt_x = t; }
    }

    // Projector: ln_merge + mm.0 + mm.2
    {
        VkDescriptorBufferInfo bis[4] = {
            { cur_x, 0, v->buf_x.size }, { v->weights.buf, v->mm_in_norm_w, 1024u * 4u },
            { v->weights.buf, v->mm_in_norm_b, 1024u * 4u }, { v->buf_merge.buf, 0, v->buf_merge.size },
        };
        VkDescriptorSet ds = alloc_update_ds(v, v->dsl_lnm, 4, bis);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->p_lnm);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_lnm, 0, 1, &ds, 0, NULL);
        struct { uint32_t pw, ph; float eps; } pc = { pw, ph, 1e-6f };
        vkCmdPushConstants(cmd, v->pl_lnm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, pw / 2u, ph / 2u, 1);
    }
    barrier_compute(cmd);

    if (0 && !v->is_q8 && M == 32u) {
        emit_proj_m32(v, cmd, v->buf_merge.buf, v->buf_merge.size, v->mm0_w.off, 4096u*4096u*2u,
            v->mm0_b, 4096u*4u, v->buf_mm0.buf, v->buf_mm0.size, dum, 4096, M, 4096u, 4096u, 2u);
        barrier_compute(cmd);
        emit_proj_m32(v, cmd, v->buf_mm0.buf, v->buf_mm0.size, v->mm2_w.off, 2048u*4096u*2u,
            v->mm2_b, 2048u*4u, dum, 4096, v->buf_out.buf, v->buf_out.size, M, 2048u, 4096u, 3u);
    } else {
        emit_gemm(v, cmd, v->buf_merge.buf, v->buf_merge.size, v->mm0_w,
            v->weights.buf, v->mm0_b, 4096u*4u, dum, 4096, v->buf_mm0.buf, v->buf_mm0.size, dum, 4096, M, 4096u, 4096u, 2u);
        barrier_compute(cmd);
        emit_gemm(v, cmd, v->buf_mm0.buf, v->buf_mm0.size, v->mm2_w,
            v->weights.buf, v->mm2_b, 2048u*4u, dum, 4096, dum, 4096, v->buf_out.buf, v->buf_out.size, M, 2048u, 4096u, 3u);
    }
    if (qpool != VK_NULL_HANDLE) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, q_end);
    return 0;
}

void vision_vk_upload_rgb(VisionVK *v, const float *chw_rgb, uint32_t img_w, uint32_t img_h) {
    memcpy(v->buf_img.mapped, chw_rgb, (size_t)img_w * img_h * 3 * sizeof(float));
}

int vision_vk_encode(
    VisionVK *v, VkBuffer ext_rgb, VkDeviceSize ext_rgb_size,
    uint32_t img_w, uint32_t img_h, float pix_scale, float pix_bias, VisionTiming *timing_out)
{
    if (!v->cached_valid || v->cached_w != img_w || v->cached_h != img_h ||
        v->cached_ext_rgb != ext_rgb || v->cached_scale != pix_scale || v->cached_bias != pix_bias)
    {
        CHECK_VK(vkResetCommandBuffer(v->cmd, 0));
        CHECK_VK(vkBeginCommandBuffer(v->cmd, &(VkCommandBufferBeginInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }));
        vkCmdResetQueryPool(v->cmd, v->qpool, 0, 2);
        if (vision_vk_record(v, v->cmd, ext_rgb, ext_rgb_size, img_w, img_h, pix_scale, pix_bias, v->qpool, 0, 1) != 0) return -1;
        VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
        vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        CHECK_VK(vkEndCommandBuffer(v->cmd));
        v->cached_valid = 1; v->cached_w = img_w; v->cached_h = img_h; v->cached_ext_rgb = ext_rgb; v->cached_scale = pix_scale; v->cached_bias = pix_bias;
    }
    double t0 = now_ms();
    CHECK_VK(vkResetFences(v->dev, 1, &v->fence));
    CHECK_VK(vkQueueSubmit(v->queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->cmd }, v->fence));
    CHECK_VK(vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX));
    double t1 = now_ms();
    if (timing_out) {
        timing_out->wall_ms = t1 - t0;
        uint64_t ts[2] = {0, 0};
        CHECK_VK(vkGetQueryPoolResults(v->dev, v->qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        timing_out->gpu_ms = (double)(ts[1] - ts[0]) * v->ts_period_ns * 1e-6;
    }
    return 0;
}

const float *vision_vk_output_ptr(const VisionVK *v) { return (const float *)v->buf_out.mapped; }
VkBuffer vision_vk_output_buf(const VisionVK *v) { return v->buf_out.buf; }
size_t vision_vk_weight_bytes(const VisionVK *v) { return v->weights.size; }
size_t vision_vk_scratch_bytes(const VisionVK *v) { return v->scratch_bytes; }

void vision_vk_destroy(VisionVK *v) {
    if (!v) return;
    vkDeviceWaitIdle(v->dev);
    vkDestroyDescriptorPool(v->dev, v->dpool, NULL);
    vkDestroyQueryPool(v->dev, v->qpool, NULL);
    vkDestroyFence(v->dev, v->fence, NULL);
    vkDestroyCommandPool(v->dev, v->cpool, NULL);
    VkPipeline ps[] = { v->p_patch, v->p_rms, v->p_conv, v->p_swiglu, v->p_swiglu_f, v->p_rope, v->p_attn, v->p_attn_v2, v->p_lnm,
        v->p_dir64_plain, v->p_dir64_res, v->p_fast128x32_plain,
        v->p_fast128x64_plain, v->p_fast128x64_res, v->p_fast128x64_gelu, v->p_fast128x64_f32b,
        v->p_fast64_gelu, v->p_fast64_f32b, v->p_small_gelu, v->p_small_f32b,
        v->p_q8_128x32_plain, v->p_q8_128x32_res,
        v->p_q8_128x64_plain, v->p_q8_128x64_res, v->p_q8_128x64_gelu, v->p_q8_128x64_f32b,
        v->p_q8_64x64_gelu, v->p_q8_64x64_f32b,
        v->p_q8_s32_gelu, v->p_q8_s32_f32b, v->p_q8_s64_gelu, v->p_q8_s64_f32b,
        v->p_q8_f3_128x64_p, v->p_q8_f3_128x64_r, v->p_q8_f3_128x32_p, v->p_q8_f3_128x32_r, v->p_q8_f3_128x16_p, v->p_q8_f3_32x64_g, v->p_q8_f3_32x64_b };
    for (size_t i = 0; i < sizeof(ps)/sizeof(ps[0]); i++) vkDestroyPipeline(v->dev, ps[i], NULL);
    VkPipelineLayout pls[] = { v->pl_patch, v->pl_rms, v->pl_gemm, v->pl_q8, v->pl_small, v->pl_conv, v->pl_swiglu, v->pl_swiglu_f, v->pl_rope, v->pl_attn, v->pl_lnm };
    for (size_t i = 0; i < sizeof(pls)/sizeof(pls[0]); i++) vkDestroyPipelineLayout(v->dev, pls[i], NULL);
    VkDescriptorSetLayout dsls[] = { v->dsl_patch, v->dsl_rms, v->dsl_gemm, v->dsl_q8, v->dsl_small, v->dsl_conv, v->dsl_swiglu, v->dsl_swiglu_f, v->dsl_rope, v->dsl_attn, v->dsl_lnm };
    for (size_t i = 0; i < sizeof(dsls)/sizeof(dsls[0]); i++) vkDestroyDescriptorSetLayout(v->dev, dsls[i], NULL);
    VkShaderModule sms[] = { v->sm_patch, v->sm_rms, v->sm_fast, v->sm_dir, v->sm_small, v->sm_conv, v->sm_swiglu, v->sm_swiglu_f, v->sm_rope, v->sm_attn, v->sm_attn_v2, v->sm_lnm, v->sm_q8_fast, v->sm_q8_small, v->sm_q8_f3 };
    for (size_t i = 0; i < sizeof(sms)/sizeof(sms[0]); i++) vkDestroyShaderModule(v->dev, sms[i], NULL);
    destroy_buf(v->dev, &v->weights); destroy_buf(v->dev, &v->buf_img);
    destroy_buf(v->dev, &v->buf_x); destroy_buf(v->dev, &v->buf_x2); destroy_buf(v->dev, &v->buf_n);
    destroy_buf(v->dev, &v->buf_proj); destroy_buf(v->dev, &v->buf_q); destroy_buf(v->dev, &v->buf_k);
    destroy_buf(v->dev, &v->buf_v); destroy_buf(v->dev, &v->buf_attn); destroy_buf(v->dev, &v->buf_gate);
    destroy_buf(v->dev, &v->buf_up); destroy_buf(v->dev, &v->buf_merge); destroy_buf(v->dev, &v->buf_mm0);
    destroy_buf(v->dev, &v->buf_out); destroy_buf(v->dev, &v->buf_dummy);
    if (v->owns_vk) { vkDestroyDevice(v->dev, NULL); vkDestroyInstance(v->inst, NULL); }
    free(v);
}
