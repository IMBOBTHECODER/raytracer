// C++ CPU renderer. The same algorithm as raytracer/backends/{warp_gpu,taichi_gpu,numba_cpu}.py:
// change all four together, then run tests/compare_backends.py.
//
// It is faster than the Numba version mainly because of the ray search: the tree is
// rebuilt with 8 children per box, and AVX2 tests 8 boxes or 8 triangles at once.
#include "common.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

namespace {

constexpr float PI        = 3.14159265358979323846f;
constexpr float GLASS_IOR = 1.5f;
constexpr float T_MIN     = 0.001f;
constexpr float T_MAX     = 1e30f;
constexpr float INF       = std::numeric_limits<float>::infinity();
constexpr int   TILE      = 8;  // pixels per side of the squares that threads take

// Sample numbering, see raytracer/sampling.py
constexpr uint32_t PAIR_PIXEL = 0, PAIR_LENS = 1, PAIR_BOUNCE_BASE = 2, PAIRS_PER_BOUNCE = 3;
constexpr uint32_t PAIR_SCATTER = 0, PAIR_LIGHT = 1, PAIR_MATERIAL = 2;
constexpr float ROULETTE_BELOW = 0.1f;
constexpr float FUZZ_MIN = 0.02f;  // metal smoother than this counts as a mirror

// Material numbers of planes and spheres, see MATERIALS in raytracer/scene.py
constexpr int METAL = 1, GLASS = 2, EMISSIVE = 3;

// ── Vectors ─────────────────────────────────────────────────────────────────

struct Vec {
    float x, y, z;
};
inline Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec operator*(Vec a, Vec b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline Vec operator*(Vec a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec normalize(Vec a) {
    float n = std::sqrt(dot(a, a));
    return a * (1.0f / (n > 1e-8f ? n : 1.0f));
}
inline Vec load(const float* a, int64_t i) { return {a[3 * i], a[3 * i + 1], a[3 * i + 2]}; }

// Two axes perpendicular to unit vector w
inline void basis(Vec w, Vec& a, Vec& b) {
    Vec up = std::fabs(w.y) > 0.9f ? Vec{1, 0, 0} : Vec{0, 1, 0};
    a = normalize(cross(up, w));
    b = cross(w, a);
}

// ── Scene ───────────────────────────────────────────────────────────────────

}  // namespace

// Filled in by raytracer/backends/cpp_cpu.py. The field order must match SCENE_FIELDS there.
struct SceneDesc {
    const float *v0, *v1, *v2, *colour, *roughness, *metalness, *transmission, *emission, *normal;
    const float *n0, *n1, *n2;
    const int32_t* has_smooth;
    const float *uv0, *uv1, *uv2;
    const int32_t *tex_id, *emis_tex_id, *glass_side, *light_idx;
    const float *bbox_min, *bbox_max;
    const int32_t *left, *right, *tri_start, *tri_end, *tri_indices;
    const float *plane_point, *plane_normal;
    const int32_t* plane_material;
    const float *plane_metal_fuzz, *plane_emission;
    const float *sphere_center, *sphere_radius, *sphere_colour;
    const int32_t* sphere_material;
    const float *sphere_metal_fuzz, *sphere_emission;
    const float* atlas;
    const float *env_map, *env_light, *env_pdf, *env_row_cdf, *env_col_cdf, *env_limit;  // see environment.py
    int64_t n_tris, n_lights, n_planes, n_spheres, n_textures, tex_size;
    int64_t env_on, env_height, env_width, env_light_height, env_light_width;
};

// The field order must match _Camera in raytracer/backends/cpp_cpu.py.
struct CameraDesc {
    float center[3], u[3], v[3], pixel00[3], delta_u[3], delta_v[3], aperture, focus_dist;
};

namespace {

// Everything shading needs about one triangle, kept together so a hit reads one spot in memory
struct Triangle {
    Vec v0, e1, e2;
    Vec normal, n0, n1, n2;
    float uv0[2], uv1[2], uv2[2];
    Vec colour, emission;
    float roughness, metalness, transmission;
    float glass_side;
    int32_t tex_id, emis_tex_id;
    bool has_smooth;

    float area() const {
        Vec n = cross(e1, e2);
        return 0.5f * std::sqrt(dot(n, n));
    }
    void uv(float a, float b, float c, float& tu, float& tv) const {
        tu = uv0[0] * a + uv1[0] * b + uv2[0] * c;
        tv = uv0[1] * a + uv1[1] * b + uv2[1] * c;
    }
};

struct Plane {
    Vec point, normal;
    int material;
    float fuzz, emission;
};

struct Sphere {
    Vec center;
    float radius;
    Vec colour;
    int material;
    float fuzz, emission;
};

// A box with up to 8 children. bounds: min x, min y, min z, max x, max y, max z.
// child: a node number, or ~(pack number) for triangles. Empty places have an inside-out
// box that no ray can hit.
struct alignas(64) Node {
    float bounds[6][8];
    int32_t child[8];
};

// Up to 8 triangles, tested together. Empty places are triangles without any area.
struct alignas(32) Pack {
    float v0[3][8], e1[3][8], e2[3][8];
    int32_t id[8];
    int32_t more;  // 1 if the next pack belongs to the same leaf
};

constexpr int STACK_SIZE = 512;

struct Scene {
    SceneDesc desc;
    std::vector<Triangle> tris;
    std::vector<Plane> planes;
    std::vector<Sphere> spheres;
    std::vector<int32_t> lights;
    std::vector<Node> nodes;
    std::vector<Pack> packs;
};

// Turns the two-child tree into one with 8 children per box
class WideBuilder {
public:
    explicit WideBuilder(Scene& s) : s_(s), d_(s.desc) {}

    void build() {
        first_.resize(1);
        measure(0, 0);
        s_.nodes.emplace_back();
        fill(0, 0, 1);
    }

private:
    struct Range {
        int32_t start = INT32_MAX, end = 0, count = 0;
    };

    bool is_leaf(int32_t node) const { return d_.left[node] == -1; }

    // Triangle range under every node
    Range measure(int32_t node, int depth) {
        if (depth > 200) throw std::runtime_error("the BVH is too deep");
        Range r;
        if (is_leaf(node)) {
            r = {d_.tri_start[node], d_.tri_end[node], d_.tri_end[node] - d_.tri_start[node]};
        } else {
            Range a = measure(d_.left[node], depth + 1), b = measure(d_.right[node], depth + 1);
            r = {std::min(a.start, b.start), std::max(a.end, b.end), a.count + b.count};
        }
        if ((size_t)node >= first_.size()) first_.resize(std::max<size_t>(node + 1, first_.size() * 2));
        first_[node] = r;
        return r;
    }

    // Eight triangles cost the same to test as one, so small groups need no further splitting
    bool make_leaf(int32_t node) const {
        const Range& r = first_[node];
        return is_leaf(node) || (r.count <= 8 && r.end - r.start == r.count);
    }

    float area(int32_t node) const {
        Vec d = load(d_.bbox_max, node) - load(d_.bbox_min, node);
        return d.x * d.y + d.y * d.z + d.z * d.x;
    }

    int32_t add_packs(int32_t node) {
        const Range r = first_[node];
        int32_t index = (int32_t)s_.packs.size();
        int32_t k = r.start;
        do {
            Pack p;
            std::memset(&p, 0, sizeof p);
            for (int lane = 0; lane < 8; lane++) p.id[lane] = -1;
            for (int lane = 0; lane < 8 && k < r.end; lane++, k++) {
                int32_t i = d_.tri_indices[k];
                const Triangle& t = s_.tris[i];
                const float* from[3] = {&t.v0.x, &t.e1.x, &t.e2.x};
                float(*to[3])[8] = {p.v0, p.e1, p.e2};
                for (int part = 0; part < 3; part++)
                    for (int axis = 0; axis < 3; axis++) to[part][axis][lane] = from[part][axis];
                p.id[lane] = i;
            }
            p.more = k < r.end;
            s_.packs.push_back(p);
        } while (k < r.end);
        return ~index;
    }

    // Write `source` (a node of the two-child tree) into s_.nodes[index]
    void fill(int32_t index, int32_t source, int depth) {
        if (depth * 7 + 8 > STACK_SIZE) throw std::runtime_error("the BVH is too deep");
        int32_t kids[8] = {source};
        int n = 1;
        while (n < 8) {  // open the biggest child until there are 8
            int best = -1;
            for (int k = 0; k < n; k++)
                if (!make_leaf(kids[k]) && (best < 0 || area(kids[k]) > area(kids[best]))) best = k;
            if (best < 0) break;
            int32_t open = kids[best];
            kids[best] = d_.left[open];
            kids[n++] = d_.right[open];
        }
        Node node;
        for (int k = 0; k < 8; k++) {
            for (int axis = 0; axis < 3; axis++) {
                node.bounds[axis][k]     = k < n ? d_.bbox_min[3 * (int64_t)kids[k] + axis] : INF;
                node.bounds[axis + 3][k] = k < n ? d_.bbox_max[3 * (int64_t)kids[k] + axis] : -INF;
            }
            node.child[k] = 0;
            if (k >= n) continue;
            if (make_leaf(kids[k])) {
                node.child[k] = add_packs(kids[k]);
            } else {
                node.child[k] = (int32_t)s_.nodes.size();
                s_.nodes.emplace_back();
            }
        }
        s_.nodes[index] = node;
        for (int k = 0; k < n; k++)
            if (node.child[k] > 0) fill(node.child[k], kids[k], depth + 1);
    }

    Scene& s_;
    const SceneDesc& d_;
    std::vector<Range> first_;
};

// ── Ray search ──────────────────────────────────────────────────────────────

struct Hit {
    float t = -1.0f, u = 0, v = 0;
    int type = -1;  // -1 miss, 0 triangle, 1 plane, 2 sphere
    int32_t index = -1;
};

struct Ray8 {  // one ray, copied into all 8 lanes
    __m256 o[3], d[3], t_min;
    Ray8(Vec ro, Vec rd, float tmin) {
        o[0] = _mm256_set1_ps(ro.x); o[1] = _mm256_set1_ps(ro.y); o[2] = _mm256_set1_ps(ro.z);
        d[0] = _mm256_set1_ps(rd.x); d[1] = _mm256_set1_ps(rd.y); d[2] = _mm256_set1_ps(rd.z);
        t_min = _mm256_set1_ps(tmin);
    }
};

inline __m256 dot8(const __m256* a, const __m256* b) {
    return _mm256_fmadd_ps(a[0], b[0], _mm256_fmadd_ps(a[1], b[1], _mm256_mul_ps(a[2], b[2])));
}
inline void cross8(const __m256* a, const __m256* b, __m256* out) {
    out[0] = _mm256_fmsub_ps(a[1], b[2], _mm256_mul_ps(a[2], b[1]));
    out[1] = _mm256_fmsub_ps(a[2], b[0], _mm256_mul_ps(a[0], b[2]));
    out[2] = _mm256_fmsub_ps(a[0], b[1], _mm256_mul_ps(a[1], b[0]));
}

// Möller-Trumbore on 8 triangles. Returns a bit per triangle hit within t_min..far.
inline int pack_hit(const Pack& p, const Ray8& ray, float far, __m256& t, __m256& u, __m256& v) {
    __m256 e1[3], e2[3], s[3], h[3], q[3];
    for (int k = 0; k < 3; k++) {
        e1[k] = _mm256_load_ps(p.e1[k]);
        e2[k] = _mm256_load_ps(p.e2[k]);
        s[k]  = _mm256_sub_ps(ray.o[k], _mm256_load_ps(p.v0[k]));
    }
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    cross8(ray.d, e2, h);
    __m256 a = dot8(e1, h);
    __m256 size = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a);
    __m256 ok = _mm256_cmp_ps(size, _mm256_set1_ps(1e-8f), _CMP_GT_OQ);  // not parallel
    __m256 f = _mm256_div_ps(one, a);
    u = _mm256_mul_ps(f, dot8(s, h));
    cross8(s, e1, q);
    v = _mm256_mul_ps(f, dot8(ray.d, q));
    t = _mm256_mul_ps(f, dot8(e2, q));
    ok = _mm256_and_ps(ok, _mm256_cmp_ps(u, zero, _CMP_GE_OQ));
    ok = _mm256_and_ps(ok, _mm256_cmp_ps(v, zero, _CMP_GE_OQ));
    ok = _mm256_and_ps(ok, _mm256_cmp_ps(_mm256_add_ps(u, v), one, _CMP_LE_OQ));
    ok = _mm256_and_ps(ok, _mm256_cmp_ps(t, ray.t_min, _CMP_GE_OQ));
    ok = _mm256_and_ps(ok, _mm256_cmp_ps(t, _mm256_set1_ps(far), _CMP_LE_OQ));
    return _mm256_movemask_ps(ok);
}

// Search the tree. ANY: stop at the first hit, for shadow rays that only ask "is something
// in the way?". Otherwise find the closest hit and store it in `hit`.
template <bool ANY>
bool bvh_hit(const Scene& sc, Vec ro, Vec rd, float t_max, Hit& hit) {
    const Ray8 ray(ro, rd, T_MIN);
    const float dir[3] = {rd.x, rd.y, rd.z};
    __m256 inv[3];
    int near_side[3], far_side[3];
    for (int k = 0; k < 3; k++) {
        float i = std::fabs(dir[k]) > 1e-10f ? 1.0f / dir[k] : 1e30f;
        inv[k] = _mm256_set1_ps(i);
        near_side[k] = i < 0 ? k + 3 : k;
        far_side[k]  = i < 0 ? k : k + 3;
    }
    // Rounding must never make a ray slip between two boxes, so far sides move out a little
    const __m256 slack = _mm256_set1_ps(1.0000004f);

    struct Entry {
        int32_t child;
        float t;
    } stack[STACK_SIZE];
    int top = 0;
    float far = t_max;
    int32_t current = 0;
    float current_t = 0;

    for (;;) {
        if (current >= 0) {
            const Node& node = sc.nodes[current];
            __m256 t0 = ray.t_min, t1 = _mm256_set1_ps(far);
            for (int k = 0; k < 3; k++) {
                __m256 a = _mm256_sub_ps(_mm256_load_ps(node.bounds[near_side[k]]), ray.o[k]);
                __m256 b = _mm256_sub_ps(_mm256_load_ps(node.bounds[far_side[k]]), ray.o[k]);
                t0 = _mm256_max_ps(t0, _mm256_mul_ps(a, inv[k]));
                t1 = _mm256_min_ps(t1, _mm256_mul_ps(b, inv[k]));
            }
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(t0, _mm256_mul_ps(t1, slack), _CMP_LE_OQ));
            if (mask) {
                int k = __builtin_ctz(mask);
                mask &= mask - 1;
                if (!mask) {  // one box hit: go straight in
                    current = node.child[k];
                    continue;
                }
                alignas(32) float t[8];
                _mm256_store_ps(t, t0);
                // Several: put them on the stack, nearest on top
                int base = top;
                stack[top++] = {node.child[k], t[k]};
                do {
                    k = __builtin_ctz(mask);
                    mask &= mask - 1;
                    int at = top++;
                    while (at > base && stack[at - 1].t < t[k]) {
                        stack[at] = stack[at - 1];
                        at--;
                    }
                    stack[at] = {node.child[k], t[k]};
                } while (mask);
            }
        } else {
            const Pack* p = &sc.packs[~current];
            for (;; p++) {
                __m256 t, u, v;
                int mask = pack_hit(*p, ray, far, t, u, v);
                if (mask) {
                    if (ANY) return true;
                    alignas(32) float ts[8], us[8], vs[8];
                    _mm256_store_ps(ts, t);
                    _mm256_store_ps(us, u);
                    _mm256_store_ps(vs, v);
                    do {
                        int k = __builtin_ctz(mask);
                        mask &= mask - 1;
                        if (hit.type < 0 || ts[k] < hit.t) {
                            hit.t = far = ts[k];
                            hit.u = us[k];
                            hit.v = vs[k];
                            hit.type = 0;
                            hit.index = p->id[k];
                        }
                    } while (mask);
                }
                if (!p->more) break;
            }
        }
        do {  // next box, skipping those behind the closest hit so far
            if (top == 0) return hit.type == 0;
            current = stack[--top].child;
            current_t = stack[top].t;
        } while (current_t > far);
    }
}

inline float plane_hit(const Plane& p, Vec ro, Vec rd, float t_max) {
    float denom = dot(rd, p.normal);
    if (std::fabs(denom) > 1e-6f) {
        float t = dot(p.point - ro, p.normal) / denom;
        if (t >= T_MIN && t <= t_max) return t;
    }
    return -1.0f;
}

inline float sphere_hit(const Sphere& s, Vec ro, Vec rd, float t_max) {
    Vec oc = ro - s.center;
    float a = dot(rd, rd);
    float b = 2.0f * dot(oc, rd);
    float disc = b * b - 4 * a * (dot(oc, oc) - s.radius * s.radius);
    if (disc >= 0) {
        float sqrt_d = std::sqrt(disc);
        float t1 = (-b - sqrt_d) / (2 * a), t2 = (-b + sqrt_d) / (2 * a);
        if (t1 >= T_MIN && t1 <= t_max) return t1;
        if (t2 >= T_MIN && t2 <= t_max) return t2;
    }
    return -1.0f;
}

Hit scene_hit(const Scene& sc, Vec ro, Vec rd) {
    Hit best;
    bvh_hit<false>(sc, ro, rd, T_MAX, best);
    for (size_t i = 0; i < sc.planes.size(); i++) {
        float t = plane_hit(sc.planes[i], ro, rd, best.t > 0 ? best.t : T_MAX);
        if (t > 0 && (best.t < 0 || t < best.t)) best.t = t, best.type = 1, best.index = (int32_t)i;
    }
    for (size_t i = 0; i < sc.spheres.size(); i++) {
        float t = sphere_hit(sc.spheres[i], ro, rd, best.t > 0 ? best.t : T_MAX);
        if (t > 0 && (best.t < 0 || t < best.t)) best.t = t, best.type = 2, best.index = (int32_t)i;
    }
    return best;
}

// Is anything in the way before t_max? `skip`: a sphere to ignore (the light itself)
bool blocked(const Scene& sc, Vec ro, Vec rd, float t_max, int skip) {
    for (const Plane& p : sc.planes)
        if (plane_hit(p, ro, rd, t_max) > 0) return true;
    for (size_t i = 0; i < sc.spheres.size(); i++)
        if ((int)i != skip && sphere_hit(sc.spheres[i], ro, rd, t_max) > 0) return true;
    Hit unused;
    return bvh_hit<true>(sc, ro, rd, t_max, unused);
}

// ── Sampling and shading helpers ────────────────────────────────────────────

// Turn a number into a well-scrambled 32-bit hash
inline uint32_t mix(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}

// Owen scramble of a bit-reversed number
inline uint32_t owen(uint32_t x, uint32_t seed) {
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16) | 1u;
    x ^= x * 0x05526c56u;
    return x ^ (x * 0x53a22864u);
}

// Undo the bit reversal and scale to [0, 1). Keeps 24 bits, so it never rounds up to 1.
inline float to_unit(uint32_t x) {
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
    x = (x << 16) | (x >> 16);
    return float(x >> 8) / 16777216.0f;
}

struct Sampler {
    const uint32_t* table;  // (n, 2) from sampling.sobol_table(); n is a power of 2
    uint32_t n;
    uint32_t s, seed;       // sample number, pixel seed

    // 2D Sobol point, shuffled and scrambled per pixel and pair (see sampling.py)
    void pair(uint32_t pair, float& a, float& b) const {
        uint32_t h = mix(seed ^ ((pair + 1) * 0x9E3779B9u));
        uint32_t row = owen(table[2 * s], h) & (n - 1);
        a = to_unit(owen(table[2 * row], mix(h ^ 0xA511E9B3u)));
        b = to_unit(owen(table[2 * row + 1], mix(h ^ 0x63D83595u)));
    }
};

inline Vec background(Vec d) {
    float t = 0.5f * (d.y + 1.0f);
    return {1.0f - 0.5f * t, 1.0f - 0.3f * t, 1.0f};
}

// Weight for sampler A: a² / (a² + b²), written as a ratio to avoid overflow
inline float power_heuristic(float pdf_a, float pdf_b) {
    if (pdf_a <= 0.0f) return 0.0f;
    float ratio = pdf_b / pdf_a;
    return 1.0f / (1.0f + ratio * ratio);
}

Vec sample_texture(const Scene& sc, int32_t tex_id, float u, float v) {
    const int size = (int)sc.desc.tex_size;
    float x = (u - std::floor(u)) * float(size - 1);
    float y = (1.0f - (v - std::floor(v))) * float(size - 1);  // UV origin is bottom-left, image origin top-left
    if (!(x >= 0)) x = 0;  // broken (NaN) coordinates must not read outside the image
    if (!(y >= 0)) y = 0;
    int x0 = std::min((int)x, size - 1), x1 = std::min(x0 + 1, size - 1);
    int y0 = std::min((int)y, size - 1), y1 = std::min(y0 + 1, size - 1);
    float fx = x - float(x0), fy = y - float(y0);
    const float* tex = sc.desc.atlas + (int64_t)tex_id * size * size * 3;
    auto at = [&](int row, int col) { return load(tex, (int64_t)row * size + col); };
    Vec top = at(y0, x0) * (1.0f - fx) + at(y0, x1) * fx;
    Vec bottom = at(y1, x0) * (1.0f - fx) + at(y1, x1) * fx;
    return top * (1.0f - fy) + bottom * fy;
}

// ── Lights and materials ────────────────────────────────────────────────────

struct Cone {  // the cone a sphere light covers from some point; pdf = 0 from inside it
    Vec axis;
    float one_minus_cos, pdf;
};

inline Cone sphere_cone(const Sphere& s, Vec point) {
    Vec to_center = s.center - point;
    float dist2 = dot(to_center, to_center), r2 = s.radius * s.radius;
    if (dist2 <= r2) return {{0, 0, 0}, 0, 0};
    float sin2 = r2 / dist2;
    // 1 - cos, written so that small far-away lights don't round to 0
    float one_minus_cos = sin2 / (1.0f + std::sqrt(std::max(0.0f, 1.0f - sin2)));
    return {normalize(to_center), one_minus_cos, 1.0f / (2.0f * PI * one_minus_cos)};
}

// Pdf of sampling `direction` toward the sphere light (0 if it misses the cone)
inline float sphere_light_pdf(const Sphere& s, Vec point, Vec direction) {
    Cone c = sphere_cone(s, point);
    return dot(direction, c.axis) > 1.0f - c.one_minus_cos ? c.pdf : 0.0f;
}

struct Surface {
    Vec normal, colour, emission;
    float roughness, metalness, transmission;
};

Surface surface(const Scene& sc, const Hit& hit, Vec point, Vec ray_d) {
    Surface s;
    if (hit.type == 0) {
        const Triangle& t = sc.tris[hit.index];
        float w = 1.0f - hit.u - hit.v;
        s.normal = t.has_smooth ? normalize(t.n0 * w + t.n1 * hit.u + t.n2 * hit.v) : t.normal;
        s.colour = t.colour;
        s.emission = t.emission;
        if (t.tex_id >= 0 || t.emis_tex_id >= 0) {
            float tu, tv;
            t.uv(w, hit.u, hit.v, tu, tv);
            if (t.tex_id >= 0) s.colour = sample_texture(sc, t.tex_id, tu, tv);
            if (t.emis_tex_id >= 0) s.emission = s.emission * sample_texture(sc, t.emis_tex_id, tu, tv);
        }
        s.roughness = t.roughness;
        s.metalness = t.metalness;
        s.transmission = t.transmission;
    } else {
        int material;
        float fuzz, power;
        if (hit.type == 1) {  // plane: checkerboard
            const Plane& p = sc.planes[hit.index];
            s.normal = p.normal;
            float cell = std::floor(point.x) + std::floor(point.z);
            bool even = cell - 2.0f * std::floor(cell * 0.5f) == 0.0f;
            s.colour = even ? Vec{0.8f, 0.8f, 0.8f} : Vec{0.1f, 0.1f, 0.1f};
            material = p.material, fuzz = p.fuzz, power = p.emission;
        } else {
            const Sphere& p = sc.spheres[hit.index];
            s.normal = normalize(point - p.center);
            s.colour = p.colour;
            material = p.material, fuzz = p.fuzz, power = p.emission;
        }
        s.roughness = material == METAL ? fuzz : 1.0f;
        s.metalness = material == METAL ? 1.0f : 0.0f;
        s.transmission = material == GLASS ? 1.0f : 0.0f;
        s.emission = material == EMISSIVE ? s.colour * power : Vec{0, 0, 0};
    }
    if (dot(ray_d, s.normal) > 0) s.normal = s.normal * -1.0f;  // face the ray
    return s;
}

// How much glass bends this ray: 1/IOR going in, IOR coming out, 1 for a single sheet
inline float glass_eta(const Scene& sc, const Hit& hit, Vec point, Vec ray_d) {
    float facing = 0.0f;  // negative = going in
    if (hit.type == 0)
        facing = dot(ray_d, sc.tris[hit.index].normal) * sc.tris[hit.index].glass_side;
    else if (hit.type == 2)
        facing = dot(ray_d, point - sc.spheres[hit.index].center);
    if (facing == 0.0f) return 1.0f;
    return facing < 0.0f ? 1.0f / GLASS_IOR : GLASS_IOR;
}

// How a path bounced last. It decides whether light rays could have found the same light.
// FUZZY: blurry metal. MIRROR: also glass, and a ray from the camera.
enum Kind { MATTE, FUZZY, MIRROR };

// Pdf of blurry metal reflecting towards `direction`: the bounce aims at a random point on a
// sphere of radius `fuzz` around the end of the mirror direction
inline float fuzz_pdf(Vec mirror, float fuzz, Vec direction) {
    float b = dot(mirror, direction);
    float disc = b * b - 1.0f + fuzz * fuzz;
    if (disc <= 0.0f) return 0.0f;
    float root = std::max(std::sqrt(disc), 1e-3f * fuzz);
    float near = std::max(b - root, 0.0f), far = std::max(b + root, 0.0f);
    return (near * near + far * far) / (4.0f * PI * fuzz * root);
}

// Choose a branch and bounce. Returns false if the path ends here.
bool scatter(const Surface& s, Vec d, float eta, float r, float su1, float su2, Vec& out, float& pdf, Kind& kind) {
    Vec normal = s.normal;
    pdf = 1.0f;
    kind = MIRROR;
    if (r < s.transmission) {  // Glass
        float cos_in = std::min(-dot(d, normal), 1.0f);
        float cos2_out = 1.0f - eta * eta * (1.0f - cos_in * cos_in);  // Snell's law; negative = can't get out
        float cos_out = std::sqrt(std::max(cos2_out, 0.0f));
        const float r0 = ((1 - GLASS_IOR) / (1 + GLASS_IOR)) * ((1 - GLASS_IOR) / (1 + GLASS_IOR));
        float cos_air = eta > 1.0f ? cos_out : cos_in;  // Schlick's formula needs the angle in the air
        float m = 1.0f - cos_air, m2 = m * m;
        if (cos2_out <= 0.0f || su1 < r0 + (1 - r0) * m2 * m2 * m)
            out = d + normal * (2 * cos_in);
        else
            out = d * eta + normal * (eta * cos_in - cos_out);
        return true;
    }
    if (r < s.transmission + s.metalness) {  // Metal: mirror direction plus uniform sphere fuzz
        float phi = 2.0f * PI * su1;
        float cos_t = 1.0f - 2.0f * su2;
        float sin_t = std::sqrt(std::max(0.0f, 1.0f - cos_t * cos_t));
        Vec fuzz = {sin_t * std::cos(phi), cos_t, sin_t * std::sin(phi)};
        Vec mirror = d - normal * (2 * dot(d, normal));
        out = mirror + fuzz * s.roughness;
        if (s.roughness >= FUZZ_MIN) {
            kind = FUZZY;
            pdf = fuzz_pdf(mirror, s.roughness, normalize(out));
        }
        return dot(out, normal) > 0;
    }
    // Diffuse: cosine-weighted hemisphere (Malley's method)
    float phi = 2.0f * PI * su1;
    float sin_t = std::sqrt(su2), cos_t = std::sqrt(std::max(0.0f, 1.0f - su2));
    Vec tangent, bitangent;
    basis(normal, tangent, bitangent);
    out = tangent * (sin_t * std::cos(phi)) + bitangent * (sin_t * std::sin(phi)) + normal * cos_t;
    pdf = cos_t / PI;
    kind = MATTE;
    return true;
}

// Next-event estimation: MIS-weighted light arriving straight from every sphere light and
// from one glowing triangle picked at random
Vec direct_light(const Scene& sc, Vec point, Vec normal, Vec colour, float lu1, float lu2) {
    Vec total = {0, 0, 0};
    Vec brdf = colour * (1.0f / PI);

    for (size_t si = 0; si < sc.spheres.size(); si++) {
        const Sphere& s = sc.spheres[si];
        if (s.material != EMISSIVE) continue;
        Cone c = sphere_cone(s, point);
        if (c.pdf <= 0.0f) continue;
        Vec a, b;
        basis(c.axis, a, b);
        float down = lu1 * c.one_minus_cos;  // 1 - cos of the angle to the axis
        float sin_t = std::sqrt(std::max(0.0f, down * (2.0f - down)));
        float phi = 2.0f * PI * lu2;
        Vec dir = normalize(a * (sin_t * std::cos(phi)) + b * (sin_t * std::sin(phi)) + c.axis * (1.0f - down));
        float cos_s = dot(dir, normal);
        if (cos_s <= 0.0f) continue;
        float t = sphere_hit(s, point, dir, T_MAX);
        if (t > 0 && !blocked(sc, point, dir, t, (int)si)) {
            float w = power_heuristic(c.pdf, cos_s / PI);
            total = total + brdf * s.colour * (s.emission * w * cos_s / c.pdf);
        }
    }

    const int n_lights = (int)sc.lights.size();
    if (n_lights > 0) {
        // Pick one light triangle, then reuse the rest of lu1 for the point on it
        float pick = lu1 * float(n_lights);
        int li = std::min((int)pick, n_lights - 1);
        float s1 = std::sqrt(std::max(0.0f, pick - float(li)));
        float b0 = 1.0f - s1, b1 = s1 * (1.0f - lu2), b2 = s1 * lu2;
        const Triangle& t = sc.tris[sc.lights[li]];
        Vec to_light = t.v0 + t.e1 * b1 + t.e2 * b2 - point;
        float dist2 = dot(to_light, to_light);
        float dist = std::sqrt(dist2);
        Vec dir = to_light * (1.0f / dist);
        float cos_s = dot(dir, normal);
        float cos_l = std::fabs(dot(dir, t.normal));
        if (!(cos_s > 0.0f && cos_l > 1e-6f)) return total;
        if (!blocked(sc, point, dir, dist * 0.9999f, -1)) {
            float pdf = dist2 / (float(n_lights) * t.area() * cos_l);
            Vec light = t.emission;
            if (t.emis_tex_id >= 0) {
                float tu, tv;
                t.uv(b0, b1, b2, tu, tv);
                light = light * sample_texture(sc, t.emis_tex_id, tu, tv);
            }
            float w = power_heuristic(pdf, cos_s / PI);
            total = total + brdf * light * (w * cos_s / pdf);
        }
    }
    return total;
}

// ── HDRI background, see environment.py ─────────────────────────────────────

// Where a direction is in the picture, both 0 to 1
inline void env_uv(Vec d, float& u, float& v) {
    u = 0.5f + std::atan2(d.z, d.x) / (2.0f * PI);
    v = std::atan2(std::sqrt(d.x * d.x + d.z * d.z), d.y) / PI;
}

inline Vec cap(Vec a, float limit) { return {std::min(a.x, limit), std::min(a.y, limit), std::min(a.z, limit)}; }

// What a camera or mirror ray sees, smoothly blended between pixels
Vec env_view(const SceneDesc& e, Vec d) {
    const int h = (int)e.env_height, w = (int)e.env_width;
    float u, v;
    env_uv(d, u, v);
    if (!(u >= 0.0f && v >= 0.0f)) return {0, 0, 0};  // a broken (NaN) direction must not read outside the picture
    float x = u * float(w) - 0.5f, y = std::min(std::max(v * float(h) - 0.5f, 0.0f), float(h - 1));
    float left = std::floor(x);
    int x0 = ((int)left + w) % w, x1 = (x0 + 1) % w;  // the left and right edges meet
    int y0 = (int)y, y1 = std::min(y0 + 1, h - 1);
    float fx = x - left, fy = y - float(y0);
    auto at = [&](int row, int col) { return load(e.env_map, (int64_t)row * w + col); };
    Vec top = at(y0, x0) * (1.0f - fx) + at(y0, x1) * fx;
    Vec bottom = at(y1, x0) * (1.0f - fx) + at(y1, x1) * fx;
    return top * (1.0f - fy) + bottom * fy;
}

// Light from a ray that left the scene
Vec sky(const Scene& sc, Vec d, Kind kind, float prev_pdf, bool detour) {
    const SceneDesc& e = sc.desc;
    if (!e.env_on) return background(d);
    if (kind == MIRROR) {
        Vec light = env_view(e, d);
        return detour ? cap(light, *e.env_limit) : light;
    }
    const int h = (int)e.env_light_height, w = (int)e.env_light_width;
    float u, v;
    env_uv(d, u, v);
    if (!(u >= 0.0f && v >= 0.0f)) return {0, 0, 0};
    int64_t pixel = (int64_t)std::min(int(v * float(h)), h - 1) * w + std::min(int(u * float(w)), w - 1);
    return load(e.env_light, pixel) * power_heuristic(prev_pdf, e.env_pdf[pixel]);
}

// Index of the first entry above r. The last entry is 1, so there always is one.
// `share`: how far r is between the entry before it and this one.
inline int first_above(const float* cdf, int n, float r, float& share) {
    int low = 0, high = n - 1;
    while (low < high) {
        int middle = (low + high) / 2;
        if (cdf[middle] > r)
            high = middle;
        else
            low = middle + 1;
    }
    float before = low > 0 ? cdf[low - 1] : 0.0f;
    share = (r - before) / (cdf[low] - before);
    return low;
}

// Next-event estimation for the HDRI: aim at a direction, preferring the bright parts of the
// picture. matte, metal: shares of the light each part reflects.
Vec env_direct(const Scene& sc, Vec point, Vec ray_d, const Surface& s, float matte, float metal,
               float lu1, float lu2, bool detour) {
    const SceneDesc& e = sc.desc;
    const int h = (int)e.env_light_height, w = (int)e.env_light_width;
    float down, along;
    int row = first_above(e.env_row_cdf, h, lu1, down);
    int col = first_above(e.env_col_cdf + (int64_t)row * w, w, lu2, along);
    // Even over the pixel's patch of the sky, so the pdf is the same everywhere in it
    float y = std::cos(PI * float(row) / float(h)) * (1.0f - down) + std::cos(PI * float(row + 1) / float(h)) * down;
    float level = std::sqrt(std::max(0.0f, 1.0f - y * y));
    float phi = 2.0f * PI * ((float(col) + along) / float(w) - 0.5f);
    Vec dir = {level * std::cos(phi), y, level * std::sin(phi)};

    const int64_t pixel = (int64_t)row * w + col;
    float pdf = e.env_pdf[pixel], cos_s = dot(dir, s.normal);
    if (!(pdf > 0.0f && cos_s > 0.0f)) return {0, 0, 0};
    float diffuse = matte * cos_s / PI * power_heuristic(pdf, cos_s / PI) / pdf;
    float gloss = 0.0f;
    if (metal > 0.0f && s.roughness >= FUZZ_MIN) {
        float chance = fuzz_pdf(ray_d - s.normal * (2 * dot(ray_d, s.normal)), s.roughness, dir);
        gloss = metal * chance * power_heuristic(pdf, chance) / pdf;
    }
    if (diffuse + gloss <= 0.0f || blocked(sc, point, dir, T_MAX, -1)) return {0, 0, 0};
    Vec light = load(e.env_light, pixel);
    Vec shine = light * gloss;
    if (detour) shine = cap(shine, *e.env_limit);
    return s.colour * (light * diffuse + shine);
}

// ── Path tracing ────────────────────────────────────────────────────────────

Vec ray_colour(const Scene& sc, const Sampler& sampler, Vec ray_o, Vec ray_d, int depth_limit) {
    Vec colour = {0, 0, 0};
    Vec throughput = {1, 1, 1};
    Vec prev_point = ray_o;
    float prev_pdf = 1.0f;
    Kind kind = MIRROR;   // camera ray: always include emission at full weight
    bool detour = false;  // has it bounced off anything but a mirror or glass?

    for (int bounce = 0; bounce < depth_limit; bounce++) {
        Hit hit = scene_hit(sc, ray_o, ray_d);
        if (hit.type == -1) return colour + throughput * sky(sc, ray_d, kind, prev_pdf, detour);

        Vec point = ray_o + ray_d * hit.t;
        Surface s = surface(sc, hit, point, ray_d);

        // Emissive: MIS-weighted BRDF contribution
        if (std::max({s.emission.x, s.emission.y, s.emission.z}) > 0.0f) {
            float w = 1.0f;
            if (kind == MATTE) {
                if (hit.type == 2) {
                    w = power_heuristic(prev_pdf, sphere_light_pdf(sc.spheres[hit.index], prev_point, ray_d));
                } else if (hit.type == 0) {
                    const Triangle& t = sc.tris[hit.index];
                    Vec to_light = point - prev_point;
                    float cos_l = std::fabs(dot(ray_d, t.normal));
                    if (cos_l > 1e-6f) {
                        float pdf = dot(to_light, to_light) / (float(sc.lights.size()) * t.area() * cos_l);
                        w = power_heuristic(prev_pdf, pdf);
                    }
                }
            }
            colour = colour + throughput * s.emission * w;
            if (hit.type != 0) return colour;  // spheres and planes only glow; triangles reflect light as well
        }

        const uint32_t base = PAIR_BOUNCE_BASE + (uint32_t)bounce * PAIRS_PER_BOUNCE;
        // The chances of each branch in scatter()
        const float matte = std::max(0.0f, 1.0f - s.transmission - s.metalness);
        const float metal = std::min(s.metalness, 1.0f - s.transmission);
        if (matte > 0.0f || (sc.desc.env_on && metal > 0.0f && s.roughness >= FUZZ_MIN)) {
            float lu1, lu2;
            sampler.pair(base + PAIR_LIGHT, lu1, lu2);
            Vec light = {0, 0, 0};
            if (matte > 0.0f) light = direct_light(sc, point, s.normal, s.colour, lu1, lu2) * matte;
            if (sc.desc.env_on) light = light + env_direct(sc, point, ray_d, s, matte, metal, lu1, lu2, detour);
            colour = colour + throughput * light;
        }

        float r_mat, unused, su1, su2, pdf;
        sampler.pair(base + PAIR_MATERIAL, r_mat, unused);
        sampler.pair(base + PAIR_SCATTER, su1, su2);
        Vec out;
        if (!scatter(s, ray_d, glass_eta(sc, hit, point, ray_d), r_mat, su1, su2, out, pdf, kind)) break;
        throughput = throughput * s.colour;
        // Russian roulette, see sampling.py
        float keep = std::max({throughput.x, throughput.y, throughput.z}) / ROULETTE_BELOW;
        if (keep < 1.0f) {
            float r_stop;  // worked out only here, because most paths never need it
            sampler.pair(base + PAIR_MATERIAL, unused, r_stop);
            if (r_stop >= keep) break;
            throughput = throughput * (1.0f / keep);
        }
        prev_point = point;
        prev_pdf = pdf;
        detour = detour || kind != MIRROR;
        ray_o = point;
        ray_d = normalize(out);
    }
    return colour;
}

// Average of all samples of one pixel
Vec render_pixel(const Scene& sc, const CameraDesc& cam, Sampler sampler, int row, int col, int spp, int depth_limit) {
    const Vec center = load(cam.center, 0), cam_u = load(cam.u, 0), cam_v = load(cam.v, 0);
    const Vec pixel00 = load(cam.pixel00, 0), delta_u = load(cam.delta_u, 0), delta_v = load(cam.delta_v, 0);
    double total[3] = {0, 0, 0};
    for (int s = 0; s < spp; s++) {
        sampler.s = (uint32_t)s;
        float du, dv, lens_u, lens_v;
        sampler.pair(PAIR_PIXEL, du, dv);
        Vec pixel = pixel00 + delta_u * (float(col) + du - 0.5f) + delta_v * (float(row) + dv - 0.5f);

        // Random point in the aperture disk, aimed at the focal plane
        sampler.pair(PAIR_LENS, lens_u, lens_v);
        float angle = lens_u * 2.0f * PI;
        float radius = cam.aperture * std::sqrt(lens_v);
        Vec ray_o = center + cam_u * (radius * std::cos(angle)) + cam_v * (radius * std::sin(angle));
        Vec focal = center + normalize(pixel - center) * cam.focus_dist;
        Vec c = ray_colour(sc, sampler, ray_o, normalize(focal - ray_o), depth_limit);
        total[0] += c.x;
        total[1] += c.y;
        total[2] += c.z;
    }
    return {float(total[0] / spp), float(total[1] / spp), float(total[2] / spp)};
}

}  // namespace

// ── Functions Python calls ──────────────────────────────────────────────────

RT_API int rt_supported() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

// Copy the scene into the layout used here. The texture atlas and the HDRI are not
// copied, so the caller must keep them. Returns null on failure.
RT_API void* rt_scene_create(const SceneDesc* desc) try {
    const SceneDesc& d = *desc;
    auto scene = std::make_unique<Scene>();
    Scene& s = *scene;
    s.desc = d;
    s.tris.resize(d.n_tris);
    for (int64_t i = 0; i < d.n_tris; i++) {
        Triangle& t = s.tris[i];
        t.v0 = load(d.v0, i);
        t.e1 = load(d.v1, i) - t.v0;
        t.e2 = load(d.v2, i) - t.v0;
        t.normal = load(d.normal, i);
        t.n0 = load(d.n0, i);
        t.n1 = load(d.n1, i);
        t.n2 = load(d.n2, i);
        for (int k = 0; k < 2; k++) {
            t.uv0[k] = d.uv0[2 * i + k];
            t.uv1[k] = d.uv1[2 * i + k];
            t.uv2[k] = d.uv2[2 * i + k];
        }
        t.colour = load(d.colour, i);
        t.emission = load(d.emission, i);
        t.roughness = d.roughness[i];
        t.metalness = d.metalness[i];
        t.transmission = d.transmission[i];
        t.glass_side = (float)d.glass_side[i];
        t.tex_id = d.tex_id[i];
        t.emis_tex_id = d.emis_tex_id[i];
        t.has_smooth = d.has_smooth[i] != 0;
        if (t.tex_id >= d.n_textures || t.emis_tex_id >= d.n_textures)
            throw std::runtime_error("a triangle uses a texture that doesn't exist");
    }
    for (int64_t i = 0; i < d.n_planes; i++)
        s.planes.push_back({load(d.plane_point, i), load(d.plane_normal, i), d.plane_material[i],
                            d.plane_metal_fuzz[i], d.plane_emission[i]});
    for (int64_t i = 0; i < d.n_spheres; i++)
        s.spheres.push_back({load(d.sphere_center, i), d.sphere_radius[i], load(d.sphere_colour, i),
                             d.sphere_material[i], d.sphere_metal_fuzz[i], d.sphere_emission[i]});
    s.lights.assign(d.light_idx, d.light_idx + d.n_lights);
    WideBuilder(s).build();
    return scene.release();
} catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
}

RT_API void rt_scene_free(void* scene) { delete static_cast<Scene*>(scene); }

// Closest triangle along each of n rays: distance (-1 = none) and triangle number.
// Only for tests/check_native.py.
RT_API int rt_closest_triangles(const void* scene, const float* origins, const float* directions,
                                int64_t n, float* t, int32_t* index, int threads) try {
    const Scene& sc = *static_cast<const Scene*>(scene);
    Pool(threads).run(n, 256, [&](int64_t i) {
        Hit hit;
        bvh_hit<false>(sc, load(origins, i), load(directions, i), T_MAX, hit);
        t[i] = hit.t;
        index[i] = hit.index;
    });
    return 0;
} catch (const std::exception& e) {
    set_error(e.what());
    return -1;
}

// Render rows row0..row1 into image (height * width * 3 floats). seeds: one per pixel.
RT_API int rt_render(const void* scene, const CameraDesc* camera, const uint32_t* table, int table_size,
                     const uint32_t* seeds, int spp, int depth_limit, float* image, int width,
                     int row0, int row1, int threads) try {
    const Scene& sc = *static_cast<const Scene*>(scene);
    const int across = (width + TILE - 1) / TILE, down = (row1 - row0 + TILE - 1) / TILE;
    Pool(threads).run((int64_t)across * down, 1, [&](int64_t tile) {
        const int left = int(tile % across) * TILE, top = row0 + int(tile / across) * TILE;
        for (int row = top; row < std::min(top + TILE, row1); row++)
            for (int col = left; col < std::min(left + TILE, width); col++) {
                const int64_t p = (int64_t)row * width + col;
                Sampler sampler = {table, (uint32_t)table_size, 0, seeds[p]};
                Vec c = render_pixel(sc, *camera, sampler, row, col, spp, depth_limit);
                image[3 * p] = c.x;
                image[3 * p + 1] = c.y;
                image[3 * p + 2] = c.z;
            }
    });
    return 0;
} catch (const std::exception& e) {
    set_error(e.what());
    return -1;
}
