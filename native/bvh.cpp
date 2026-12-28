// C++ version of raytracer/bvh.py: the same Surface Area Heuristic, the same tree layout.
// Read that file first; the comments there explain the method. Change both together,
// then run tests/check_native.py.
#include "common.h"

#include <algorithm>
#include <cmath>
#include <limits>

#ifndef RT_SOURCE_ID
#define RT_SOURCE_ID "unknown"
#endif

namespace {

constexpr int    MAX_LEAF      = 8;
constexpr double TRAVERSE_COST = 2.0;
constexpr int    MAX_SAH_DEPTH = 36;
constexpr double BOX_PADDING   = 1e-4;
constexpr double INF           = std::numeric_limits<double>::infinity();

char error_text[256] = "";

struct Bounds {
    double lo[3] = {INF, INF, INF}, hi[3] = {-INF, -INF, -INF};

    void grow(const Bounds& b) {
        for (int k = 0; k < 3; k++) {
            lo[k] = b.lo[k] < lo[k] ? b.lo[k] : lo[k];
            hi[k] = b.hi[k] > hi[k] ? b.hi[k] : hi[k];
        }
    }
    double area() const {
        double x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
        return 2.0 * (x * y + y * z + z * x);
    }
};

struct Cut {
    double cost = INF;
    int64_t row = -1;  // last row on the left side
};

struct Box {
    int64_t start, end;  // rows in the sorted lists, and also in the final triangle order
    Cut cut[3];          // cheapest cut on each axis
    Bounds bounds;
    int axis = 0;
    int64_t row = 0;
    bool leaf = false;
};

struct Builder {
    int64_t n;
    std::vector<Bounds> tri;         // triangle bounds, scaled so the model fits in 0..1
    std::vector<int32_t> ids[3];     // triangles sorted along each axis within their box
    std::vector<int32_t> scratch[3];
    std::vector<double> right[3];    // area * count of everything after a row
    std::vector<uint8_t> on_left;

    void find_cut(Box& box, int axis) {
        const int32_t* id = ids[axis].data();
        double* after = right[axis].data();
        Bounds b;
        for (int64_t r = box.end - 1; r > box.start; r--) {
            b.grow(tri[id[r]]);
            after[r - 1] = b.area() * double(box.end - r);
        }
        b = Bounds();
        Cut best;
        for (int64_t r = box.start; r < box.end - 1; r++) {
            b.grow(tri[id[r]]);
            double cost = b.area() * double(r - box.start + 1) + after[r];
            if (cost < best.cost) best = {cost, r};
        }
        box.cut[axis] = best;
        if (axis == 0) {
            if (box.end > box.start) b.grow(tri[id[box.end - 1]]);
            box.bounds = b;
        }
    }

    void decide(Box& box, int depth) {
        int64_t count = box.end - box.start;
        double cost = INF;
        box.row = -1;
        for (int axis = 0; axis < 3; axis++) {
            if (box.cut[axis].cost < cost) {
                cost = box.cut[axis].cost;
                box.axis = axis;
                box.row = box.cut[axis].row;
            }
        }
        double area = std::max(box.bounds.area(), 1e-30);
        bool split_is_worse = !(TRAVERSE_COST + cost / area < double(count));
        box.leaf = count == 1 || (count <= MAX_LEAF && split_is_worse);
        if (box.leaf) return;
        if (depth >= MAX_SAH_DEPTH || box.row < 0)  // no usable cost (broken vertices): halve
            box.row = box.start + count / 2 - 1;
        const int32_t* id = ids[box.axis].data();
        for (int64_t r = box.start; r < box.end; r++) on_left[id[r]] = r <= box.row;
    }

    void partition(const Box& box, int axis) {
        int32_t* id = ids[axis].data();
        int32_t* other = scratch[axis].data() + box.start;
        int64_t left = box.start, n_right = 0;
        for (int64_t r = box.start; r < box.end; r++) {
            int32_t t = id[r];
            if (on_left[t]) id[left++] = t;
            else other[n_right++] = t;
        }
        std::copy(other, other + n_right, id + left);
    }
};

}  // namespace

void set_error(const char* message) {
    std::snprintf(error_text, sizeof error_text, "%s", message);
}

RT_API const char* rt_error() { return error_text; }

// Identifies the source code this library was built from; see raytracer/native.py.
RT_API const char* rt_source_id() { return RT_SOURCE_ID; }

// Build the tree. Node arrays need room for 2 * n nodes, `order` for n triangles.
// Returns the number of nodes, or -1 on failure.
RT_API int64_t rt_build_bvh(const float* v0, const float* v1, const float* v2, int64_t n,
                            float* bbox_min, float* bbox_max, int32_t* left, int32_t* right,
                            int32_t* tri_start, int32_t* tri_end, int32_t* order, int threads) try {
    if (n < 1) throw std::runtime_error("no triangles");
    if (n > INT32_MAX / 2) throw std::runtime_error("too many triangles");
    Pool pool(threads);
    Builder b;
    b.n = n;
    b.tri.resize(n);
    b.on_left.resize(n);
    for (int axis = 0; axis < 3; axis++) {
        b.ids[axis].resize(n);
        b.scratch[axis].resize(n);
        b.right[axis].resize(n);
    }

    Bounds all;
    for (int64_t i = 0; i < n; i++) {
        for (int k = 0; k < 3; k++) {
            double x = v0[3 * i + k], y = v1[3 * i + k], z = v2[3 * i + k];
            b.tri[i].lo[k] = std::min(std::min(x, y), z);
            b.tri[i].hi[k] = std::max(std::max(x, y), z);
        }
        all.grow(b.tri[i]);
    }
    double size = std::max({all.hi[0] - all.lo[0], all.hi[1] - all.lo[1], all.hi[2] - all.lo[2], 1e-30});
    for (auto& t : b.tri)
        for (int k = 0; k < 3; k++) {
            t.lo[k] = (t.lo[k] - all.lo[k]) / size;
            t.hi[k] = (t.hi[k] - all.lo[k]) / size;
        }

    std::vector<std::pair<double, int32_t>> keys[3];
    for (auto& k : keys) k.resize(n);
    pool.run(3, 1, [&](int64_t axis) {
        auto& key = keys[axis];
        for (int64_t i = 0; i < n; i++) {
            double c = (double(v0[3 * i + axis]) + v1[3 * i + axis] + v2[3 * i + axis]) / 3.0;
            key[i] = {c == c ? c : INF, (int32_t)i};  // NaN would break the sort
        }
        std::sort(key.begin(), key.end());
        for (int64_t i = 0; i < n; i++) b.ids[axis][i] = key[i].second;
        key = {};
    });

    std::vector<Box> level(1), next;
    level[0].start = 0;
    level[0].end = n;
    int64_t n_nodes = 0;
    for (int depth = 0; !level.empty(); depth++) {
        int64_t count = (int64_t)level.size();
        int64_t grain = count / (pool.size() * 8) + 1;
        pool.run(count * 3, grain, [&](int64_t i) { b.find_cut(level[i / 3], int(i % 3)); });
        pool.run(count, grain, [&](int64_t i) { b.decide(level[i], depth); });
        pool.run(count * 3, grain, [&](int64_t i) {
            if (!level[i / 3].leaf) b.partition(level[i / 3], int(i % 3));
        });

        // Record this level. Children go on the next one, left and right side by side.
        next.clear();
        for (int64_t i = 0; i < count; i++) {
            const Box& box = level[i];
            int64_t node = n_nodes + i;
            for (int k = 0; k < 3; k++) {
                bbox_min[3 * node + k] = float(box.bounds.lo[k] * size + all.lo[k] - BOX_PADDING);
                bbox_max[3 * node + k] = float(box.bounds.hi[k] * size + all.lo[k] + BOX_PADDING);
            }
            left[node]      = box.leaf ? -1 : int32_t(n_nodes + count + (int64_t)next.size());
            right[node]     = box.leaf ? -1 : left[node] + 1;
            tri_start[node] = box.leaf ? (int32_t)box.start : 0;
            tri_end[node]   = box.leaf ? (int32_t)box.end : 0;
            if (!box.leaf) {
                Box child;
                child.start = box.start;
                child.end = box.row + 1;
                next.push_back(child);
                child.start = box.row + 1;
                child.end = box.end;
                next.push_back(child);
            }
        }
        n_nodes += count;
        level.swap(next);
    }
    std::copy(b.ids[0].begin(), b.ids[0].end(), order);
    return n_nodes;
} catch (const std::exception& e) {
    set_error(e.what());
    return -1;
}
