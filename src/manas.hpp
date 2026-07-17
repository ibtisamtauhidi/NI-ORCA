#ifndef MANAS_HPP
#define MANAS_HPP

#include "ORCA.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <omp.h>
#include <unordered_map>
#include "flat_hash_map.hpp"

namespace orca {

struct CacheLocalMap {
    static const int SIZE = 8192;
    static const int MASK = SIZE - 1;
    struct Entry {
        int key;
        int value;
    };
    Entry table[SIZE];

    CacheLocalMap() {
        for (int i = 0; i < SIZE; i++) {
            table[i].key = -1;
            table[i].value = 0;
        }
    }

    CacheLocalMap(const CacheLocalMap&) = delete;
    CacheLocalMap& operator=(const CacheLocalMap&) = delete;

    inline void insert_or_increment(int key, int* common_list, int& nc, int* fallback_array, bool& use_fallback) {
        if (use_fallback) {
            if (fallback_array[key] == 0) {
                common_list[nc++] = key;
            }
            fallback_array[key]++;
            return;
        }

        int h = key & MASK;
        int steps = 0;
        while (true) {
            if (table[h].key == key) {
                table[h].value++;
                return;
            }
            if (table[h].key == -1) {
                table[h].key = key;
                table[h].value = 1;
                common_list[nc++] = key;
                if (nc > SIZE * 0.7) {
                    use_fallback = true;
                    for (int i = 0; i < nc; i++) {
                        int k = common_list[i];
                        int th = k & MASK;
                        while (table[th].key != k) {
                            th = (th + 1) & MASK;
                        }
                        fallback_array[k] = table[th].value;
                        table[th].key = -1;
                        table[th].value = 0;
                    }
                }
                return;
            }
            h = (h + 1) & MASK;
            steps++;
            if (steps > 128) {
                use_fallback = true;
                for (int i = 0; i < nc; i++) {
                    int k = common_list[i];
                    int th = k & MASK;
                    while (table[th].key != k) {
                        th = (th + 1) & MASK;
                    }
                    fallback_array[k] = table[th].value;
                    table[th].key = -1;
                    table[th].value = 0;
                }
                if (fallback_array[key] == 0) {
                    common_list[nc++] = key;
                }
                fallback_array[key]++;
                return;
            }
        }
    }

    inline int get(int key, const int* fallback_array, bool use_fallback) const {
        if (use_fallback) {
            return fallback_array[key];
        }
        int h = key & MASK;
        while (true) {
            if (table[h].key == key) {
                return table[h].value;
            }
            if (table[h].key == -1) {
                return 0;
            }
            h = (h + 1) & MASK;
        }
    }

    inline void clear(const int* common_list, int nc, int* fallback_array, bool use_fallback) {
        if (use_fallback) {
            for (int i = 0; i < nc; i++) {
                fallback_array[common_list[i]] = 0;
            }
            return;
        }
        for (int i = 0; i < nc; i++) {
            int key = common_list[i];
            int h = key & MASK;
            while (table[h].key != key) {
                h = (h + 1) & MASK;
            }
            table[h].key = -1;
            table[h].value = 0;
        }
    }
};

template <Parallelism PAR, C4Strategy C4_STRAT, MapType COMMON_MAP, AllocMode COMMON_ALLOC>
class MANAS : public ORCA {
public:
    void orbit_count() override {
        std::chrono::time_point<std::chrono::system_clock> start, end;
        start = std::chrono::system_clock::now();

        int *tri = (int*)calloc(m, sizeof(int));
        
        if constexpr (PAR == Parallelism::OMP) {
            // Adaptive loop scheduling based on m
            #pragma omp parallel for schedule(runtime) if(m > 150000)
            for (int i = 0; i < m; i++) count_triangles(i, tri);
        } else {
            for (int i = 0; i < m; i++) count_triangles(i, tri);
        }

        end = std::chrono::system_clock::now();
        std::chrono::duration<double> elapsed_seconds = end - start;
        std::cerr << "stage 1 finished in " << elapsed_seconds.count() << "s" << std::endl;
        start = std::chrono::system_clock::now();

        // 4-Cycle counting
        int64* C4_seq = nullptr;
        std::atomic<int64_t>* C4_omp = nullptr;

        if constexpr (PAR == Parallelism::SEQ) {
            C4_seq = (int64*)calloc(n, sizeof(int64));
            count_c4_seq(C4_seq);
        } else {
            C4_omp = new std::atomic<int64_t>[n]();
            count_c4_omp(C4_omp);
        }

        end = std::chrono::system_clock::now();
        elapsed_seconds = end - start;
        std::cerr << "stage 2 finished in " << elapsed_seconds.count() << "s" << std::endl;
        start = std::chrono::system_clock::now();

        // Orbit counting
        if constexpr (PAR == Parallelism::OMP) {
            if constexpr (COMMON_ALLOC == AllocMode::THREAD) {
                #pragma omp parallel
                {
                    auto common_ptr = create_common_map();
                    int *common_list = (int*)malloc(n * sizeof(int));
                    int *fallback_array = nullptr;
                    if constexpr (COMMON_MAP == MapType::ARRAY) {
                        fallback_array = (int*)calloc(n, sizeof(int));
                    }
                    bool *is_neighbor_of_x = (bool*)calloc(n, sizeof(bool));
                    
                    int K = std::min(n, 16384);

                    #pragma omp for schedule(dynamic, 1) nowait
                    for (int x = 0; x < K; x++) {
                        for (int nx = 0; nx < deg[x]; nx++) {
                            is_neighbor_of_x[adj[row_ptr[x] + nx]] = true;
                        }
                        
                        int64 f_14 = C4_omp[x].load(std::memory_order_relaxed);
                        count_orbits_for_x(x, tri, common_ptr, common_list, f_14, fallback_array, is_neighbor_of_x);
                        
                        for (int nx = 0; nx < deg[x]; nx++) {
                            is_neighbor_of_x[adj[row_ptr[x] + nx]] = false;
                        }
                    }

                    #pragma omp for schedule(dynamic, 1024)
                    for (int x = K; x < n; x++) {
                        for (int nx = 0; nx < deg[x]; nx++) {
                            is_neighbor_of_x[adj[row_ptr[x] + nx]] = true;
                        }
                        
                        int64 f_14 = C4_omp[x].load(std::memory_order_relaxed);
                        count_orbits_for_x(x, tri, common_ptr, common_list, f_14, fallback_array, is_neighbor_of_x);
                        
                        for (int nx = 0; nx < deg[x]; nx++) {
                            is_neighbor_of_x[adj[row_ptr[x] + nx]] = false;
                        }
                    }
                    
                    free_common_map(common_ptr);
                    free(common_list);
                    if (fallback_array) free(fallback_array);
                    free(is_neighbor_of_x);
                }
            } else {
                #pragma omp parallel
                {
                    int K = std::min(n, 16384);
                    #pragma omp for schedule(dynamic, 1) nowait
                    for (int x = 0; x < K; x++) {
                        auto common_ptr = create_common_map();
                        int *common_list = (int*)malloc(n * sizeof(int));
                        int *fallback_array = nullptr;
                        if constexpr (COMMON_MAP == MapType::ARRAY) {
                            fallback_array = (int*)calloc(n, sizeof(int));
                        }
                        bool *is_neighbor_of_x = (bool*)calloc(n, sizeof(bool));
                        
                        for (int nx = 0; nx < deg[x]; nx++) {
                            is_neighbor_of_x[adj[row_ptr[x] + nx]] = true;
                        }
                        
                        int64 f_14 = C4_omp[x].load(std::memory_order_relaxed);
                        count_orbits_for_x(x, tri, common_ptr, common_list, f_14, fallback_array, is_neighbor_of_x);
                        
                        for (int nx = 0; nx < deg[x]; nx++) {
                            is_neighbor_of_x[adj[row_ptr[x] + nx]] = false;
                        }
                        
                        free_common_map(common_ptr);
                        free(common_list);
                        if (fallback_array) free(fallback_array);
                        free(is_neighbor_of_x);
                    }
                    
                    #pragma omp for schedule(dynamic, 1024)
                    for (int x = K; x < n; x++) {
                        auto common_ptr = create_common_map();
                        int *common_list = (int*)malloc(n * sizeof(int));
                        int *fallback_array = nullptr;
                        if constexpr (COMMON_MAP == MapType::ARRAY) {
                            fallback_array = (int*)calloc(n, sizeof(int));
                        }
                        bool *is_neighbor_of_x = (bool*)calloc(n, sizeof(bool));
                        
                        for (int nx = 0; nx < deg[x]; nx++) {
                            is_neighbor_of_x[adj[row_ptr[x] + nx]] = true;
                        }
                        
                        int64 f_14 = C4_omp[x].load(std::memory_order_relaxed);
                        count_orbits_for_x(x, tri, common_ptr, common_list, f_14, fallback_array, is_neighbor_of_x);
                        
                        for (int nx = 0; nx < deg[x]; nx++) {
                            is_neighbor_of_x[adj[row_ptr[x] + nx]] = false;
                        }
                        
                        free_common_map(common_ptr);
                        free(common_list);
                        if (fallback_array) free(fallback_array);
                        free(is_neighbor_of_x);
                    }
                }
            }
        } else {
            // Sequence mode
            auto common_ptr = create_common_map();
            int *common_list = (int*)malloc(n * sizeof(int));
            int *fallback_array = nullptr;
            if constexpr (COMMON_MAP == MapType::ARRAY) {
                fallback_array = (int*)calloc(n, sizeof(int));
            }
            bool *is_neighbor_of_x = (bool*)calloc(n, sizeof(bool));
            
            for (int x = 0; x < n; x++) {
                for (int nx = 0; nx < deg[x]; nx++) {
                    is_neighbor_of_x[adj[row_ptr[x] + nx]] = true;
                }
                
                int64 f_14 = C4_seq[x];
                count_orbits_for_x(x, tri, common_ptr, common_list, f_14, fallback_array, is_neighbor_of_x);
                
                for (int nx = 0; nx < deg[x]; nx++) {
                    is_neighbor_of_x[adj[row_ptr[x] + nx]] = false;
                }
            }
            
            free_common_map(common_ptr);
            free(common_list);
            if (fallback_array) free(fallback_array);
            free(is_neighbor_of_x);
        }

        end = std::chrono::system_clock::now();
        elapsed_seconds = end - start;
        std::cerr << "stage 3 finished in " << elapsed_seconds.count() << "s" << std::endl;

        free(tri);
        if (C4_seq) free(C4_seq);
        if (C4_omp) delete[] C4_omp;
    }

private:
    // Custom inline fast adjacency check bypassing std::function virtual call overhead
    inline bool is_adjacent(int u, int v) const {
        if (adj_matrix) {
            return adj_matrix[((int64)u * n + v) / adj_chunk] & (1 << (((int64)u * n + v) % adj_chunk));
        } else {
            int low = row_ptr[u];
            int high = row_ptr[u] + deg[u] - 1;
            while (low <= high) {
                int mid = low + (high - low) / 2;
                if (adj[mid] == v) return true;
                if (adj[mid] < v) low = mid + 1;
                else high = mid - 1;
            }
            return false;
        }
    }

    // Branch-based pointer-advancing intersection logic (more predictable for Zen 3 and easier to optimize)
    void count_triangles(int i, int* tri) {
        int x = edges[i].a, y = edges[i].b;
        const int* __restrict adj_x = adj + row_ptr[x];
        const int* __restrict adj_y = adj + row_ptr[y];
        int deg_x = deg[x], deg_y = deg[y];
        int xi = 0, yi = 0;
        int count = 0;
        while (xi < deg_x && yi < deg_y) {
            if (adj_x[xi] == adj_y[yi]) {
                count++;
                xi++;
                yi++;
            } else if (adj_x[xi] < adj_y[yi]) {
                xi++;
            } else {
                yi++;
            }
        }
        tri[i] = count;
    }

    void count_c4_seq(int64* C4) {
        int *neigh = (int*)malloc(d_max * sizeof(int));
        bool *is_neighbor_of_x = (bool*)calloc(n, sizeof(bool));
        int nn;
        for (int x = 0; x < n; x++) {
            for (int nx = 0; nx < deg[x]; nx++) {
                is_neighbor_of_x[adj[row_ptr[x] + nx]] = true;
            }

            for (int nx = 0; nx < deg[x]; nx++) {
                int y = adj[row_ptr[x] + nx];
                if (y >= x) break;
                nn = 0;
                for (int ny = 0; ny < deg[y]; ny++) {
                    int z = adj[row_ptr[y] + ny];
                    if (z >= y) break;
                    if (!is_neighbor_of_x[z]) continue;
                    neigh[nn++] = z;
                }
                for (int i = 0; i < nn; i++) {
                    int z = neigh[i];
                    for (int j = i + 1; j < nn; j++) {
                        int zz = neigh[j];
                        if (is_adjacent(z, zz)) {
                            C4[x]++; C4[y]++; C4[z]++; C4[zz]++;
                        }
                    }
                }
            }

            for (int nx = 0; nx < deg[x]; nx++) {
                is_neighbor_of_x[adj[row_ptr[x] + nx]] = false;
            }
        }
        free(neigh);
        free(is_neighbor_of_x);
    }

    void count_c4_omp(std::atomic<int64_t>* C4) {
        int num_threads = omp_get_max_threads();
        (void)num_threads;
        
        if constexpr (C4_STRAT == C4Strategy::LOCAL_ARRAY) {
            #pragma omp parallel
            {
                int64_t *localC4 = (int64_t*)calloc(n, sizeof(int64_t));
                int *neigh = (int*)malloc(d_max * sizeof(int));
                
                #pragma omp for schedule(runtime)
                for (int x = 0; x < n; x++) {
                    for (int nx = 0; nx < deg[x]; nx++) {
                        int y = adj[row_ptr[x] + nx];
                        if (y >= x) break;
                        int nn = 0;
                        for (int ny = 0; ny < deg[y]; ny++) {
                            int z = adj[row_ptr[y] + ny];
                            if (z >= y) break;
                            if (!is_adjacent(x, z)) continue;
                            neigh[nn++] = z;
                        }
                        for (int i = 0; i < nn; i++) {
                            int z = neigh[i];
                            for (int j = i + 1; j < nn; j++) {
                                int zz = neigh[j];
                                if (is_adjacent(z, zz)) {
                                    localC4[x]++;
                                    localC4[y]++;
                                    localC4[z]++;
                                    localC4[zz]++;
                                }
                            }
                        }
                    }
                }
                
                for (int i = 0; i < n; i++) {
                    if (localC4[i] > 0) {
                        C4[i].fetch_add(localC4[i], std::memory_order_relaxed);
                    }
                }
                
                free(localC4);
                free(neigh);
            }
        } else if constexpr (C4_STRAT == C4Strategy::LOCAL_FHM) {
            #pragma omp parallel
            {
                ska::flat_hash_map<int, int64_t>* localC4 = new ska::flat_hash_map<int, int64_t>();
                int *neigh = (int*)malloc(d_max * sizeof(int));
                bool *is_neighbor_of_x = (bool*)calloc(n, sizeof(bool));
                
                #pragma omp for schedule(runtime)
                for (int x = 0; x < n; x++) {
                    for (int nx = 0; nx < deg[x]; nx++) {
                        is_neighbor_of_x[adj[row_ptr[x] + nx]] = true;
                    }
                    
                    for (int nx = 0; nx < deg[x]; nx++) {
                        int y = adj[row_ptr[x] + nx];
                        if (y >= x) break;
                        int nn = 0;
                        for (int ny = 0; ny < deg[y]; ny++) {
                            int z = adj[row_ptr[y] + ny];
                            if (z >= y) break;
                            if (!is_neighbor_of_x[z]) continue;
                            neigh[nn++] = z;
                        }
                        for (int i = 0; i < nn; i++) {
                            int z = neigh[i];
                            for (int j = i + 1; j < nn; j++) {
                                int zz = neigh[j];
                                if (is_adjacent(z, zz)) {
                                    (*localC4)[x]++;
                                    (*localC4)[y]++;
                                    (*localC4)[z]++;
                                    (*localC4)[zz]++;
                                }
                            }
                        }
                    }
                    
                    for (int nx = 0; nx < deg[x]; nx++) {
                        is_neighbor_of_x[adj[row_ptr[x] + nx]] = false;
                    }
                }
                
                for (const auto& pair : *localC4) {
                    C4[pair.first].fetch_add(pair.second, std::memory_order_relaxed);
                }
                delete localC4;
                free(neigh);
                free(is_neighbor_of_x);
            }
        } else if constexpr (C4_STRAT == C4Strategy::LOCAL_UOM) {
            #pragma omp parallel
            {
                std::unordered_map<int, int64_t>* localC4 = new std::unordered_map<int, int64_t>();
                int *neigh = (int*)malloc(d_max * sizeof(int));
                bool *is_neighbor_of_x = (bool*)calloc(n, sizeof(bool));
                
                #pragma omp for schedule(runtime)
                for (int x = 0; x < n; x++) {
                    for (int nx = 0; nx < deg[x]; nx++) {
                        is_neighbor_of_x[adj[row_ptr[x] + nx]] = true;
                    }
                    
                    for (int nx = 0; nx < deg[x]; nx++) {
                        int y = adj[row_ptr[x] + nx];
                        if (y >= x) break;
                        int nn = 0;
                        for (int ny = 0; ny < deg[y]; ny++) {
                            int z = adj[row_ptr[y] + ny];
                            if (z >= y) break;
                            if (!is_neighbor_of_x[z]) continue;
                            neigh[nn++] = z;
                        }
                        for (int i = 0; i < nn; i++) {
                            int z = neigh[i];
                            for (int j = i + 1; j < nn; j++) {
                                int zz = neigh[j];
                                if (is_adjacent(z, zz)) {
                                    (*localC4)[x]++;
                                    (*localC4)[y]++;
                                    (*localC4)[z]++;
                                    (*localC4)[zz]++;
                                }
                            }
                        }
                    }
                    
                    for (int nx = 0; nx < deg[x]; nx++) {
                        is_neighbor_of_x[adj[row_ptr[x] + nx]] = false;
                    }
                }
                
                for (const auto& pair : *localC4) {
                    C4[pair.first].fetch_add(pair.second, std::memory_order_relaxed);
                }
                delete localC4;
                free(neigh);
                free(is_neighbor_of_x);
            }
        }
    }

    auto create_common_map() {
        if constexpr (COMMON_MAP == MapType::FHM) return new ska::flat_hash_map<int, int>();
        else if constexpr (COMMON_MAP == MapType::UOM) return new std::unordered_map<int, int>();
        else if constexpr (COMMON_MAP == MapType::ARRAY) return new CacheLocalMap();
    }

    template <typename T>
    void free_common_map(T ptr) {
        delete ptr;
    }

    template <typename CommonPtr>
    inline void count_orbits_for_x(int x, int* tri, CommonPtr common, int* common_list, int64 f_14, int* fallback_array, bool* is_neighbor_of_x) {
        int nc = 0;
        int64 f_12_14 = 0, f_10_13 = 0, f_13_14 = 0, f_11_13 = 0, f_7_11 = 0, f_5_8 = 0, f_6_9 = 0, f_9_12 = 0, f_4_8 = 0, f_8_12 = 0;
        bool use_fallback = false;
        (void)use_fallback;

        orbit[x][0] = deg[x];
        // x - middle node
        for (int nx1 = 0; nx1 < deg[x]; nx1++) {
            int y = inc[row_ptr[x] + nx1].first, ey = inc[row_ptr[x] + nx1].second;
            for (int ny = 0; ny < deg[y]; ny++) {
                int z = inc[row_ptr[y] + ny].first, ez = inc[row_ptr[y] + ny].second;
                if (is_neighbor_of_x[z]) { // triangle
                    if (z < y) {
                        f_12_14 += tri[ez] - 1;
                        f_10_13 += (deg[y] - 1 - tri[ez]) + (deg[z] - 1 - tri[ez]);
                    }
                } else {
                    if constexpr (COMMON_MAP == MapType::ARRAY) {
                        common->insert_or_increment(z, common_list, nc, fallback_array, use_fallback);
                    } else {
                        if ((*common)[z] == 0) common_list[nc++] = z;
                        (*common)[z]++;
                    }
                }
            }
            for (int nx2 = nx1 + 1; nx2 < deg[x]; nx2++) {
                int z = inc[row_ptr[x] + nx2].first, ez = inc[row_ptr[x] + nx2].second;
                if (is_adjacent(y, z)) { // triangle
                    orbit[x][3]++;
                    f_13_14 += (tri[ey] - 1) + (tri[ez] - 1);
                    f_11_13 += (deg[x] - 1 - tri[ey]) + (deg[x] - 1 - tri[ez]);
                } else { // path
                    orbit[x][2]++;
                    f_7_11 += (deg[x] - 1 - tri[ey] - 1) + (deg[x] - 1 - tri[ez] - 1);
                    f_5_8 += (deg[y] - 1 - tri[ey]) + (deg[z] - 1 - tri[ez]);
                }
            }
        }
        // x - side node
        for (int nx1 = 0; nx1 < deg[x]; nx1++) {
            int y = inc[row_ptr[x] + nx1].first, ey = inc[row_ptr[x] + nx1].second;
            for (int ny = 0; ny < deg[y]; ny++) {
                int z = inc[row_ptr[y] + ny].first, ez = inc[row_ptr[y] + ny].second;
                if (x == z) continue;
                if (!is_neighbor_of_x[z]) { // path
                    orbit[x][1]++;
                    f_6_9 += (deg[y] - 1 - tri[ey] - 1);
                    f_9_12 += tri[ez];
                    f_4_8 += (deg[z] - 1 - tri[ez]);
                    if constexpr (COMMON_MAP == MapType::ARRAY) {
                        f_8_12 += (common->get(z, fallback_array, use_fallback) - 1);
                    } else {
                        f_8_12 += ((*common)[z] - 1);
                    }
                }
            }
        }

        solve_equations(x, f_14, f_13_14, f_12_14, f_11_13, f_10_13, f_9_12, f_8_12, f_7_11, f_6_9, f_5_8, f_4_8);

        // Transform induced counts to non-induced counts
        int64 I_4 = orbit[x][4];
        int64 I_5 = orbit[x][5];
        int64 I_6 = orbit[x][6];
        int64 I_7 = orbit[x][7];
        int64 I_8 = orbit[x][8];
        int64 I_9 = orbit[x][9];
        int64 I_10 = orbit[x][10];
        int64 I_11 = orbit[x][11];
        int64 I_12 = orbit[x][12];
        int64 I_13 = orbit[x][13];
        int64 I_14 = orbit[x][14];
        
        orbit[x][14] = I_14;
        orbit[x][13] = I_13 + 3 * I_14;
        orbit[x][12] = I_12 + 3 * I_14;
        orbit[x][11] = I_11 + 2 * I_13 + 3 * I_14;
        orbit[x][10] = I_10 + 2 * I_12 + 2 * I_13 + 6 * I_14;
        orbit[x][9] = I_9 + 2 * I_12 + 3 * I_14;
        orbit[x][8] = I_8 + I_12 + I_13 + 3 * I_14;
        orbit[x][7] = I_7 + I_11 + I_13 + I_14;
        orbit[x][6] = I_6 + I_9 + I_10 + 2 * I_12 + I_13 + 3 * I_14;
        orbit[x][5] = I_5 + 2 * I_8 + I_10 + 2 * I_11 + 2 * I_12 + 4 * I_13 + 6 * I_14;
        orbit[x][4] = I_4 + 2 * I_8 + 2 * I_9 + I_10 + 4 * I_12 + 2 * I_13 + 6 * I_14;

        // 3-node non-induced counts
        orbit[x][2] += orbit[x][3];
        orbit[x][1] += 2 * orbit[x][3];

        if constexpr (COMMON_MAP == MapType::ARRAY) {
            common->clear(common_list, nc, fallback_array, use_fallback);
        } else {
            for (int i = 0; i < nc; i++) {
                (*common)[common_list[i]] = 0;
            }
        }
    }
};

} // namespace orca

#endif // MANAS_HPP
