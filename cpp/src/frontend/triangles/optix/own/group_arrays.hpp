// What the plane grouping's kernels read and write (private to frontend/triangles/optix/own).
//
// THE RULE (plane_groups): in the triangles' order, a triangle not yet taken opens a group and takes every later one
// that is in its plane. So triangle j belongs to the smallest leader that takes it, and leads if none does. In rounds:
// j looks for the smallest i < j that takes it and is not itself taken; a leader takes j, an undecided one makes j
// wait, none makes j a leader.
//
// The candidates: the triangles by the cell of their normal in a grid (a cell's `m` is its first member's normal),
// then by the bin of their first corner's offset along m, then by their number.
#pragma once

#include <cstddef>
#include <cstdint>

#include "bolt/core/real.hpp"

namespace bolt::device_group {

    constexpr int LEADS = -1, UNDECIDED = -2;  // of state[j]; j's leader's number once taken
    constexpr int NEIGHBOURS = 27 + 64;        // the cells a cell's triangles can be taken from

    struct Arrays {
        const Real* corners;  // 9 a triangle
        Real* normals;        // 3 a triangle
        std::uint64_t* keys;  // by triangle, its cell's three grid numbers
        int* cell_of;         // by triangle
        std::uint64_t* cell_key;
        int* cell_first;         // the first member (the smallest number)
        Real* spread;            // the largest |normal - m| of the cell's members
        std::uint64_t* run_key;  // by run, (cell, bin), ascending
        int* run_start;          // by run, its first entry; one more at the end
        int* entries;            // the triangles by (cell, bin, number)
        // By triangle: the smallest one that could take it when last looked for (-1: not looked for). A taken
        // triangle stays taken, so no smaller one can take it later.
        int* from;
        int* near;  // NEIGHBOURS a cell
        int* near_count;
        int* state;
        Real grid, tolerance, least_dot, diagonal;
        int triangles, cells, runs;
    };

    // Each triangle's normal and its cell's key; order[i] = i.
    void normals_and_keys(const Arrays& in, int* order);
    // Of the triangles sorted by key (stable): cell_of, cell_key, cell_first; returns the number of cells.
    int number_cells(const Arrays& in, const std::uint64_t* sorted_keys, const int* sorted, int* scratch);
    void spreads(const Arrays& in);
    // By triangle, (cell, bin of its offset); order[i] = i.
    void bin_keys(const Arrays& in, std::uint64_t* keys, int* order);
    // Of the entries sorted by (cell, bin): run_key, run_start; returns the number of runs.
    int number_runs(const Arrays& in, const std::uint64_t* sorted_keys, int* scratch);
    void neighbours(const Arrays& in);
    // One round over `open[0 .. count)`: the states decided, the still undecided written to `next`, their number
    // returned.
    int round(const Arrays& in, const int* open, int count, int* next, int* counter);
    void open_all(int* open, int count);
    // group[j]: the number, in the leaders' order, of j's leader.
    void number_groups(const Arrays& in, int* scratch, int* group);

    // The stable sort of (key, value) pairs; `temporary` of sort_bytes(count) bytes.
    std::size_t sort_bytes(int count);
    void sort_pairs(void* temporary, std::size_t bytes, const std::uint64_t* keys, std::uint64_t* sorted_keys,
                    const int* values, int* sorted_values, int count);
    std::size_t scan_bytes(int count);
    // The scans of number_cells, number_runs and number_groups use this.
    void set_scan_space(void* temporary, std::size_t bytes);

}  // namespace bolt::device_group
