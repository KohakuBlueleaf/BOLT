// The flat arrays the device walk reads and writes (private to frontend/triangles/optix): plain
// structures of the region's content, of the cell's entry locator and of the walks' lines, read
// by the host side (walk_host.cpp) and the device side (walk_kernel.cu) alike.
#pragma once
#include <cstdint>
#include "bolt/core/real.hpp"

namespace bolt::device_walk {

    struct V2 {
        Real x, y;
    };
    struct V3 {
        Real x, y, z;
    };

    // A face of the region: its plane (ray_exit, coords, point), its frame and position grid (the
    // locator), and where its grid cells' lists of entry pieces start.
    struct Face {
        V3 origin, eu, ev, normal;
        V3 t1, t2, m;
        V2 lo, hi;
        int nu, nv;
        int cell_first;
    };

    // Piece flags.
    constexpr int TWO_SIDED = 1, BACK_ACROSS = 2, TRIANGLE_TWO_SIDED = 4;
    // The surfaces the device walks (surface_event.hpp, SurfaceKind): a Lambert one, a mirror, a smooth dielectric.
    constexpr int LAMBERT = 0, MIRROR = 1, GLASS = 2;
    // The most lines an event of those surfaces draws (a smooth dielectric's two ray lines and its field-law line).
    constexpr int MAX_CHILDREN = 3;
    // The room of the first walk's stack of pending lines, a thread's own (walk_entries): an in-entry whose walk
    // outgrows it is walked again from the start with a deeper stack (device_walks).
    constexpr int LOCAL_PENDING = 4;
    // The room of a thread's stack of the tree's nodes (the host refuses a tree whose walk needs more).
    constexpr int TREE_STACK = 64;

    // A piece of the region in the cell's frame (frontend/triangles/ownership.hpp, Piece).
    struct Piece {
        V3 p0, p1, p2;
        V3 t1, t2, m;
        V2 s0, s1, s2;
        int plane, face, material, flags;
        // The piece's triangle's shading normals (Shade), or -1 for a flat triangle.
        int shade;
    };

    // A smooth triangle of the scene (the scene's frame): its corners and its vertex normals, which the
    // shading normal at a point interpolates (surface_event.cpp, shading_normal_at).
    struct Shade {
        V3 p0, p1, p2;
        V3 n0, n1, n2;
    };

    // A node of the region's tree (piece_tree.hpp).
    struct Node {
        V3 lo, hi;
        int first, count, second;
    };

    // A material as the walk reads it: its kind (LAMBERT, MIRROR, GLASS), its base colour, and a smooth
    // dielectric's index and attenuation.
    struct Material {
        V3 rho, attenuation;
        Real ior;
        int kind;
    };

    // An entry piece of the cell (locator): its polygons and its groups of entries.
    struct EntryPiece {
        int polygon_first, polygon_count;
        int in_first, out_first;
    };

    // A starting line (field_start_lines).
    struct StartLine {
        V3 origin, direction;
        V2 st;
        Real weight;
        int face;
        std::uint64_t key;
    };

    // An exit as the device writes it: the entry's own order is `seq`.
    struct Exit {
        V3 direction, weight;
        V2 st;
        Real start, reach;
        std::uint64_t key;
        // `tier`: the walk that wrote it (0 the first; an in-entry walked again keeps its last walk's only).
        int entry, seq, out, face, field_law, tier;
    };

    // The ledgers of an in-entry.
    struct Ledger {
        V3 absorbed, cut, lost, unresolved;
        long long answers, events, draws;
        int exits;
    };

    // One cell as the kernel reads it: device pointers into the run's arrays (indices inside are the cell's own).
    struct Cell {
        const Face* faces;
        int face_count, K;
        const Piece* pieces;
        const int* in_face_start;  // face_count + 1
        const int* in_face;
        const Node* nodes;
        int node_count;
        const int* members;
        const Material* materials;
        const Shade* shades;
        // The cell's frame's origin in the scene's.
        V3 origin;
        // The locator: by face grid cell, its entry pieces.
        const int* cell_start;
        const int* cell_pieces;
        const EntryPiece* entry_pieces;
        const int* polygon_start;  // polygon_count + 1
        const V2* vertices;
    };

    // A line of a walk waiting on a thread's stack (build_field.cpp, Pending).
    struct Pending {
        V3 origin, direction, weight;
        V2 st;
        std::uint64_t key;
        // ENTER: the face; LEAVE: the piece left and its side, and the chain of glass events it has had.
        int face, piece, events, chain;
        bool enter, back, mixed, one_line;
    };

    // One launch: every in-entry of every cell (numbered run-wide), its lines, and what the walks write.
    struct Run {
        const Cell* cells;
        const int* cell_of_entry;
        int entries, max_events;
        Real cut_weight, entry_settle;
        // The numerics of the surfaces: the glass chain's budget, the shading normal's bend and raise.
        int chain_budget;
        Real bend_cosine, raise_fraction, raise_height;
        // The walk: `tier` 0 walks every in-entry with a thread's own stack (LOCAL_PENDING); a later tier walks
        // the `walked` in-entries of `list` again, each with `room` pending lines of `stacks`. An in-entry whose
        // walk outgrows its stack stops and is put on `overflow` (`overflowed` of them).
        int tier, walked, room;
        const int* list;
        Pending* stacks;
        int* overflow;
        unsigned int* overflowed;
        const StartLine* lines;
        const int* line_start;  // entries + 1, run-wide line numbers
        Exit* exits;
        unsigned long long* exit_count;
        unsigned long long exit_capacity;
        int* exits_after;
        V3* landed_after;
        Ledger* ledgers;
    };

    // The device and the walks' kernel as it runs there: SMs, the limits of an SM, the kernel's own use and
    // the blocks of `block` threads that an SM holds at once.
    struct Facts {
        int sms, threads_per_sm, registers_per_sm, warp, block, blocks_per_sm, registers_per_thread;
        long local_bytes_per_thread;
    };
    Facts facts();

    // Loads the walks' kernel on the device (the runtime loads a kernel at its first launch otherwise).
    void load_walks();

    // Launches the run's walk (tier 0: every in-entry; a later tier: the listed ones), one thread an in-entry, on
    // `stream` (a cudaStream_t, or null).
    void launch_walks(const Run& run, void* stream);

}  // namespace bolt::device_walk
