// The read on unified cells (docs/implementation.md 7.1): from the solved field to a
// pixel. A camera line carrying radiance is carried from cell to cell; at an event it
// takes the emission, the direct light by connection, goes on along the event's ray
// lines, and takes the event's field part either as a lattice of lines (each carried on,
// reading the field where the boundary rule of section 7 allows and going on as a ray
// where it does not) or as the event's row times the solution (a cell's choice). The
// read knows the cells only as unified cells: no scene, no kind, no albedo.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/connect.hpp"
#include "bolt/backend/read/inputs.hpp"
#include "bolt/backend/read/stats.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    // How a cell's event gives its field part: by the lattice of lines (every cell has
    // it) or by its row times the solution (a cell whose row points only at private
    // unknowns or products, or any row where `bare_rows` is set).
    enum class ReadMode { LINES, ROW };

    // The counts and the choices of a read: no default but e.
    struct ReadOptions {
        // The boundary between field and rays (section 7): 0 never reads (path tracing
        // through the cells), infinity reads at the first face (the bare field). The
        // default 0.02 is the fraction of the reader's own light at which a bin's outline
        // is not seen on the hand-written rooms (the knob stays).
        Real e = 0.02;
        // The lattice of lines at a camera event is g x g; the lattice of points a
        // source at a camera event is g_direct x g_direct.
        int g = 0, g_direct = 0;
        // A path is cut after this many events and this many answers.
        int max_events = 0, max_steps = 0;
        // The run's key of the random numbers.
        std::uint64_t stream = 0;
        // By cell: its mode (empty: LINES everywhere).
        std::vector<ReadMode> mode;
        // A row on in-entries is the bare field at the surface itself (t = 0): taken
        // only when this is set (the diagnostic).
        bool bare_rows = false;
        // The short cut (off by default): a line that has read the field is not carried
        // on as a ray-only line where `ReadInputs::never_mixed_landed` says no never-mixed
        // light lands on the entry it read (it equals the general path within noise).
        bool skip_ray_only = false;
    };

    class Reader {
    public:
        // The carrier's cells and `inputs.scene`, the assembly of those same cells in the
        // same order, must outlive the reader.
        Reader(const Carrier& carrier, const ReadInputs& inputs,
               const ReadOptions& options);

        // One sample of pixel (i, j) (the camera line through the pixel's centre); the
        // counts are added to *stats.
        Colour sample(const CarryCamera& camera, int i, int j, int s,
                      ReadStats* stats) const;

    private:
        struct Packet;
        struct Run;
        class RowSum;

        Colour run(Packet p, Run& r, bool bare) const;
        // Radiance of the field at an entry: flux over the cell's measure.
        Colour radiance(const std::vector<Colour>& field, int cell, bool in,
                        int local) const;
        bool counted(const Packet& p, int cell) const;
        bool field_carried(int cell) const;

        const Carrier& carrier_;
        ReadInputs in_;
        ReadOptions options_;
        Connector connector_;
        std::vector<std::unique_ptr<EntryLocator>> locators_;
        std::vector<std::vector<std::string>> product_names_;
        // The empty space's cell, or -1.
        int empty_ = -1;
        // Every source of the scene can be connected to: only then may a line read (the
        // emission it does not count beyond a read is taken by a connection).
        bool connectable_ = true;
    };

    struct ReadPicture {
        int width = 0, height = 0, samples = 0;
        // Per pixel (rows from the top) three channels: the mean of the samples and the
        // standard error of that mean.
        std::vector<Real> mean, error;
        ReadStats stats;
    };

    // `samples` samples a pixel through the centre of each, parallel over pixels. A
    // sample has its own keyed shift of every lattice; the samples are independent.
    ReadPicture read_render(const Reader& reader, const CarryCamera& camera,
                            int samples);

}  // namespace bolt
