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
#include "bolt/backend/read/lights.hpp"
#include "bolt/backend/read/reconstruct.hpp"
#include "bolt/backend/read/stats.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    // How a cell's event gives its field part: by the lattice of lines (every cell has
    // it) or by its row times the solution (a cell whose row points only at private
    // unknowns or products, or any row where `bare_rows` is set).
    enum class ReadMode { LINES, ROW };

    // How the line-carried arrival at a row is taken (formulation 9.3, the three realisations of
    // one integral): MAP the lamp end's visibility map looked up at the row's point (a source
    // that declares a pencil); DEPOSIT the row read on the line-carried deposit the lamp end made
    // (a cell's product `arrival_lines`); CONNECT connections from the camera's side.
    enum class ArrivalMode { MAP, DEPOSIT, CONNECT };

    // The names of the two products of a cell that carry the arrival at its patches (the
    // contract of a kind that computes its operator by the formula): the field-carried and the
    // line-carried irradiance, the same unknowns.
    constexpr const char* ARRIVAL_FIELD = "arrival_field";
    constexpr const char* ARRIVAL_LINES = "arrival_lines";
    constexpr const char* ARRIVAL_LINES_GIVEN = "arrival_lines_given";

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
        // The read by look-up (`sample_meeting`): the realisation of the line-carried arrival,
        // and whether an in-entry is read through the reconstruction (reconstruct.hpp) or as one
        // value an entry (the comparison).
        ArrivalMode arrival = ArrivalMode::MAP;
        bool reconstruct = true;
        // The reconstruction at a part's edge: the held value (the comparison) or the limited linear
        // extrapolation (reconstruct.hpp).
        Reconstruction::EdgeMode edge = Reconstruction::EdgeMode::EXTRAPOLATED;
    };

    // What the camera's pencil gave for one line (docs/implementation.md 7.2): its first
    // meeting, so that the read starts there and walks no cell before it.
    struct FirstMeeting {
        Vec3 origin{}, direction{};
        // The cell of the first meeting, or -1: the line leaves every region.
        int cell = -1;
        // The line enters `cell` by `face` at face coordinates `st` and the world point
        // `point` (the read asks the cell from there); false: the line starts inside `cell`,
        // or the pencil had no entry and the line is walked from the camera.
        bool entered = false;
        int face = -1;
        Vec2 st;
        Vec3 point{};
        Real distance = 0.0;
        // The camera's cell (the line starts inside it), or -1.
        int inside = -1;
    };

    class Reader {
    public:
        // The carrier's cells and `inputs.scene`, the assembly of those same cells in the
        // same order, must outlive the reader.
        Reader(const Carrier& carrier, const ReadInputs& inputs,
               const ReadOptions& options);

        // One sample of pixel (i, j) (the camera line through the pixel's centre); the
        // counts are added to *stats.
        // `tally` (if given) gets the field's term (c) of the reads of the field by the rule.
        Colour sample(const CarryCamera& camera, int i, int j, int s,
                      ReadStats* stats, LookupTally* tally = nullptr) const;

        // One line of the read by look-up (7.1): the camera's line of key `line` (replicate
        // `rep`: the keys of the parts made by lines) from its first meeting; what its row
        // events predict of their own error is added to *tally. Counts go to *stats.
        Colour sample_meeting(const FirstMeeting& meeting, std::uint64_t line, int rep,
                              ReadStats* stats, LookupTally* tally) const;

        // Whether the predicted bias is made (the read was given e-bar and s).
        bool has_predicted() const { return in_.bias != nullptr && in_.share != nullptr; }

        // Whether a camera line that meets the cell ends on its faces: a cell with no ray part,
        // or that gives the field only (its bins are its resolution).
        bool ends_on_faces(int cell) const;

    private:
        struct Packet;
        struct Run;
        class RowSum;
        class LookupRow;
        // What a row read gave: the field-carried arrival (and, where the row's unknowns are
        // those of `arrival_field`, the line-carried one beside it), and its predicted size.
        struct RowRead {
            Colour field{}, lines{}, delta{}, span{};
            // The weight of the row on `arrival_field` entries, and the part of it on entries whose
            // line-carried arrival the cell does not give (`arrival_lines_given` is 0: a side of
            // squares): the read takes that part of the line-carried arrival by the map or by
            // connection.
            Colour arrival_weight{}, ungiven_weight{};
            bool twin = false;
            long noest = 0, entries = 0;
        };
        // `one_value`: every in-entry is read as one value (the predicted bias and its share).
        RowRead read_row(const LookupRow& row, int cell, const Answer& a,
                         const FieldSolution& solution, bool one_value = false) const;
        // A camera line that ends on the faces of a cell: its out-field, through the
        // reconstruction.
        Colour face_read(int cell, int face, Vec2 st, Vec3 w_out, Colour scale,
                         LookupTally* tally) const;
        // The same read of the out-field of a cell's face on `solution`.
        Colour face_value(const FieldSolution& solution, int cell, int face, Vec2 st, Vec3 w_out,
                          Colour scale, LookupTally* delta_span, bool one_value = false) const;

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
        std::vector<std::unique_ptr<Reconstruction>> recon_;
        LightMaps lights_;
        std::vector<std::vector<std::string>> product_names_;
        // The empty space's cell, or -1.
        int empty_ = -1;
        // Every source of the scene can be connected to: only then may a line read (the
        // emission it does not count beyond a read is taken by a connection).
        bool connectable_ = true;
        // The deposit (`arrival_lines`) holds what the lamp end laid for the cells' private unknowns, a
        // field-carried source's laid light included (it is in the in-field already): it is read only
        // where no source is field-carried (9.3: every arrival is in exactly one carrier).
        bool deposit_clean_ = true;
    };

    struct ReadPicture {
        int width = 0, height = 0, samples = 0;
        // Per pixel (rows from the top) three channels: the mean of the samples and the
        // standard error of that mean.
        std::vector<Real> mean, error;
        // Per pixel and channel: the sum over the samples of the squares of a sample (so that
        // batches of samples combine into one standard error), the predicted bias and its share
        // (the mean over the samples of what e-bar and s read through the same reads; empty: not
        // made) and the entries with no estimate of the pixel's reads (a count).
        std::vector<Real> sumsq, bias, share, value, carried;
        std::vector<Real> noest;
        ReadStats stats;
    };

    // `samples` samples a pixel through the centre of each, parallel over pixels. A
    // sample has its own keyed shift of every lattice; the samples are independent.
    ReadPicture read_render(const Reader& reader, const CarryCamera& camera,
                            int samples);

}  // namespace bolt
