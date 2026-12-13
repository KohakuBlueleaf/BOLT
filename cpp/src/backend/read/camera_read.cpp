#include "bolt/backend/read/camera_read.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bolt/backend/pencil/pencil.hpp"

namespace bolt {

    namespace {

        constexpr Real INF = std::numeric_limits<Real>::infinity();

        // Where the world line from o along the unit d meets the region of the cell: the
        // distance at which it enters and the face, by the region's planes; false if it does
        // not meet it ahead (the line starts inside when t_in <= 0).
        bool region_entry(const UnifiedCell& c, Vec3 o, Vec3 d, Real* t_in_out, int* face_out,
                          Real* t_out_out) {
            const Vec3 ol = c.placement.to_local(o), dl = c.placement.to_local_direction(d);
            Real t_in = -INF, t_out = INF;
            int f_in = -1;
            for (std::size_t f = 0; f < c.geometry.faces.size(); ++f) {
                const FaceGeometry& fg = c.geometry.faces[f];
                const Vec3 m = fg.normal();
                const Real dn = dot(dl, m), num = dot(fg.origin - ol, m);
                if (dn < 0.0) {
                    const Real t = num / dn;
                    if (t > t_in) {
                        t_in = t;
                        f_in = static_cast<int>(f);
                    }
                } else if (dn > 0.0) {
                    t_out = std::min(t_out, num / dn);
                } else if (num < 0.0) {
                    return false;
                }
            }
            if (!(t_in < t_out) || t_out <= 0.0) {
                return false;
            }
            *t_in_out = t_in;
            *face_out = f_in;
            *t_out_out = t_out;
            return true;
        }

        // The first meeting of the line of lattice point `p` of the camera's map.
        FirstMeeting meeting_of(const Reader& reader, const Carrier& carrier,
                                const PencilMap& map, const std::vector<int>& field_only,
                                int p, Vec3 o, Vec3 d) {
            FirstMeeting m;
            m.origin = o;
            m.direction = d;
            m.inside = map.origin_cell[0];
            const PencilHit& hit = map.hits[0][static_cast<std::size_t>(p)];
            Real best = hit.kind == PencilHit::Kind::NONE ? INF : hit.distance;
            int cell = hit.kind == PencilHit::Kind::NONE ? -1 : hit.cell;
            // A cell that gives the field only has a ray part of its own (its table's) that the
            // map asked: the line ends on its faces whatever that part answers.
            for (const int c : field_only) {
                Real t_in, t_out;
                int face;
                if (region_entry(carrier.cell(c), o, d, &t_in, &face, &t_out) && t_in > 0.0 &&
                    t_in < best) {
                    best = t_in;
                    cell = c;
                }
            }
            m.cell = cell;
            if (cell < 0) {
                return m;
            }
            const UnifiedCell& cc = carrier.cell(cell);
            // A cell the line ends on (its faces are its visibility) and a cell met at its
            // face (it answers the line itself) are met where the line enters its region.
            if (reader.ends_on_faces(cell) || meets_at_face(cc)) {
                Real t_in, t_out;
                int face;
                if (cell != m.inside && region_entry(cc, o, d, &t_in, &face, &t_out) && t_in > 0.0) {
                    m.entered = true;
                    m.face = face;
                    m.distance = t_in;
                    m.point = o + t_in * d;
                    m.st = cc.geometry.faces[static_cast<std::size_t>(face)].coords(
                        cc.placement.to_local(m.point));
                }
                return m;
            }
            // The face by which the line entered the cell it meets: the crossing of that
            // cell nearest the meeting (a convex region is entered once).
            const std::vector<int>& first = map.crossing_first[0];
            const std::vector<PencilCrossing>& list = map.crossing_list[0];
            Real gap = INF;
            for (int k = first[static_cast<std::size_t>(p)]; k < first[static_cast<std::size_t>(p) + 1]; ++k) {
                const PencilCrossing& x = list[static_cast<std::size_t>(k)];
                if (x.cell == cell && x.entering && std::fabs(x.distance - hit.distance) < gap) {
                    gap = std::fabs(x.distance - hit.distance);
                    m.entered = true;
                    m.face = x.face;
                    m.st = x.st;
                    m.distance = x.distance;
                    m.point = o + x.distance * d;
                }
            }
            return m;
        }

    }  // namespace

    LookupPicture lookup_render(const Reader& reader, const Carrier& carrier,
                                const CarryCamera& camera, int lattice, int reps,
                                PencilMode mode) {
        LookupPicture out;
        out.width = camera.width;
        out.height = camera.height;
        out.lattice = lattice;
        out.reps = reps;
        // The lattice of lines: the camera at `lattice` times the pixels, its pixel centres.
        CarryCamera fine = camera;
        fine.width = camera.width * lattice;
        fine.height = camera.height * lattice;
        out.map = make_map(carrier, camera_pencil(fine), mode, &out.map_counts, true);
        out.stats.primary_walks += out.map_counts.traced_points + out.map_counts.merged_lines;
        std::vector<int> field_only;
        for (int c = 0; c < carrier.count(); ++c) {
            if (carrier.cell(c).rays.present() && reader.ends_on_faces(c)) {
                field_only.push_back(c);
            }
        }
        const int n = camera.width * camera.height;
        const std::size_t cells = static_cast<std::size_t>(3 * n);
        out.mean.assign(cells, 0.0);
        out.error.assign(cells, 0.0);
        out.delta.assign(cells, 0.0);
        out.span.assign(cells, 0.0);
        out.path.assign(static_cast<std::size_t>(n), 0);
        out.cell.assign(static_cast<std::size_t>(n), -1);
        out.value.assign(cells, 0.0);
        out.carried.assign(cells, 0.0);
        out.row_sum.assign(cells, 0.0);
        const int sub = lattice * lattice;
#pragma omp parallel
        {
            ReadStats local, repeated;
            long lines = 0, repeats = 0;
#pragma omp for schedule(dynamic, 8)
            for (int p = 0; p < n; ++p) {
                const int i = p % camera.width, j = p / camera.width;
                std::vector<Colour> by_rep(static_cast<std::size_t>(reps), Colour{});
                Colour delta{}, span{}, value{}, carried{}, row_sum{};
                bool random = false;
                const long lookups = local.lookup_events, fallbacks = local.fallback_events,
                           faces = local.table_reads, walked = local.walked_from_camera;
                for (int b = 0; b < lattice; ++b) {
                    for (int a = 0; a < lattice; ++a) {
                        const int I = i * lattice + a, J = j * lattice + b;
                        const int q = J * fine.width + I;
                        const Vec3 d = fine.direction(I, J);
                        const FirstMeeting m =
                            meeting_of(reader, carrier, out.map, field_only, q, fine.position, d);
                        LookupTally t0;
                        const Colour v0 =
                            reader.sample_meeting(m, static_cast<std::uint64_t>(q), 0, &local, &t0);
                        lines += 1;
                        if (a == 0 && b == 0) {
                            out.cell[static_cast<std::size_t>(p)] = m.cell;
                        }
                        by_rep[0] = by_rep[0] + v0;
                        // Decompose the same mean that the picture publishes. A deterministic
                        // line is reused by every repetition, so give it full weight once.
                        const Real share = t0.random ? Real(1) / reps : Real(1);
                        const auto record = [&](const LookupTally& t) {
                            delta = delta + share * t.delta;
                            span = span + share * t.span;
                            value = value + share * t.value;
                            carried = carried + share * t.carried;
                            row_sum = row_sum + share * t.row_sum;
                        };
                        record(t0);
                        random = random || t0.random;
                        for (int r = 1; r < reps; ++r) {
                            if (t0.random) {
                                LookupTally tr;
                                by_rep[static_cast<std::size_t>(r)] =
                                    by_rep[static_cast<std::size_t>(r)] +
                                    reader.sample_meeting(m, static_cast<std::uint64_t>(q), r,
                                                          &repeated, &tr);
                                record(tr);
                                repeats += 1;
                            } else {
                                by_rep[static_cast<std::size_t>(r)] =
                                    by_rep[static_cast<std::size_t>(r)] + v0;
                            }
                        }
                    }
                }
                const Real inv = 1.0 / static_cast<Real>(sub);
                // Centred second moment. A shifted rule can return identical light on
                // every repetition; avoid subtracting two large, nearly equal moments.
                Colour mean{}, m2{};
                int count = 0;
                for (const Colour& c : by_rep) {
                    const Colour v = inv * c;
                    const Colour step = v - mean;
                    ++count;
                    mean = mean + (Real(1) / count) * step;
                    m2 = m2 + step * (v - mean);
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const std::size_t k = static_cast<std::size_t>(3 * p + ch);
                    Real se = 0.0;
                    if (random && reps > 1) {
                        const Real var = std::max<Real>(0.0, m2[ch] / (reps - 1));
                        se = std::sqrt(var / reps);
                    }
                    out.mean[k] = mean[ch];
                    out.error[k] = se;
                    out.delta[k] = inv * delta[ch];
                    out.span[k] = inv * span[ch];
                    out.value[k] = inv * value[ch];
                    out.carried[k] = inv * carried[ch];
                    out.row_sum[k] = inv * row_sum[ch];
                }
                std::uint8_t bits = 0;
                bits |= local.lookup_events > lookups ? LookupPicture::LOOKUP : 0;
                bits |= local.fallback_events > fallbacks ? LookupPicture::LINES : 0;
                bits |= local.table_reads > faces ? LookupPicture::FACES : 0;
                bits |= local.walked_from_camera > walked ? LookupPicture::WALKED : 0;
                bits |= random ? LookupPicture::RANDOM : 0;
                out.path[static_cast<std::size_t>(p)] = bits;
            }
#pragma omp critical
            {
                out.stats.add(local);
                out.repeated_stats.add(repeated);
                out.lines += lines;
                out.repeated_lines += repeats;
            }
        }
        return out;
    }

}  // namespace bolt
