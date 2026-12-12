#include "bolt/backend/read/lights.hpp"

#include <cmath>

namespace bolt {

    LightMaps::LightMaps(const Carrier& carrier, const std::vector<ReadLightMap>& maps,
                         const std::vector<char>& field_carried)
        : carrier_(carrier),
          maps_(static_cast<std::size_t>(carrier.count())),
          mapped_(static_cast<std::size_t>(carrier.count()), 0) {
        for (const ReadLightMap& m : maps) {
            if (m.cell >= 0 && m.cell < carrier.count() && m.map != nullptr) {
                maps_[static_cast<std::size_t>(m.cell)].push_back(m.map);
            }
        }
        for (int c = 0; c < carrier.count(); ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            const UnifiedCell& cell = carrier.cell(c);
            const bool field = i < field_carried.size() && field_carried[i];
            if (field || cell.source.pencils.empty() ||
                maps_[i].size() != cell.source.pencils.size()) {
                continue;
            }
            bool shapes = true;
            for (std::size_t k = 0; k < maps_[i].size(); ++k) {
                const PencilMap& map = *maps_[i][k];
                const bool parallel = cell.source.pencils[k].shape == SourcePencil::Shape::PARALLEL;
                shapes = shapes && !map.pencil.views.empty() &&
                         (map.pencil.views.front().kind == PencilKind::PARALLEL) == parallel;
            }
            if (shapes) {
                mapped_[i] = 1;
                cells_.push_back(c);
            }
        }
    }

    Colour LightMaps::direct(int e, const Answer& a, Vec3 xw, Colour weight, std::uint64_t key,
                             ReadStats* stats) const {
        const UnifiedCell& E = carrier_.cell(e);
        Colour total{};
        if (!E.rays.kernel) {
            return total;
        }
        for (const int s : cells_) {
            const UnifiedCell& S = carrier_.cell(s);
            for (std::size_t k = 0; k < S.source.pencils.size(); ++k) {
                const SourcePencil& sp = S.source.pencils[k];
                const Vec3 xl = S.placement.to_local(xw);
                Vec3 target;
                Colour radiance{};
                if (sp.shape == SourcePencil::Shape::PARALLEL) {
                    // The point beyond the scene's sphere along the direction the light comes
                    // from; the radiance the irradiance on a surface across the lines.
                    const Vec3 look = -1.0 * sp.axis;
                    target = xl + (2.0 * sp.radius + length(xl - sp.centre)) * look;
                    radiance = sp.strength;
                } else {
                    const Vec3 d = sp.origin - xl;
                    const Real r2 = dot(d, d);
                    if (!(r2 > 0.0)) {
                        continue;
                    }
                    Real law = 1.0;
                    if (sp.shape == SourcePencil::Shape::CONE && sp.law) {
                        law = sp.law(dot(sp.axis, (-1.0 / std::sqrt(r2)) * d));
                    }
                    target = sp.origin;
                    radiance = (law / r2) * sp.strength;
                }
                if (radiance.x <= 0.0 && radiance.y <= 0.0 && radiance.z <= 0.0) {
                    continue;
                }
                const Vec3 pw = S.placement.to_world(target);
                const KernelValue kv = E.rays.kernel(a.handle, Toward{true, E.placement.to_local(pw)});
                if (kv.value.x <= 0.0 && kv.value.y <= 0.0 && kv.value.z <= 0.0) {
                    continue;
                }
                PencilLookupCounts counts;
                const Visible v = visible_exact(*maps_[static_cast<std::size_t>(s)][k], carrier_,
                                                xw, e, key, &counts, &a.visibility.key);
                stats->map_asked += counts.asked;
                stats->map_seen += counts.seen;
                stats->map_hidden += counts.hidden;
                stats->map_unsure += counts.unsure;
                stats->map_reasons.resize(UNSURE_KINDS, 0);
                for (int k = 0; k < UNSURE_KINDS; ++k) {
                    stats->map_reasons[static_cast<std::size_t>(k)] += counts.by_reason[k];
                }
                if (v.transmittance.x <= 0.0 && v.transmittance.y <= 0.0 &&
                    v.transmittance.z <= 0.0) {
                    continue;
                }
                total = total + weight * kv.value * v.transmittance * radiance;
            }
        }
        return total;
    }

}  // namespace bolt
