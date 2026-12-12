#include "bolt/backend/solve/coarse.hpp"

#include "bolt/backend/solve/relation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <variant>

namespace bolt {

    namespace {

        // LU with partial pivoting of the n x n row-major a, in place; the row of each
        // step's pivot in piv.
        void factor(std::vector<Real>& a, std::vector<int>& piv, int n) {
            piv.resize(static_cast<std::size_t>(n));
            for (int k = 0; k < n; ++k) {
                int best = k;
                Real big = std::abs(a[static_cast<std::size_t>(k) * n + k]);
                for (int i = k + 1; i < n; ++i) {
                    const Real v = std::abs(a[static_cast<std::size_t>(i) * n + k]);
                    if (v > big) {
                        big = v;
                        best = i;
                    }
                }
                if (big == 0.0) {
                    throw std::runtime_error("CoarseLevel: the coarse matrix is singular");
                }
                piv[static_cast<std::size_t>(k)] = best;
                if (best != k) {
                    std::swap_ranges(a.begin() + static_cast<long>(k) * n,
                                     a.begin() + static_cast<long>(k + 1) * n,
                                     a.begin() + static_cast<long>(best) * n);
                }
                const Real* row = &a[static_cast<std::size_t>(k) * n];
                const Real inv = 1.0 / row[k];
                // In parallel where a step's update is large enough to pay for a team of threads
                // (a quarter of a million multiply-adds: a team costs tens of microseconds to a
                // millisecond when the host is busy, and a factorisation makes one for each of its
                // n steps): the steps below it are a small part of the factorisation (n_c^3 / 3 in
                // all).
                const long work = static_cast<long>(n - k) * static_cast<long>(n - k);
#pragma omp parallel for schedule(static) if (work > 250000)
                for (int i = k + 1; i < n; ++i) {
                    Real* r = &a[static_cast<std::size_t>(i) * n];
                    const Real l = r[k] * inv;
                    r[k] = l;
                    if (l != 0.0) {
                        for (int j = k + 1; j < n; ++j) {
                            r[j] -= l * row[j];
                        }
                    }
                }
            }
        }

        void lu_solve(const std::vector<Real>& a, const std::vector<int>& piv, int n,
                      std::vector<Real>& b) {
            for (int k = 0; k < n; ++k) {
                std::swap(b[static_cast<std::size_t>(k)],
                          b[static_cast<std::size_t>(piv[static_cast<std::size_t>(k)])]);
            }
            for (int i = 0; i < n; ++i) {
                Real s = b[static_cast<std::size_t>(i)];
                const Real* r = &a[static_cast<std::size_t>(i) * n];
                for (int j = 0; j < i; ++j) {
                    s -= r[j] * b[static_cast<std::size_t>(j)];
                }
                b[static_cast<std::size_t>(i)] = s;
            }
            for (int i = n - 1; i >= 0; --i) {
                Real s = b[static_cast<std::size_t>(i)];
                const Real* r = &a[static_cast<std::size_t>(i) * n];
                for (int j = i + 1; j < n; ++j) {
                    s -= r[j] * b[static_cast<std::size_t>(j)];
                }
                b[static_cast<std::size_t>(i)] = s / r[i];
            }
        }

        // One entry of a bucket: the source unknown of an entry of F's row sum, with
        // its value.
        struct RowEntry {
            int unknown = 0;
            Colour value{};
        };

        bool has_apply_block(const Operators& ops) {
            for (const std::shared_ptr<const FieldPart>& part : ops.parts) {
                if (!part) {
                    continue;
                }
                for (const Block& b : part->blocks) {
                    if (b.from.kind != SetKind::PRODUCT && b.to.kind != SetKind::PRODUCT &&
                        b.format() == BlockFormat::APPLY) {
                        return true;
                    }
                }
            }
            return false;
        }

        // The private sets of the scene, every cell's in the order of the numbering, as (first
        // unknown, count); a set with no unknown is left out. Each is ONE coarse unknown: the
        // private unknowns of a cell belong to that cell's coarse space.
        std::vector<std::array<int, 2>> private_sets(const EntryNumbering& num) {
            std::vector<int> firsts;
            for (const std::vector<int>& cell : num.private_first) {
                firsts.insert(firsts.end(), cell.begin(), cell.end());
            }
            std::vector<std::array<int, 2>> sets;
            for (std::size_t i = 0; i < firsts.size(); ++i) {
                const int end = i + 1 < firsts.size() ? firsts[i + 1] : num.unknown_count;
                if (end > firsts[i]) {
                    sets.push_back({firsts[i], end - firsts[i]});
                }
            }
            return sets;
        }

        // The global unknown of an element of a set of a cell.
        int unknown_of(const EntryNumbering& num, std::size_t cell, SetId set, int i) {
            switch (set.kind) {
            case SetKind::IN:
                return num.in_global[cell][static_cast<std::size_t>(i)];
            case SetKind::OUT:
                return num.out_global[cell][static_cast<std::size_t>(i)];
            default:
                return num.private_first[cell][static_cast<std::size_t>(set.index)] + i;
            }
        }

    }  // namespace

    std::vector<int> coarse_blocks(const AssembledScene& scene, int b, int* blocks) {
        const Interface& itf = scene.faces;
        std::vector<int> out(itf.pieces.size());
        std::map<std::array<int, 5>, int> id;
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const PositionPiece& pc = itf.pieces[p];
            const int ip = static_cast<int>(p);
            const std::array<int, 5> key =
                b == 1 ? std::array<int, 5>{-1, ip, 0, 0, 0}
                : b == COARSE_FACE
                    ? std::array<int, 5>{pc.cell, pc.face, pc.part, 0, 0}
                    : std::array<int, 5>{pc.cell, pc.face, pc.part, pc.iu / b, pc.iv / b};
            const auto [it, fresh] = id.try_emplace(key, static_cast<int>(id.size()));
            out[p] = it->second;
        }
        *blocks = static_cast<int>(id.size());
        return out;
    }

    namespace {

        // The factorisation of the coarse matrix (n_c^3 / 3 a channel) may cost at most this
        // many applications of T: the coarse level is a cost, never a part of the answer (the
        // solution is the fixed point of the plain round, whatever coarse space is used), so the
        // block size is set by what the level may cost against the loop it serves. A count.
        // To become a Numerics member when the checks are opened again: src/backend/solve/coarse.cpp, 8.
        constexpr Real COARSE_FACTOR_APPLICATIONS = 8.0;

    }  // namespace

    int coarse_block_size(const AssembledScene& scene, Real apply_values, int* unknowns) {
        const Interface& itf = scene.faces;
        int largest = 1;
        for (std::size_t f = 0; f < itf.face_nu.size(); ++f) {
            largest = std::max({largest, itf.face_nu[f], itf.face_nv[f]});
        }
        for (int b = 1; b < largest; b *= 2) {
            int nc = 0;
            coarse_blocks(scene, b, &nc);
            nc += static_cast<int>(private_sets(scene.numbering).size());
            const Real factor = static_cast<Real>(nc) * nc * nc / 3.0;
            if (factor <= COARSE_FACTOR_APPLICATIONS * apply_values) {
                *unknowns = nc;
                return b;
            }
        }
        coarse_blocks(scene, COARSE_FACE, unknowns);
        *unknowns += static_cast<int>(private_sets(scene.numbering).size());
        return COARSE_FACE;
    }

    CoarseLevel::CoarseLevel(const Operators& ops, const AssembledScene& scene,
                             const Transport& transport, int b, const EntryRelation* relation,
                             const std::vector<char>* dark)
        : ops_(ops), relation_(relation), scene_(scene), transport_(transport) {
        const Interface& itf = scene.faces;
        const EntryNumbering& num = scene.numbering;
        const int N = num.unknown_count;
        const int nE = num.entry_count;
        has_apply_ = has_apply_block(ops);
        // The blocks of out-pieces, and for each block its out-entries and their shares.
        const std::vector<int> block_of_piece = coarse_blocks(scene, b, &nc_);
        // By unknown (the out-entries' blocks, then the private sets: see below).
        block_of_entry_.assign(static_cast<std::size_t>(N), -1);
        share_of_entry_.assign(static_cast<std::size_t>(N), 0.0);
        entries_.assign(static_cast<std::size_t>(nc_), {});
        std::vector<Real> measure(static_cast<std::size_t>(nc_), 0.0);
        for (int e = 0; e < nE; ++e) {
            if (itf.entry_side(e) != SIDE_OUT) {
                continue;
            }
            const int c = block_of_piece[static_cast<std::size_t>(itf.entry_piece(e))];
            block_of_entry_[static_cast<std::size_t>(e)] = c;
            entries_[static_cast<std::size_t>(c)].push_back(e);
            share_of_entry_[static_cast<std::size_t>(e)] = scene.measure(e);
            measure[static_cast<std::size_t>(c)] += scene.measure(e);
        }
        for (int e = 0; e < nE; ++e) {
            const int c = block_of_entry_[static_cast<std::size_t>(e)];
            if (c >= 0) {
                share_of_entry_[static_cast<std::size_t>(e)] /=
                    measure[static_cast<std::size_t>(c)];
            }
        }
        // The private unknowns: a cell's private unknowns belong to that cell's coarse space, one
        // coarse unknown for each private set of a cell (R sums its unknowns, P gives each the same
        // share 1/count: R P = I). So the paths out-entry -> in-entry -> private unknown ->
        // out-entry are in A_c, and the correction moves the private values too. The coarse level
        // is a cost, never a part of the answer: the shares only decide how good the correction is.
        for (const std::array<int, 2>& set : private_sets(num)) {
            const int c = nc_++;
            entries_.emplace_back();
            for (int i = 0; i < set[1]; ++i) {
                const int g = set[0] + i;
                block_of_entry_[static_cast<std::size_t>(g)] = c;
                share_of_entry_[static_cast<std::size_t>(g)] = 1.0 / static_cast<Real>(set[1]);
                entries_[static_cast<std::size_t>(c)].push_back(g);
            }
        }
        // The fine operator cannot reach a structurally dark unknown. Prolong
        // only on the same reachable subspace, including when building R T P.
        // An entirely dark block has a zero P column, hence an identity column in A_c.
        if (dark) {
            for (const auto& group : entries_) {
                Real active = 0;
                bool restricted = false;
                for (const int e : group) {
                    const auto i = static_cast<std::size_t>(e);
                    if ((*dark)[i]) {
                        share_of_entry_[i] = 0;
                        restricted = true;
                    } else {
                        active += share_of_entry_[i];
                    }
                }
                if (restricted && active > 0) {
                    for (const int e : group) {
                        share_of_entry_[static_cast<std::size_t>(e)] /= active;
                    }
                }
            }
        }
        // (R F): the SPARSE rows of F that end on out-entries or private unknowns, summed into
        // their coarse unknown, by the source unknown (an in-entry, or a private unknown).
        std::vector<std::vector<RowEntry>> bucket(static_cast<std::size_t>(nc_));
        OpCount products = 0;
        for (std::size_t u = 0; u < ops.parts.size(); ++u) {
            if (!ops.parts[u]) {
                continue;
            }
            for (const Block& blk : ops.parts[u]->blocks) {
                if (blk.from.kind == SetKind::PRODUCT || blk.to.kind == SetKind::PRODUCT ||
                    blk.to.kind == SetKind::IN) {
                    continue;
                }
                if (blk.format() == BlockFormat::APPLY) {
                    continue;
                }
                if (relation && relation->chosen(u) && blk.arrival == Arrival::KEPT &&
                    blk.from.kind == SetKind::IN && blk.to.kind == SetKind::OUT) {
                    continue;  // G stands in its place
                }
                // The rows of a block of any stored format: its values as triplets.
                const SparseBlock s = triplets_of(blk);
                for (std::size_t k = 0; k < s.vals.size(); ++k) {
                    const int out = unknown_of(num, u, blk.to, s.rows[k]);
                    const int row = block_of_entry_[static_cast<std::size_t>(out)];
                    if (row < 0) {
                        continue;
                    }
                    // A chosen cell's exit of its private light: only the share (1 - r) stays the field's.
                    const Real keep = relation && relation->chosen(u) && blk.from.kind == SetKind::PRIVATE &&
                                              blk.to.kind == SetKind::OUT
                                          ? relation->scale_of(out)
                                          : Real(1.0);
                    bucket[static_cast<std::size_t>(row)]
                        .push_back({unknown_of(num, u, blk.from, s.cols[k]), keep * s.vals[k]});
                    products += 1;
                }
            }
        }
        // R keeps G's OUT and private targets. IN transfers have no coarse unknown.
        if (relation) {
            for (int in = 0; in < relation->unknowns; ++in) {
                for (int k = relation->row_start[static_cast<std::size_t>(in)];
                     k < relation->row_start[static_cast<std::size_t>(in) + 1]; ++k) {
                    const int out = relation->row_out[static_cast<std::size_t>(k)];
                    const int row = block_of_entry_[static_cast<std::size_t>(out)];
                    if (row < 0) {
                        continue;
                    }
                    bucket[static_cast<std::size_t>(row)]
                        .push_back({in, relation->row_weight[static_cast<std::size_t>(k)]});
                    products += 1;
                }
            }
        }
        // R T = (R F) X: a block's row of R F, then each in-entry source times its row
        // of H, a private source straight through. Each thread holds two dense rows.
        std::vector<std::vector<int>> cols(static_cast<std::size_t>(nc_));
        std::vector<std::vector<Colour>> vals(static_cast<std::size_t>(nc_));
        const SparseRows& H = transport.H;
#pragma omp parallel reduction(+ : products)
        {
            std::vector<Colour> rf(static_cast<std::size_t>(N)), acc(static_cast<std::size_t>(N));
            std::vector<char> rf_used(static_cast<std::size_t>(N), 0),
                used(static_cast<std::size_t>(N), 0);
            std::vector<int> rf_touched, touched;
#pragma omp for schedule(dynamic, 4)
            for (int c = 0; c < nc_; ++c) {
                for (const RowEntry& s : bucket[static_cast<std::size_t>(c)]) {
                    const std::size_t j = static_cast<std::size_t>(s.unknown);
                    if (!rf_used[j]) {
                        rf_used[j] = 1;
                        rf_touched.push_back(s.unknown);
                    }
                    rf[j] = rf[j] + s.value;
                }
                // Increasing source, a fixed order of the sums.
                std::sort(rf_touched.begin(), rf_touched.end());
                for (const int ji : rf_touched) {
                    const std::size_t j = static_cast<std::size_t>(ji);
                    const Colour f = rf[j];
                    const auto touch = [&](std::size_t o) {
                        if (!used[o]) {
                            used[o] = 1;
                            touched.push_back(static_cast<int>(o));
                        }
                    };
                    if (ji < nE) {
                        // X d on IN also carries the change of a relation deposit, if present.
                        if (relation && relation->col_start[j] != relation->col_start[j + 1]) {
                            touch(j);
                            acc[j] = acc[j] + f;
                            products += 1;
                        }
                        products += H.start[j + 1] - H.start[j];
                        for (int bb = H.start[j]; bb < H.start[j + 1]; ++bb) {
                            const std::size_t o =
                                static_cast<std::size_t>(H.cols[static_cast<std::size_t>(bb)]);
                            touch(o);
                            acc[o] = acc[o] + H.vals[static_cast<std::size_t>(bb)] * f;
                        }
                    } else {
                        touch(j);
                        acc[j] = acc[j] + f;
                        products += 1;
                    }
                    rf[j] = {};
                    rf_used[j] = 0;
                }
                rf_touched.clear();
                std::sort(touched.begin(), touched.end());
                for (const int o : touched) {
                    cols[static_cast<std::size_t>(c)].push_back(o);
                    vals[static_cast<std::size_t>(c)].push_back(acc[static_cast<std::size_t>(o)]);
                    acc[static_cast<std::size_t>(o)] = {};
                    used[static_cast<std::size_t>(o)] = 0;
                }
                touched.clear();
            }
        }
        // R T by rows, with its values as Colours kept beside the columns.
        RT_.start.assign(static_cast<std::size_t>(nc_) + 1, 0);
        for (int c = 0; c < nc_; ++c) {
            RT_.start[static_cast<std::size_t>(c) + 1] =
                RT_.start[static_cast<std::size_t>(c)] +
                static_cast<int>(cols[static_cast<std::size_t>(c)].size());
        }
        std::vector<Colour> rt_vals;
        for (int c = 0; c < nc_; ++c) {
            RT_.cols.insert(RT_.cols.end(), cols[static_cast<std::size_t>(c)].begin(),
                            cols[static_cast<std::size_t>(c)].end());
            rt_vals.insert(rt_vals.end(), vals[static_cast<std::size_t>(c)].begin(),
                           vals[static_cast<std::size_t>(c)].end());
        }
        rt_ = std::move(rt_vals);
        build_count_ = products + static_cast<OpCount>(rt_.size());
        correction_count_ = static_cast<OpCount>(rt_.size()) + static_cast<OpCount>(nc_) * nc_ +
                            static_cast<OpCount>(N);
        // A_c = I - (R T) P, a channel; (R T)'s columns (out-entries and private unknowns) times the
        // shares.
        const std::size_t n2 = static_cast<std::size_t>(nc_) * static_cast<std::size_t>(nc_);
        std::vector<Colour> a_colour(n2);
        for (int c = 0; c < nc_; ++c) {
            for (int a = RT_.start[static_cast<std::size_t>(c)];
                 a < RT_.start[static_cast<std::size_t>(c) + 1]; ++a) {
                const int o = RT_.cols[static_cast<std::size_t>(a)];
                const int q = block_of_entry_[static_cast<std::size_t>(o)];
                if (q < 0) {
                    continue;
                }
                a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] =
                    a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] +
                    share_of_entry_[static_cast<std::size_t>(o)] * rt_[static_cast<std::size_t>(a)];
            }
        }
        // The APPLY blocks: their part of R T P, by applying them to X P e_q once a
        // coarse unknown q (X P e_q: the in-entries H hands the block's out-entries'
        // shares to).
        if (has_apply_) {
            const SparseRows HT = transposed(H, N);
            for (int q = 0; q < nc_; ++q) {
                std::vector<Colour> z(static_cast<std::size_t>(N));
                for (const int e : entries_[static_cast<std::size_t>(q)]) {
                    const Real s = share_of_entry_[static_cast<std::size_t>(e)];
                    if (e >= nE) {
                        // A private unknown of P e_q: X passes it straight through.
                        z[static_cast<std::size_t>(e)] =
                            z[static_cast<std::size_t>(e)] + s * Colour{1.0, 1.0, 1.0};
                        continue;
                    }
                    for (int k = HT.start[static_cast<std::size_t>(e)];
                         k < HT.start[static_cast<std::size_t>(e) + 1]; ++k) {
                        const std::size_t i = static_cast<std::size_t>(HT.cols[static_cast<std::size_t>(k)]);
                        z[i] = z[i] + (s * HT.vals[static_cast<std::size_t>(k)]) * Colour{1.0, 1.0, 1.0};
                    }
                }
                const std::vector<Colour> y = apply(ops, scene, z, FORMAT_APPLY, relation);
                ++apply_passes_;
                for (int c = 0; c < nc_; ++c) {
                    Colour sum{};
                    for (const int e : entries_[static_cast<std::size_t>(c)]) {
                        sum = sum + y[static_cast<std::size_t>(e)];
                    }
                    a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] =
                        a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] + sum;
                }
            }
        }
        for (int ch = 0; ch < 3; ++ch) {
            lu_[ch].assign(n2, 0.0);
            for (int c = 0; c < nc_; ++c) {
                for (int q = 0; q < nc_; ++q) {
                    lu_[ch][static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)] =
                        (c == q ? 1.0 : 0.0) -
                        a_colour[static_cast<std::size_t>(c) * nc_ + static_cast<std::size_t>(q)][ch];
                }
            }
            factor(lu_[ch], pivot_[ch], nc_);
        }
    }

    void CoarseLevel::correct(const std::vector<Colour>& d, std::vector<Colour>& u) const {
        std::vector<Colour> r(static_cast<std::size_t>(nc_));
        for (int c = 0; c < nc_; ++c) {
            Colour s{};
            for (int a = RT_.start[static_cast<std::size_t>(c)];
                 a < RT_.start[static_cast<std::size_t>(c) + 1]; ++a) {
                s = s + rt_[static_cast<std::size_t>(a)] *
                            d[static_cast<std::size_t>(RT_.cols[static_cast<std::size_t>(a)])];
            }
            r[static_cast<std::size_t>(c)] = s;
        }
        if (has_apply_) {
            // The APPLY blocks' part of R T d: X d, then the blocks applied.
            std::vector<Colour> hd;
            apply_transport(transport_, d, hd);
            std::vector<Colour> xd(d.size());
            for (std::size_t k = 0; k < d.size(); ++k) {
                xd[k] = d[k] + hd[k];
            }
            const std::vector<Colour> y = apply(ops_, scene_, xd, FORMAT_APPLY, relation_);
            for (int c = 0; c < nc_; ++c) {
                for (const int e : entries_[static_cast<std::size_t>(c)]) {
                    r[static_cast<std::size_t>(c)] =
                        r[static_cast<std::size_t>(c)] + y[static_cast<std::size_t>(e)];
                }
            }
        }
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<Real> b(static_cast<std::size_t>(nc_));
            for (int c = 0; c < nc_; ++c) {
                b[static_cast<std::size_t>(c)] = r[static_cast<std::size_t>(c)][ch];
            }
            lu_solve(lu_[ch], pivot_[ch], nc_, b);
            for (int c = 0; c < nc_; ++c) {
                // A coarse update is an accelerator, not a physical source. Reject
                // the whole restriction group's decrement if its prolongation
                // would remove more than any member holds. The fine iteration
                // remains unchanged; never clip a solved coefficient.
                const auto& group = entries_[static_cast<std::size_t>(c)];
                const Real delta = b[static_cast<std::size_t>(c)];
                if (delta < 0 && std::any_of(group.begin(), group.end(), [&](int e) {
                        const auto i = static_cast<std::size_t>(e);
                        return u[i][ch] + delta * share_of_entry_[i] < 0;
                    })) {
                    continue;
                }
                for (const int e : group) {
                    const Real add = b[static_cast<std::size_t>(c)] *
                                     share_of_entry_[static_cast<std::size_t>(e)];
                    Colour& v = u[static_cast<std::size_t>(e)];
                    (ch == 0 ? v.x : ch == 1 ? v.y : v.z) += add;
                }
            }
        }
    }

}  // namespace bolt
