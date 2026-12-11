#include "bolt/earlier/read/reference_store.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

#include <omp.h>

namespace bolt {

    namespace {

        constexpr char MAGIC[8] = {'B', 'O', 'L', 'T', 'R', 'E', 'F', '1'};
        constexpr std::uint32_t BLOCK_MAGIC = 0x314b4c42;  // "BLK1"

        struct FileHeader {
            char magic[8];
            std::uint32_t record_bytes, version;
            std::uint32_t regions, pad;
            std::uint64_t triangles, digest;
            char scene[64];
        };

        struct BlockHeader {
            std::uint32_t magic, source;
            std::uint64_t index, particles, crossings;
            StoredWide ledger[15];
        };

        void put(StoredWide* out, Colour c) {
            out[0] = c.x;
            out[1] = c.y;
            out[2] = c.z;
        }

        Colour get(const StoredWide* in) {
            return Colour{static_cast<Real>(in[0]), static_cast<Real>(in[1]),
                          static_cast<Real>(in[2])};
        }

        class Hash {
        public:
            void bytes(const void* p, std::size_t n) {
                const unsigned char* b = static_cast<const unsigned char*>(p);
                for (std::size_t i = 0; i < n; ++i) {
                    h_ = (h_ ^ b[i]) * 1099511628211ULL;
                }
            }
            void real(Real v) {
                const StoredReal s = static_cast<StoredReal>(v);
                bytes(&s, sizeof s);
            }
            void vec(Vec3 v) {
                real(v.x);
                real(v.y);
                real(v.z);
            }
            void integer(std::uint64_t v) {
                bytes(&v, sizeof v);
            }
            std::uint64_t value() const {
                return h_;
            }

        private:
            std::uint64_t h_ = 14695981039346656037ULL;
        };

        std::string sentence_to_make(const std::string& scene) {
            return "no reference store for " + scene +
                   ": make one with reference_store " + scene +
                   " OUT, then give ref=FILE (or a folder holding it, or the folder in the "
                   "environment BOLT_REFERENCE)";
        }

        bool is_folder(const std::string& path) {
            struct stat s;
            return ::stat(path.c_str(), &s) == 0 && S_ISDIR(s.st_mode);
        }

    }  // namespace

    StoredCrossing to_stored(const Crossing& c) {
        StoredCrossing s;
        s.st[0] = static_cast<StoredReal>(c.st.x);
        s.st[1] = static_cast<StoredReal>(c.st.y);
        s.direction[0] = static_cast<StoredReal>(c.direction.x);
        s.direction[1] = static_cast<StoredReal>(c.direction.y);
        s.direction[2] = static_cast<StoredReal>(c.direction.z);
        s.flux[0] = static_cast<StoredReal>(c.flux.x);
        s.flux[1] = static_cast<StoredReal>(c.flux.y);
        s.flux[2] = static_cast<StoredReal>(c.flux.z);
        s.ordinal = static_cast<std::uint32_t>(c.ordinal);
        s.region = static_cast<std::uint16_t>(c.region);
        s.face = static_cast<std::uint8_t>(c.face);
        s.flags = static_cast<std::uint8_t>((c.into ? STORED_INTO : 0) |
                                            (c.scattered ? STORED_SCATTERED : 0) |
                                            (c.environment ? STORED_ENVIRONMENT : 0) |
                                            (c.born_here ? STORED_BORN_HERE : 0));
        return s;
    }

    Crossing from_stored(const StoredCrossing& s) {
        Crossing c;
        c.region = s.region;
        c.face = s.face;
        c.into = (s.flags & STORED_INTO) != 0;
        c.st = {s.st[0], s.st[1]};
        c.direction = {s.direction[0], s.direction[1], s.direction[2]};
        c.flux = {s.flux[0], s.flux[1], s.flux[2]};
        c.ordinal = static_cast<int>(s.ordinal);
        c.scattered = (s.flags & STORED_SCATTERED) != 0;
        c.environment = (s.flags & STORED_ENVIRONMENT) != 0;
        c.born_here = (s.flags & STORED_BORN_HERE) != 0;
        return c;
    }

    Crossing quantised(const Crossing& c) {
        return from_stored(to_stored(c));
    }

    std::uint64_t scene_digest(const Scene& scene) {
        Hash h;
        h.integer(scene.regions.size());
        for (const Region& r : scene.regions) {
            h.integer(static_cast<std::uint64_t>(r.face_count()));
            for (int f = 0; f < r.face_count(); ++f) {
                const Region::Plane p = r.plane(f);
                h.vec(p.normal);
                h.vec(p.point);
            }
        }
        h.integer(scene.triangles.size());
        for (const Triangle& t : scene.triangles) {
            for (const Vec3& v : t.p) {
                h.vec(v);
            }
            h.integer(static_cast<std::uint64_t>(t.material));
        }
        h.integer(scene.materials.size());
        for (const Material& m : scene.materials) {
            h.vec(m.rho);
            h.vec(m.emitted);
        }
        return h.value();
    }

    // ---- the writer ----

    struct ReferenceWriter::Impl {
        std::FILE* file = nullptr;
        std::string path;
        std::mutex lock;
        std::vector<std::vector<StoredCrossing>> buffers;
        std::size_t flush_records = 0;
        long block_at = 0;
        BlockHeader block{};
        std::uint64_t total_bytes = 0, total_crossings = 0;
        bool open_block = false;

        void flush(std::vector<StoredCrossing>& buffer) {
            if (buffer.empty()) {
                return;
            }
            const std::lock_guard<std::mutex> guard(lock);
            if (std::fwrite(buffer.data(), sizeof(StoredCrossing), buffer.size(), file) !=
                buffer.size()) {
                throw std::runtime_error("reference store: a write to " + path + " failed");
            }
            block.crossings += buffer.size();
            total_bytes += buffer.size() * sizeof(StoredCrossing);
            total_crossings += buffer.size();
            buffer.clear();
        }
    };

    ReferenceWriter::ReferenceWriter(const std::string& path, const std::string& name,
                                     const Scene& scene, std::size_t flush_records)
        : impl_(new Impl) {
        impl_->flush_records = flush_records;
        for (const Region& r : scene.regions) {
            if (r.face_count() > 255) {
                throw std::invalid_argument("reference store: a region has 256 faces or more");
            }
        }
        if (scene.regions.size() > 65535) {
            throw std::invalid_argument("reference store: 65536 regions or more");
        }
        impl_->path = path;
        impl_->file = std::fopen(path.c_str(), "wb");
        if (impl_->file == nullptr) {
            throw std::runtime_error("reference store: cannot make " + path);
        }
        FileHeader h{};
        std::memcpy(h.magic, MAGIC, sizeof MAGIC);
        h.record_bytes = sizeof(StoredCrossing);
        h.version = 1;
        h.regions = static_cast<std::uint32_t>(scene.regions.size());
        h.triangles = scene.triangles.size();
        h.digest = scene_digest(scene);
        std::strncpy(h.scene, name.c_str(), sizeof h.scene - 1);
        std::fwrite(&h, sizeof h, 1, impl_->file);
        impl_->total_bytes = sizeof h;
        impl_->buffers.resize(static_cast<std::size_t>(omp_get_max_threads()));
    }

    ReferenceWriter::~ReferenceWriter() {
        if (impl_ && impl_->file != nullptr) {
            std::fclose(impl_->file);
        }
    }

    void ReferenceWriter::begin_batch(std::uint32_t source, std::uint64_t index,
                                      std::uint64_t particles) {
        Impl& m = *impl_;
        m.block = {};
        m.block.magic = BLOCK_MAGIC;
        m.block.source = source;
        m.block.index = index;
        m.block.particles = particles;
        m.block_at = std::ftell(m.file);
        std::fwrite(&m.block, sizeof m.block, 1, m.file);
        m.total_bytes += sizeof m.block;
        m.open_block = true;
    }

    void ReferenceWriter::add(int thread, const Crossing& c) {
        Impl& m = *impl_;
        std::vector<StoredCrossing>& buffer = m.buffers[static_cast<std::size_t>(thread)];
        // A buffer is handed over whole particles at a time: only when a new particle
        // starts.
        if (c.ordinal == 0 && buffer.size() >= m.flush_records) {
            m.flush(buffer);
        }
        buffer.push_back(to_stored(c));
    }

    void ReferenceWriter::end_batch(const ParticleLedger& ledger) {
        Impl& m = *impl_;
        for (std::vector<StoredCrossing>& buffer : m.buffers) {
            m.flush(buffer);
        }
        put(m.block.ledger, ledger.emitted);
        put(m.block.ledger + 3, ledger.entered);
        put(m.block.ledger + 6, ledger.absorbed);
        put(m.block.ledger + 9, ledger.sink);
        put(m.block.ledger + 12, ledger.cut);
        const long end = std::ftell(m.file);
        std::fseek(m.file, m.block_at, SEEK_SET);
        std::fwrite(&m.block, sizeof m.block, 1, m.file);
        std::fseek(m.file, end, SEEK_SET);
        std::fflush(m.file);
        m.open_block = false;
    }

    std::uint64_t ReferenceWriter::bytes() const {
        return impl_->total_bytes;
    }

    std::uint64_t ReferenceWriter::crossings() const {
        return impl_->total_crossings;
    }

    // ---- the reader ----

    struct ReferenceReader::Impl {
        std::string path;
        std::FILE* file = nullptr;
        FileHeader header{};
        std::string name;
        std::size_t read_records = 0;
        struct Block {
            BlockHeader h;
            long data_at;
        };
        std::vector<Block> blocks;
    };

    ReferenceReader::ReferenceReader(const std::string& path, std::size_t read_records)
        : impl_(new Impl) {
        Impl& m = *impl_;
        m.read_records = read_records;
        m.path = path;
        m.file = std::fopen(path.c_str(), "rb");
        if (m.file == nullptr) {
            throw std::runtime_error("reference store: cannot open " + path + "; " +
                                     sentence_to_make("the scene"));
        }
        if (std::fread(&m.header, sizeof m.header, 1, m.file) != 1 ||
            std::memcmp(m.header.magic, MAGIC, sizeof MAGIC) != 0 ||
            m.header.record_bytes != sizeof(StoredCrossing)) {
            throw std::runtime_error("reference store: " + path +
                                     " is not a store of this format (BOLTREF1, 40-byte records)");
        }
        m.header.scene[sizeof m.header.scene - 1] = 0;
        m.name = m.header.scene;
        for (;;) {
            Impl::Block b;
            if (std::fread(&b.h, sizeof b.h, 1, m.file) != 1) {
                break;
            }
            if (b.h.magic != BLOCK_MAGIC) {
                throw std::runtime_error("reference store: " + path + " is damaged (a block's mark)");
            }
            b.data_at = std::ftell(m.file);
            m.blocks.push_back(b);
            std::fseek(m.file, static_cast<long>(b.h.crossings * sizeof(StoredCrossing)),
                       SEEK_CUR);
        }
    }

    ReferenceReader::~ReferenceReader() {
        if (impl_ && impl_->file != nullptr) {
            std::fclose(impl_->file);
        }
    }

    const std::string& ReferenceReader::scene_name() const {
        return impl_->name;
    }

    void ReferenceReader::require_scene(const Scene& scene) const {
        const FileHeader& h = impl_->header;
        if (h.regions != scene.regions.size() || h.triangles != scene.triangles.size() ||
            h.digest != scene_digest(scene)) {
            throw std::invalid_argument(
                "reference store " + impl_->path + " is of another scene or another build of "
                "the scene (its regions, triangles or colours differ from the store's " +
                std::string(h.scene) + "): make the store again with reference_store");
        }
    }

    std::vector<StoredBatch> ReferenceReader::batches(std::uint32_t source) const {
        std::vector<StoredBatch> out;
        for (const Impl::Block& b : impl_->blocks) {
            if (b.h.source != source) {
                continue;
            }
            StoredBatch s;
            s.source = b.h.source;
            s.index = b.h.index;
            s.particles = b.h.particles;
            s.crossings = b.h.crossings;
            s.emitted = get(b.h.ledger);
            s.entered = get(b.h.ledger + 3);
            s.absorbed = get(b.h.ledger + 6);
            s.sink = get(b.h.ledger + 9);
            s.cut = get(b.h.ledger + 12);
            out.push_back(s);
        }
        return out;
    }

    bool ReferenceReader::has(std::uint32_t source) const {
        for (const Impl::Block& b : impl_->blocks) {
            if (b.h.source == source) {
                return true;
            }
        }
        return false;
    }

    void ReferenceReader::read(std::uint32_t source,
                               const std::function<void(const StoredBatch&)>& begin,
                               const std::function<void(const Crossing*, std::size_t)>& chunk,
                               const std::function<void(const StoredBatch&)>& end) const {
        Impl& m = *impl_;
        const std::vector<StoredBatch> listed = batches(source);
        std::size_t next = 0;
        std::vector<StoredCrossing> raw(m.read_records);
        std::vector<Crossing> converted;
        for (const Impl::Block& b : m.blocks) {
            if (b.h.source != source) {
                continue;
            }
            const StoredBatch& batch = listed[next++];
            begin(batch);
            std::fseek(m.file, b.data_at, SEEK_SET);
            std::uint64_t left = b.h.crossings;
            std::size_t carried = 0;
            while (left > 0 || carried > 0) {
                const std::size_t want =
                    static_cast<std::size_t>(std::min<std::uint64_t>(left, raw.size() - carried));
                if (want > 0 && std::fread(raw.data() + carried, sizeof(StoredCrossing), want,
                                           m.file) != want) {
                    throw std::runtime_error("reference store: " + m.path + " ends inside a block");
                }
                left -= want;
                const std::size_t have = carried + want;
                // The chunk is the whole particles: up to the last record that starts one,
                // or everything at a block's end.
                std::size_t upto = have;
                if (left > 0) {
                    upto = 0;
                    for (std::size_t i = have; i-- > 1;) {
                        if (raw[i].ordinal == 0) {
                            upto = i;
                            break;
                        }
                    }
                    if (upto == 0) {
                        throw std::runtime_error("reference store: a particle's crossings exceed "
                                                 "a read's buffer");
                    }
                }
                converted.resize(upto);
#pragma omp parallel for schedule(static)
                for (std::size_t i = 0; i < upto; ++i) {
                    converted[i] = from_stored(raw[i]);
                }
                chunk(converted.data(), converted.size());
                carried = have - upto;
                std::memmove(raw.data(), raw.data() + upto, carried * sizeof(StoredCrossing));
                if (left == 0) {
                    if (carried > 0) {
                        // Only the tail of a block's last read can be left: the loop takes it.
                        continue;
                    }
                    break;
                }
            }
            end(batch);
        }
    }

    std::string reference_path(const std::string& ref, const std::string& scene) {
        std::string where = ref;
        if (where.empty()) {
            const char* env = std::getenv("BOLT_REFERENCE");
            where = env != nullptr ? env : "";
        }
        if (where.empty()) {
            throw std::runtime_error(sentence_to_make(scene));
        }
        if (!is_folder(where)) {
            return where;
        }
        std::string name = scene;
        for (char& ch : name) {
            if (ch == ':' || ch == '/') {
                ch = '_';
            }
        }
        // A glTF file's store is named after its file.
        const std::size_t dot = name.rfind(".gl");
        if (dot != std::string::npos) {
            name = name.substr(0, dot);
            const std::size_t under = name.rfind('_');
            if (under != std::string::npos) {
                name = name.substr(under + 1);
            }
        }
        return where + "/" + name + ".bref";
    }

}  // namespace bolt
