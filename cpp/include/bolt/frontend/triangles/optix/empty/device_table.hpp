// The empty space's table (backend/empty/table.hpp) made on an NVIDIA GPU (CUDA): the same nodes, landings and sums
// as empty_table's, the sums added in no fixed order. Single precision. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <memory>

#include "bolt/backend/empty/table.hpp"

namespace bolt {

    // The time of each part of table_on_device in milliseconds (the host's clock, the device waited for at the end
    // of each part), and what it took.
    struct DeviceTableTimes {
        // The interface as flat arrays, and their way up; the faces each out-entry can meet.
        Real flatten = 0.0, upload = 0.0, reach = 0.0;
        // Over the batches of out-entries: the nodes, their landings, the sums by entry.
        Real nodes = 0.0, land = 0.0, sums = 0.0;
        Real total = 0.0;
        // The batches made, of them those that outgrew a buffer and were made again smaller, the chunks of nodes that
        // did; the launches of landings.
        int batches = 0, outgrown = 0, halved = 0, launches = 0;
        // The nodes landed, their fragments and the pieces these may meet; the fragments handed on to a later launch.
        long long leaves = 0, fragments = 0, pairs = 0, handed_on = 0;
        // The most memory of the device the table held, in bytes (the kernels' own stacks apart).
        long long device_bytes = 0;
    };

    // The table in the device's memory, its values in the order (out-entry, in-entry), and by entry what an out-entry
    // has besides them. The kernels' buffers are given back.
    class DeviceTable {
    public:
        struct Held;
        explicit DeviceTable(std::unique_ptr<Held> held);
        DeviceTable(DeviceTable&&) noexcept;
        DeviceTable& operator=(DeviceTable&&) noexcept;
        ~DeviceTable();
        // The table brought to the host; from any thread, one at a time.
        EmptyTable host() const;

    private:
        std::unique_ptr<Held> held_;
    };

    // The table of `itf` with the s x s rule and the tolerance c, as empty_table(itf, s, c) (no cover; of the counts
    // only the directions and the values). Throws std::runtime_error, saying which, for an interface that has more
    // than the kernels' room: directions a side, vertices a polygon.
    DeviceTable table_on_device(const Interface& itf, int s, Real c, DeviceTableTimes* times = nullptr);

}  // namespace bolt
