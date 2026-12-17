// The host side of the OptiX nearest-hit batch (optix_nearest.hpp): the cells' triangles gathered from their pieces,
// one acceleration structure a cell built and compacted, the pipeline of optix_nearest_programs.cu, and the launch.
#include "optix_nearest.hpp"

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "device_memory.hpp"
#include "optix_nearest_params.hpp"

namespace bolt::device_walk {

    namespace {

        void check_optix(OptixResult r, const std::string& what) {
            if (r != OPTIX_SUCCESS) {
                throw std::runtime_error("optix_nearest: " + what + ": " + optixGetErrorName(r));
            }
        }

        std::string read_file(const std::string& path) {
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                throw std::runtime_error("optix_nearest: cannot read the module " + path);
            }
            std::ostringstream s;
            s << in.rdbuf();
            return s.str();
        }

        struct Record {
            alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        };

        std::size_t aligned(std::size_t bytes) {
            return (bytes + OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT - 1) / OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT *
                   OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT;
        }

    }  // namespace

    struct OptixNearest::Impl {
        OptixDeviceContext context = nullptr;
        OptixModule module = nullptr;
        OptixProgramGroup raygen = nullptr, miss = nullptr, hit = nullptr;
        OptixPipeline pipeline = nullptr;
        OptixShaderBindingTable sbt{};
        DeviceBlock gas, handles, records, params;
        const Cell* cells = nullptr;
        Real ms = 0;
    };

    OptixNearest::OptixNearest(const Cell* cells, const std::vector<int>& piece_counts, void* stream_in)
        : impl_(std::make_unique<Impl>()) {
        Impl& im = *impl_;
        const auto t0 = Clock::now();
        const cudaStream_t stream = static_cast<cudaStream_t>(stream_in);
        im.cells = cells;
        check(cudaFree(nullptr), "cudaFree");
        check_optix(optixInit(), "optixInit");
        OptixDeviceContextOptions options{};
        check_optix(optixDeviceContextCreate(nullptr, &options, &im.context), "optixDeviceContextCreate");

        // The corners.
        const int n_cells = static_cast<int>(piece_counts.size());
        std::vector<int> first(static_cast<std::size_t>(n_cells) + 1, 0);
        for (int c = 0; c < n_cells; ++c) {
            first[static_cast<std::size_t>(c) + 1] = first[static_cast<std::size_t>(c)] + piece_counts[c];
        }
        const int n_pieces = first.back();
        DeviceBlock corners, firsts;
        corners.allocate(static_cast<std::size_t>(n_pieces) * 3 * sizeof(V3));
        firsts.allocate(first.size() * sizeof(int));
        check(cudaMemcpyAsync(firsts.data, first.data(), first.size() * sizeof(int), cudaMemcpyHostToDevice, stream),
              "copy to the device");
        if (n_pieces > 0) {
            gather_corners(cells, reinterpret_cast<const int*>(firsts.data), n_cells, n_pieces,
                           reinterpret_cast<V3*>(corners.data), stream);
        }

        // One structure a cell with pieces, built into one block, then compacted into another.
        const unsigned geometry_flags = OPTIX_GEOMETRY_FLAG_NONE;
        std::vector<CUdeviceptr> vertex_of(static_cast<std::size_t>(n_cells));
        std::vector<OptixBuildInput> inputs(static_cast<std::size_t>(n_cells));
        OptixAccelBuildOptions build{};
        build.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        build.operation = OPTIX_BUILD_OPERATION_BUILD;
        std::vector<std::size_t> out_at(static_cast<std::size_t>(n_cells), 0), out_bytes(out_at);
        std::size_t out_size = 0, temp_size = 0;
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            if (piece_counts[i] == 0) {
                continue;
            }
            vertex_of[i] = reinterpret_cast<CUdeviceptr>(corners.data) + 3 * sizeof(V3) * first[i];
            OptixBuildInput& in = inputs[i];
            in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
            in.triangleArray.vertexStrideInBytes = sizeof(V3);
            in.triangleArray.numVertices = static_cast<unsigned>(3 * piece_counts[i]);
            in.triangleArray.vertexBuffers = &vertex_of[i];
            in.triangleArray.flags = &geometry_flags;
            in.triangleArray.numSbtRecords = 1;
            OptixAccelBufferSizes sizes{};
            check_optix(optixAccelComputeMemoryUsage(im.context, &build, &in, 1, &sizes),
                        "optixAccelComputeMemoryUsage");
            out_at[i] = out_size;
            out_bytes[i] = sizes.outputSizeInBytes;
            out_size += aligned(sizes.outputSizeInBytes);
            temp_size = std::max(temp_size, sizes.tempSizeInBytes);
        }
        DeviceBlock temp, built, compacted_sizes;
        temp.allocate(temp_size);
        built.allocate(out_size);
        compacted_sizes.allocate(static_cast<std::size_t>(n_cells) * sizeof(std::size_t));
        std::vector<OptixTraversableHandle> handle(static_cast<std::size_t>(n_cells), 0);
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            if (piece_counts[i] == 0) {
                continue;
            }
            OptixAccelEmitDesc emit{};
            emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
            emit.result = reinterpret_cast<CUdeviceptr>(compacted_sizes.data) + i * sizeof(std::size_t);
            check_optix(optixAccelBuild(im.context, stream, &build, &inputs[i], 1,
                                        reinterpret_cast<CUdeviceptr>(temp.data), temp_size,
                                        reinterpret_cast<CUdeviceptr>(built.data) + out_at[i], out_bytes[i], &handle[i],
                                        &emit, 1),
                        "optixAccelBuild");
        }
        std::vector<std::size_t> compact(static_cast<std::size_t>(n_cells), 0);
        check(cudaMemcpyAsync(compact.data(), compacted_sizes.data, compact.size() * sizeof(std::size_t),
                              cudaMemcpyDeviceToHost, stream),
              "copy from the device");
        check(cudaStreamSynchronize(stream), "the structures' builds");
        std::vector<std::size_t> compact_at(static_cast<std::size_t>(n_cells), 0);
        std::size_t compact_size = 0;
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            if (piece_counts[i] == 0) {
                continue;
            }
            compact_at[i] = compact_size;
            compact_size += aligned(compact[i]);
        }
        im.gas.allocate(compact_size);
        for (int c = 0; c < n_cells; ++c) {
            const std::size_t i = static_cast<std::size_t>(c);
            if (piece_counts[i] == 0) {
                continue;
            }
            check_optix(optixAccelCompact(im.context, stream, handle[i],
                                          reinterpret_cast<CUdeviceptr>(im.gas.data) + compact_at[i], compact[i],
                                          &handle[i]),
                        "optixAccelCompact");
        }
        im.handles.allocate(handle.size() * sizeof(OptixTraversableHandle));
        check(cudaMemcpyAsync(im.handles.data, handle.data(), handle.size() * sizeof(OptixTraversableHandle),
                              cudaMemcpyHostToDevice, stream),
              "copy to the device");
        check(cudaStreamSynchronize(stream), "the structures' compaction");

        // The pipeline.
        OptixModuleCompileOptions module_options{};
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions pipeline_options{};
        pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_options.numPayloadValues = 5;
        pipeline_options.numAttributeValues = 2;
        pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_options.pipelineLaunchParamsVariableName = "params";
        pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        const std::string ptx = read_file(BOLT_OPTIX_NEAREST_PTX);
        char log[4096];
        std::size_t log_size = sizeof log;
        check_optix(optixModuleCreate(im.context, &module_options, &pipeline_options, ptx.c_str(), ptx.size(), log,
                                      &log_size, &im.module),
                    std::string("optixModuleCreate: ") + log);
        OptixProgramGroupOptions group_options{};
        const auto make_group = [&](const OptixProgramGroupDesc& desc, OptixProgramGroup* out) {
            log_size = sizeof log;
            check_optix(optixProgramGroupCreate(im.context, &desc, 1, &group_options, log, &log_size, out),
                        std::string("optixProgramGroupCreate: ") + log);
        };
        OptixProgramGroupDesc desc{};
        desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc.raygen.module = im.module;
        desc.raygen.entryFunctionName = "__raygen__nearest";
        make_group(desc, &im.raygen);
        desc = {};
        desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc.miss.module = im.module;
        desc.miss.entryFunctionName = "__miss__none";
        make_group(desc, &im.miss);
        desc = {};
        desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc.hitgroup.moduleCH = im.module;
        desc.hitgroup.entryFunctionNameCH = "__closesthit__nearest";
        desc.hitgroup.moduleAH = im.module;
        desc.hitgroup.entryFunctionNameAH = "__anyhit__skip_planes";
        make_group(desc, &im.hit);
        OptixProgramGroup groups[3] = {im.raygen, im.miss, im.hit};
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
        log_size = sizeof log;
        check_optix(optixPipelineCreate(im.context, &pipeline_options, &link, groups, 3, log, &log_size, &im.pipeline),
                    std::string("optixPipelineCreate: ") + log);
        OptixStackSizes stack{};
        for (OptixProgramGroup g : groups) {
            check_optix(optixUtilAccumulateStackSizes(g, &stack, im.pipeline), "optixUtilAccumulateStackSizes");
        }
        unsigned dc_traversal = 0, dc_state = 0, continuation = 0;
        check_optix(optixUtilComputeStackSizes(&stack, 1, 0, 0, &dc_traversal, &dc_state, &continuation),
                    "optixUtilComputeStackSizes");
        check_optix(optixPipelineSetStackSize(im.pipeline, dc_traversal, dc_state, continuation, 1),
                    "optixPipelineSetStackSize");
        Record rg, ms, hg;
        check_optix(optixSbtRecordPackHeader(im.raygen, &rg), "pack raygen");
        check_optix(optixSbtRecordPackHeader(im.miss, &ms), "pack miss");
        check_optix(optixSbtRecordPackHeader(im.hit, &hg), "pack hit");
        const std::size_t record = sizeof(Record);
        im.records.allocate(3 * record);
        check(cudaMemcpy(im.records.data, &rg, record, cudaMemcpyHostToDevice), "copy to the device");
        check(cudaMemcpy(im.records.data + record, &ms, record, cudaMemcpyHostToDevice), "copy to the device");
        check(cudaMemcpy(im.records.data + 2 * record, &hg, record, cudaMemcpyHostToDevice), "copy to the device");
        im.sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(im.records.data);
        im.sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(im.records.data + record);
        im.sbt.missRecordStrideInBytes = static_cast<unsigned>(record);
        im.sbt.missRecordCount = 1;
        im.sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(im.records.data + 2 * record);
        im.sbt.hitgroupRecordStrideInBytes = static_cast<unsigned>(record);
        im.sbt.hitgroupRecordCount = 1;
        im.params.allocate(sizeof(OptixNearestParams));
        im.ms = ms_since(t0);
    }

    OptixNearest::~OptixNearest() {
        Impl& im = *impl_;
        if (im.pipeline) {
            optixPipelineDestroy(im.pipeline);
        }
        for (OptixProgramGroup g : {im.raygen, im.miss, im.hit}) {
            if (g) {
                optixProgramGroupDestroy(g);
            }
        }
        if (im.module) {
            optixModuleDestroy(im.module);
        }
        if (im.context) {
            optixDeviceContextDestroy(im.context);
        }
    }

    void OptixNearest::launch(const NearestQuery* queries, NearestHit* hits, const int* count, int capacity,
                              void* stream_in) const {
        const Impl& im = *impl_;
        if (capacity <= 0) {
            return;
        }
        const cudaStream_t stream = static_cast<cudaStream_t>(stream_in);
        // The parameters written on the stream by a kernel (its argument is taken by value, also into a graph).
        const OptixNearestParams p{reinterpret_cast<const OptixTraversableHandle*>(im.handles.data), im.cells, queries,
                                   hits, count};
        OptixNearestParams* at = reinterpret_cast<OptixNearestParams*>(im.params.data);
        put_params(at, p, stream);
        check_optix(optixLaunch(im.pipeline, stream, reinterpret_cast<CUdeviceptr>(at), sizeof(OptixNearestParams),
                                &im.sbt, static_cast<unsigned>(capacity), 1, 1),
                    "optixLaunch");
    }

    std::size_t OptixNearest::bytes() const {
        return impl_->gas.size;
    }

    Real OptixNearest::build_ms() const {
        return impl_->ms;
    }

}  // namespace bolt::device_walk
