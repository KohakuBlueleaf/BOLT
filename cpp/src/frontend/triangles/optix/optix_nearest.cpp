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

    // A pipeline of one module's programs: its raygen, the miss, the hit group of the closest hit and the skipped
    // planes' any-hit (optix_trace.cuh), and the device's block of its launch's parameters.
    struct OptixNearest::Program {
        OptixModule module = nullptr;
        OptixProgramGroup raygen = nullptr, miss = nullptr, hit = nullptr;
        OptixPipeline pipeline = nullptr;
        OptixShaderBindingTable sbt{};
        DeviceBlock records, params;
        StackSizes stack;

        Program() = default;
        Program(const Program&) = delete;
        Program& operator=(const Program&) = delete;
        ~Program() {
            if (pipeline) {
                optixPipelineDestroy(pipeline);
            }
            for (OptixProgramGroup g : {raygen, miss, hit}) {
                if (g) {
                    optixProgramGroupDestroy(g);
                }
            }
            if (module) {
                optixModuleDestroy(module);
            }
        }
    };

    struct OptixNearest::Impl {
        OptixDeviceContext context = nullptr;
        DeviceBlock gas, handles;
        const Cell* cells = nullptr;
        Real ms = 0;
        // The batch's pipeline, and the walks' (made at their first launch).
        std::unique_ptr<Program> nearest, walk;
        ~Impl() {
            nearest.reset();
            walk.reset();
            if (context) {
                optixDeviceContextDestroy(context);
            }
        }
    };

    namespace {

        // The pipeline of the module at `ptx` (its raygen `raygen`, launch parameters of `params_bytes`), its stack
        // sizes those of one level of trace.
        std::unique_ptr<OptixNearest::Program> make_program(OptixDeviceContext context, const char* ptx_path,
                                                            const char* raygen, std::size_t params_bytes) {
            auto pr = std::make_unique<OptixNearest::Program>();
            OptixNearest::Program& p = *pr;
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
            const std::string ptx = read_file(ptx_path);
            char log[4096];
            std::size_t log_size = sizeof log;
            check_optix(optixModuleCreate(context, &module_options, &pipeline_options, ptx.c_str(), ptx.size(), log,
                                          &log_size, &p.module),
                        std::string("optixModuleCreate: ") + log);
            OptixProgramGroupOptions group_options{};
            const auto make_group = [&](const OptixProgramGroupDesc& desc, OptixProgramGroup* out) {
                log_size = sizeof log;
                check_optix(optixProgramGroupCreate(context, &desc, 1, &group_options, log, &log_size, out),
                            std::string("optixProgramGroupCreate: ") + log);
            };
            OptixProgramGroupDesc desc{};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = p.module;
            desc.raygen.entryFunctionName = raygen;
            make_group(desc, &p.raygen);
            desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
            desc.miss.module = p.module;
            desc.miss.entryFunctionName = "__miss__none";
            make_group(desc, &p.miss);
            desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            desc.hitgroup.moduleCH = p.module;
            desc.hitgroup.entryFunctionNameCH = "__closesthit__nearest";
            desc.hitgroup.moduleAH = p.module;
            desc.hitgroup.entryFunctionNameAH = "__anyhit__skip_planes";
            make_group(desc, &p.hit);
            OptixProgramGroup groups[3] = {p.raygen, p.miss, p.hit};
            OptixPipelineLinkOptions link{};
            link.maxTraceDepth = 1;
            log_size = sizeof log;
            check_optix(optixPipelineCreate(context, &pipeline_options, &link, groups, 3, log, &log_size, &p.pipeline),
                        std::string("optixPipelineCreate: ") + log);
            // The stacks: the raygen's continuation stack (its values live across a trace, its local arrays) and
            // the hit programs' of one trace; no direct or continuation callables.
            OptixStackSizes stack{};
            for (OptixProgramGroup g : groups) {
                check_optix(optixUtilAccumulateStackSizes(g, &stack, p.pipeline), "optixUtilAccumulateStackSizes");
            }
            unsigned dc_traversal = 0, dc_state = 0, continuation = 0;
            check_optix(optixUtilComputeStackSizes(&stack, 1, 0, 0, &dc_traversal, &dc_state, &continuation),
                        "optixUtilComputeStackSizes");
            check_optix(optixPipelineSetStackSize(p.pipeline, dc_traversal, dc_state, continuation, 1),
                        "optixPipelineSetStackSize");
            p.stack = {stack.cssRG, stack.cssCH, stack.cssAH, stack.cssMS, continuation};
            Record rg, ms, hg;
            check_optix(optixSbtRecordPackHeader(p.raygen, &rg), "pack raygen");
            check_optix(optixSbtRecordPackHeader(p.miss, &ms), "pack miss");
            check_optix(optixSbtRecordPackHeader(p.hit, &hg), "pack hit");
            const std::size_t record = sizeof(Record);
            p.records.allocate(3 * record);
            check(cudaMemcpy(p.records.data, &rg, record, cudaMemcpyHostToDevice), "copy to the device");
            check(cudaMemcpy(p.records.data + record, &ms, record, cudaMemcpyHostToDevice), "copy to the device");
            check(cudaMemcpy(p.records.data + 2 * record, &hg, record, cudaMemcpyHostToDevice), "copy to the device");
            p.sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(p.records.data);
            p.sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(p.records.data + record);
            p.sbt.missRecordStrideInBytes = static_cast<unsigned>(record);
            p.sbt.missRecordCount = 1;
            p.sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(p.records.data + 2 * record);
            p.sbt.hitgroupRecordStrideInBytes = static_cast<unsigned>(record);
            p.sbt.hitgroupRecordCount = 1;
            p.params.allocate(params_bytes);
            return pr;
        }

    }  // namespace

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

        im.nearest = make_program(im.context, BOLT_OPTIX_NEAREST_PTX, "__raygen__nearest", sizeof(OptixNearestParams));
        im.ms = ms_since(t0);
    }

    OptixNearest::~OptixNearest() = default;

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
        const Program& pr = *im.nearest;
        OptixNearestParams* at = reinterpret_cast<OptixNearestParams*>(pr.params.data);
        put_params(at, p, stream);
        check_optix(optixLaunch(pr.pipeline, stream, reinterpret_cast<CUdeviceptr>(at), sizeof(OptixNearestParams),
                                &pr.sbt, static_cast<unsigned>(capacity), 1, 1),
                    "optixLaunch");
    }

    void OptixNearest::load_walks() {
        Impl& im = *impl_;
        if (!im.walk) {
            im.walk = make_program(im.context, BOLT_OPTIX_WALK_PTX, "__raygen__walk", sizeof(OptixWalkParams));
        }
    }

    void OptixNearest::launch_walks(const Run& run, void* stream_in) {
        load_walks();
        if (run.walked <= 0) {
            return;
        }
        const Impl& im = *impl_;
        const cudaStream_t stream = static_cast<cudaStream_t>(stream_in);
        const Program& pr = *im.walk;
        OptixWalkParams* at = reinterpret_cast<OptixWalkParams*>(pr.params.data);
        put_params(at, OptixWalkParams{reinterpret_cast<const OptixTraversableHandle*>(im.handles.data), run}, stream);
        check_optix(optixLaunch(pr.pipeline, stream, reinterpret_cast<CUdeviceptr>(at), sizeof(OptixWalkParams),
                                &pr.sbt, static_cast<unsigned>(run.walked), 1, 1),
                    "optixLaunch");
    }

    OptixNearest::StackSizes OptixNearest::walk_stack() const {
        return impl_->walk ? impl_->walk->stack : StackSizes{};
    }

    std::size_t OptixNearest::bytes() const {
        return impl_->gas.size;
    }

    Real OptixNearest::build_ms() const {
        return impl_->ms;
    }

}  // namespace bolt::device_walk
