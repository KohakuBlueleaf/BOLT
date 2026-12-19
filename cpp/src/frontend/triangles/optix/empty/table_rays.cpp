// The pipeline of the table's rays (device_table.hpp, TablePipeline) and the structure they are traced against
// (table_rays.hpp).
#include "table_rays.hpp"

#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../device_memory.hpp"
#include "../optix_context.hpp"

namespace bolt {

    namespace {

        using namespace device_table;
        using device_walk::check;
        using device_walk::DeviceBlock;

        void check_optix(OptixResult r, const char* what) {
            if (r != OPTIX_SUCCESS) {
                throw std::runtime_error(std::string("table_rays: ") + what + ": " + optixGetErrorName(r));
            }
        }
        struct Record {
            alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        };

    }  // namespace

    struct TablePipeline::Impl {
        std::shared_ptr<OptixDeviceContext_t> held;
        OptixDeviceContext context = nullptr;
        OptixModule module = nullptr;
        OptixProgramGroup groups[3] = {nullptr, nullptr, nullptr};
        OptixPipeline pipeline = nullptr;
        OptixShaderBindingTable sbt{};
        DeviceBlock records;
        Real ms = 0;
        ~Impl() {
            if (pipeline) {
                optixPipelineDestroy(pipeline);
            }
            for (OptixProgramGroup g : groups) {
                if (g) {
                    optixProgramGroupDestroy(g);
                }
            }
            if (module) {
                optixModuleDestroy(module);
            }
        }
    };

    TablePipeline::TablePipeline() : impl_(std::make_unique<Impl>()) {
        Impl& im = *impl_;
        const auto t0 = device_walk::Clock::now();
        im.held = shared_optix_context();
        im.context = im.held.get();
        OptixModuleCompileOptions module_options{};
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions pipeline_options{};
        pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_options.numPayloadValues = 0;
        pipeline_options.numAttributeValues = 2;
        pipeline_options.pipelineLaunchParamsVariableName = "params";
        pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        std::ifstream in(BOLT_OPTIX_TABLE_PTX, std::ios::binary);
        std::ostringstream text;
        text << in.rdbuf();
        const std::string ptx = text.str();
        char log[4096];
        std::size_t log_size = sizeof log;
        if (optixModuleCreate(im.context, &module_options, &pipeline_options, ptx.c_str(), ptx.size(), log, &log_size,
                              &im.module) != OPTIX_SUCCESS) {
            throw std::runtime_error(std::string("table_rays: optixModuleCreate: ") + log);
        }
        OptixProgramGroupOptions group_options{};
        OptixProgramGroupDesc desc[3] = {};
        desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc[0].raygen.module = im.module;
        desc[0].raygen.entryFunctionName = "__raygen__land";
        desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        Record record[3];
        for (int k = 0; k < 3; ++k) {
            check_optix(
                optixProgramGroupCreate(im.context, &desc[k], 1, &group_options, nullptr, nullptr, &im.groups[k]),
                "optixProgramGroupCreate");
            check_optix(optixSbtRecordPackHeader(im.groups[k], &record[k]), "optixSbtRecordPackHeader");
        }
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
        check_optix(
            optixPipelineCreate(im.context, &pipeline_options, &link, im.groups, 3, nullptr, nullptr, &im.pipeline),
            "optixPipelineCreate");
        im.records.allocate(sizeof record);
        check(cudaMemcpy(im.records.data, record, sizeof record, cudaMemcpyHostToDevice), "the records up");
        const CUdeviceptr at = reinterpret_cast<CUdeviceptr>(im.records.data);
        im.sbt.raygenRecord = at;
        im.sbt.missRecordBase = at + sizeof(Record);
        im.sbt.missRecordStrideInBytes = sizeof(Record);
        im.sbt.missRecordCount = 1;
        im.sbt.hitgroupRecordBase = at + 2 * sizeof(Record);
        im.sbt.hitgroupRecordStrideInBytes = sizeof(Record);
        im.sbt.hitgroupRecordCount = 1;
        im.ms = device_walk::ms_since(t0);
    }
    TablePipeline::~TablePipeline() = default;
    Real TablePipeline::setup_ms() const {
        return impl_->ms;
    }

}  // namespace bolt

namespace bolt::device_table {

    struct SurfaceStructure::Impl {
        const TablePipeline::Impl* pipeline = nullptr;
        DeviceBlock params, gas, surface;
        OptixTraversableHandle handle = 0;
    };

    SurfaceStructure::SurfaceStructure(const TablePipeline& pipeline, const TableScene& scene, cudaStream_t s)
        : impl_(std::make_unique<Impl>()) {
        Impl& im = *impl_;
        im.pipeline = &pipeline.impl();
        const OptixDeviceContext context = im.pipeline->context;
        im.params.allocate(sizeof(RayParams));
        const std::size_t corner_count = static_cast<std::size_t>(scene.vertex_count + scene.face_count * FACE_ROOM),
                          triangle_count = static_cast<std::size_t>(scene.vertex_count - 2 * scene.polygon_count +
                                                                    scene.face_count * (FACE_ROOM - 2));
        DeviceBlock corners, triangles, temp;
        corners.allocate(corner_count * sizeof(V3));
        triangles.allocate(triangle_count * sizeof(Triangle));
        im.surface.allocate(triangle_count * sizeof(int));
        make_surfaces(scene,
                      {reinterpret_cast<V3*>(corners.data), reinterpret_cast<Triangle*>(triangles.data),
                       reinterpret_cast<int*>(im.surface.data)},
                      s);
        const CUdeviceptr vertices = reinterpret_cast<CUdeviceptr>(corners.data);
        const unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        OptixBuildInput input{};
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = sizeof(V3);
        input.triangleArray.numVertices = static_cast<unsigned>(corner_count);
        input.triangleArray.vertexBuffers = &vertices;
        input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        input.triangleArray.indexStrideInBytes = sizeof(Triangle);
        input.triangleArray.numIndexTriplets = static_cast<unsigned>(triangle_count);
        input.triangleArray.indexBuffer = reinterpret_cast<CUdeviceptr>(triangles.data);
        input.triangleArray.flags = &flags;
        input.triangleArray.numSbtRecords = 1;
        OptixAccelBuildOptions build{};
        build.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        build.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};
        check_optix(optixAccelComputeMemoryUsage(context, &build, &input, 1, &sizes), "optixAccelComputeMemoryUsage");
        temp.allocate(sizes.tempSizeInBytes);
        im.gas.allocate(sizes.outputSizeInBytes);
        check_optix(optixAccelBuild(context, s, &build, &input, 1, reinterpret_cast<CUdeviceptr>(temp.data),
                                    sizes.tempSizeInBytes, reinterpret_cast<CUdeviceptr>(im.gas.data),
                                    sizes.outputSizeInBytes, &im.handle, nullptr, 0),
                    "optixAccelBuild");
        check(cudaStreamSynchronize(s), "the surfaces' structure");
    }

    SurfaceStructure::~SurfaceStructure() = default;

    void SurfaceStructure::land(const TableScene& scene, const Batch& batch, int nodes, cudaStream_t s) const {
        const Impl& im = *impl_;
        const RayParams p{scene, batch, im.handle, reinterpret_cast<const int*>(im.surface.data)};
        check(cudaMemcpyAsync(im.params.data, &p, sizeof p, cudaMemcpyHostToDevice, s), "a launch's parameters up");
        check_optix(optixLaunch(im.pipeline->pipeline, s, reinterpret_cast<CUdeviceptr>(im.params.data), sizeof p,
                                &im.pipeline->sbt, static_cast<unsigned>(nodes), 1, 1),
                    "optixLaunch");
    }

}  // namespace bolt::device_table
