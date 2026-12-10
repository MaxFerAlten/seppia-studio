#include "models/qwen4/loop_adapter.h"
#include "test_support.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace qwen4 = seppia::models::qwen4;

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s <loop-adapter.safetensors> [--compact]\n"
                 "  Loads a strata_dual_coda_loop_v1 Qwen4 loop adapter and prints the\n"
                 "  FP32 checksums (sum of all stored post-fold elements) per tensor group.\n"
                 "  Example: %s /home/mrnobody/strata/qwen4/model/Qwen4-35B-A3B-Loop.safetensors\n",
                 argv0, argv0);
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = nullptr;
    qwen4::LoopProfile profile = qwen4::LoopProfile::universal;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--compact") == 0) {
            profile = qwen4::LoopProfile::compact;
        } else if (argv[i][0] == '-') {
            std::fprintf(stderr, "loop_adapter_load: unknown option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return EXIT_FAILURE;
        } else if (path == nullptr) {
            path = argv[i];
        } else {
            std::fprintf(stderr, "loop_adapter_load: unexpected extra argument '%s'\n", argv[i]);
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }
    if (path == nullptr) {
        std::fprintf(stderr, "loop_adapter_load: adapter path is required\n");
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    qwen4::LoopAdapter adapter;
    const qwen4::LoopLoadReport report = adapter.load(path, profile);
    if (!report.ok) {
        std::fprintf(stderr, "loop_adapter_load: load failed: %s\n", report.error.c_str());
        return EXIT_FAILURE;
    }

    std::printf("%s\n", report.summary().c_str());
    std::printf("file tensors: %zu, consumed tensors: %zu\n", report.file_tensors,
                report.consumed_tensors);
    for (const qwen4::LoopGroupChecksum& g : report.groups) {
        std::printf("  group %-22s tensors=%4zu elements=%10zu sum=%.17g\n", g.group.c_str(),
                    g.tensors, g.elements, g.sum);
    }

    return seppia::test::run("loop_adapter_load", [&] {
        SEPPIA_TEST_CHECK(adapter.loaded());
        SEPPIA_TEST_EQ(report.passes, 2);
        SEPPIA_TEST_EQ(report.lora_rank, qwen4::kLoopLoraRank);
        SEPPIA_TEST_EQ(report.mixer_rank, qwen4::kLoopMixerRank);
        SEPPIA_TEST_EQ(report.stream_dim, qwen4::kLoopStreamDim);
        SEPPIA_TEST_EQ(report.hidden, qwen4::kLoopHidden);
        SEPPIA_TEST_EQ(report.hc, qwen4::kLoopHc);
        SEPPIA_TEST_CHECK(report.consumed_tensors <= report.file_tensors);

        SEPPIA_TEST_EQ(adapter.mixers().size(), std::size_t{16});
        SEPPIA_TEST_EQ(adapter.core_loras().size(), std::size_t{64});  // 2 passes * 16 * 2
        SEPPIA_TEST_EQ(adapter.coda_loras().size(), std::size_t{24});  // 12 * 2
        SEPPIA_TEST_EQ(adapter.cd_omega().size(), std::size_t{12});

        for (int layer = report.core_begin; layer < report.core_end; ++layer) {
            const qwen4::LoopMixer* mixer = adapter.mixer(layer);
            SEPPIA_TEST_CHECK(mixer != nullptr);
            SEPPIA_TEST_EQ(mixer->norm.size(), static_cast<std::size_t>(report.hidden));
            SEPPIA_TEST_EQ(mixer->gate.size(), static_cast<std::size_t>(report.hidden));
            SEPPIA_TEST_EQ(mixer->mix_a.size(),
                           static_cast<std::size_t>(report.mixer_rank) * report.hidden);
            SEPPIA_TEST_EQ(mixer->mix_b.size(),
                           static_cast<std::size_t>(report.hidden) * report.mixer_rank);
            for (float g : mixer->gate) SEPPIA_TEST_CHECK(g > 0.0f && g < 1.0f);

            for (int pass = 1; pass <= report.passes; ++pass) {
                for (bool mlp : {false, true}) {
                    const qwen4::LoopLora* lora = adapter.core_lora(pass, layer, mlp);
                    SEPPIA_TEST_CHECK(lora != nullptr);
                    SEPPIA_TEST_EQ(lora->rank, report.lora_rank);
                    SEPPIA_TEST_EQ(lora->a.size(),
                                   static_cast<std::size_t>(report.lora_rank) * report.stream_dim);
                    SEPPIA_TEST_EQ(lora->b.size(),
                                   static_cast<std::size_t>(report.stream_dim) * report.lora_rank);
                }
            }
        }
        for (int layer = report.coda_begin; layer < report.coda_end; ++layer) {
            for (bool mlp : {false, true}) {
                const qwen4::LoopLora* lora = adapter.coda_lora(layer, mlp);
                SEPPIA_TEST_CHECK(lora != nullptr);
                SEPPIA_TEST_EQ(lora->rank, report.lora_rank);
            }
        }
        for (float omega : adapter.cd_omega()) {
            SEPPIA_TEST_CHECK(omega >= 0.0f && omega <= 1.0f);
        }
        SEPPIA_TEST_CHECK(adapter.mixer(report.core_begin - 1) == nullptr);
        SEPPIA_TEST_CHECK(adapter.mixer(report.core_end) == nullptr);
        SEPPIA_TEST_CHECK(adapter.core_lora(0, report.core_begin, false) == nullptr);
        SEPPIA_TEST_CHECK(adapter.core_lora(report.passes + 1, report.core_begin, false) ==
                          nullptr);
        SEPPIA_TEST_CHECK(adapter.coda_lora(report.coda_end, false) == nullptr);
    });
}
