// Pinned llama.cpp internal API. Replace the selected SwiGLU suffix, between requests.
#include "llama-model.h"
#include <fstream>
#include <cstdlib>

class SpecialistBank {
    std::vector<ggml_tensor *> slots;
    std::vector<char> weights;
    size_t stride = 0;
    int active = -1;
public:
    SpecialistBank(llama_model * model, const char * path) {
        const char * depth = std::getenv("DRAFT_LAYERS");
        const int count = depth ? std::stoi(depth) : 1;
        if (count != 1 && count != 6 && count != 12) throw std::runtime_error("bad layer count");
        for (int layer = 12-count; layer < 12; ++layer) {
            for (const auto * op : {"gate", "up", "down"}) {
                auto name = "blk." + std::to_string(layer) + ".ffn_" + op + ".weight";
                auto * t = model->get_tensor(name.c_str());
                if (!t || !ggml_backend_buffer_is_host(t->buffer) ||
                    (t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_Q6_K && t->type != GGML_TYPE_Q4_K))
                    throw std::runtime_error("unexpected FFN layout");
                slots.push_back(const_cast<ggml_tensor *>(t));
                stride += ggml_nbytes(t);
            }
        }
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        auto n = file.tellg();
        if (n <= 0 || size_t(n) % stride || size_t(n) > 24*stride)
            throw std::runtime_error("invalid expert file");
        weights.resize(size_t(n));
        file.seekg(0);
        if (!file.read(weights.data(), n)) throw std::runtime_error("short expert file");
    }
    void select(int id) {
        if (id < 0 || size_t(id) >= weights.size()/stride) throw std::runtime_error("invalid route");
        if (active == id) return;
        auto * src = weights.data() + id*stride;
        for (auto * t : slots) {
            const size_t bytes = ggml_nbytes(t);
            ggml_backend_tensor_set(t, src, 0, bytes);
            src += bytes;
        }
        active = id;
    }
};
