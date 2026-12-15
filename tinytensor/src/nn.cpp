#include "tinytensor/nn.hpp"

#include "tinytensor/ops.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tinytensor::nn {
namespace {

Tensor he_normal(std::int64_t in_features, std::int64_t out_features, std::uint64_t seed) {
    if (in_features <= 0 || out_features <= 0) {
        throw std::invalid_argument("Linear: sizes must be positive, got " +
                                    std::to_string(in_features) + " -> " +
                                    std::to_string(out_features));
    }
    Tensor weight = Tensor::randn({in_features, out_features}, seed);
    const float scale = std::sqrt(2.0F / static_cast<float>(in_features));
    for (float& value : weight.mutable_data()) {
        value *= scale;
    }
    weight.set_requires_grad(true);
    return weight;
}

Tensor zero_bias(std::int64_t out_features) {
    Tensor bias = Tensor::zeros({out_features});
    bias.set_requires_grad(true);
    return bias;
}

}  // namespace

Linear::Linear(std::int64_t in_features, std::int64_t out_features, std::uint64_t seed)
    : weight_(he_normal(in_features, out_features, seed)), bias_(zero_bias(out_features)) {}

Tensor Linear::forward(const Tensor& input) const {
    return matmul(input, weight_) + bias_;
}

}  // namespace tinytensor::nn
