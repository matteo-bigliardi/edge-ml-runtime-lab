#pragma once

#include "tinytensor/tensor.hpp"

#include <cstdint>
#include <vector>

namespace tinytensor::nn {

/// A fully connected layer: y = x W + b, for x of shape [n, in_features].
///
/// W is stored as [in_features, out_features], the transpose of PyTorch's
/// layout, so the forward pass is a plain matmul: the library has no
/// transpose, and contiguous tensors only. Copying weights to or from
/// PyTorch means transposing W.
///
/// W starts as He-normal, N(0, 2 / in_features), the usual choice in front of
/// a relu; b starts at zero. Both are leaves that require a gradient.
class Linear {
public:
    /// Throws std::invalid_argument unless both sizes are positive.
    Linear(std::int64_t in_features, std::int64_t out_features, std::uint64_t seed);

    /// Throws std::invalid_argument if `input` is not [n, in_features].
    [[nodiscard]] Tensor forward(const Tensor& input) const;

    [[nodiscard]] const Tensor& weight() const noexcept { return weight_; }
    [[nodiscard]] const Tensor& bias() const noexcept { return bias_; }

    /// Handles to W and b, which share their storage: an optimizer that
    /// updates these updates the layer.
    [[nodiscard]] std::vector<Tensor> parameters() const { return {weight_, bias_}; }

private:
    Tensor weight_;
    Tensor bias_;
};

}  // namespace tinytensor::nn
