#include "tinytensor/optim.hpp"

#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace tinytensor::optim {

SGD::SGD(std::vector<Tensor> parameters, float learning_rate)
    : parameters_(std::move(parameters)), learning_rate_(learning_rate) {
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0F) {
        throw std::invalid_argument("SGD: the learning rate must be positive and finite, got " +
                                    std::to_string(learning_rate));
    }
}

void SGD::step() {
    for (Tensor& parameter : parameters_) {
        const std::optional<Tensor> grad = parameter.grad();
        if (!grad.has_value()) {
            continue;
        }
        const auto g = grad->data();
        const auto p = parameter.mutable_data();
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] -= learning_rate_ * g[i];
        }
    }
}

void SGD::zero_grad() noexcept {
    for (Tensor& parameter : parameters_) {
        parameter.zero_grad();
    }
}

}  // namespace tinytensor::optim
