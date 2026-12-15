#include "tinytensor/nn.hpp"
#include "tinytensor/no_grad.hpp"
#include "tinytensor/ops.hpp"
#include "tinytensor/optim.hpp"
#include "tinytensor/tensor.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using tinytensor::Tensor;
using tinytensor::nn::Linear;
using tinytensor::optim::SGD;

namespace {

/// XOR: the smallest problem a linear model cannot solve, so a loss that
/// reaches zero shows that the hidden layer, the relu and the backward pass
/// through both are doing their job.
struct XorMlp {
    explicit XorMlp(std::uint64_t seed) : hidden(2, 8, seed), output(8, 1, seed + 1) {}

    Tensor forward(const Tensor& x) const {
        return output.forward(tinytensor::relu(hidden.forward(x)));
    }

    std::vector<Tensor> parameters() const {
        std::vector<Tensor> params = hidden.parameters();
        for (const Tensor& p : output.parameters()) {
            params.push_back(p);
        }
        return params;
    }

    Linear hidden;
    Linear output;
};

const Tensor& xor_inputs() {
    static const Tensor inputs =
        Tensor::from_vector({4, 2}, {0.0F, 0.0F, 0.0F, 1.0F, 1.0F, 0.0F, 1.0F, 1.0F});
    return inputs;
}

const Tensor& xor_targets() {
    static const Tensor targets = Tensor::from_vector({4, 1}, {0.0F, 1.0F, 1.0F, 0.0F});
    return targets;
}

/// Full-batch training; returns the loss before every update.
std::vector<float> train(XorMlp& model, int epochs, float learning_rate) {
    SGD sgd(model.parameters(), learning_rate);
    std::vector<float> losses;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        sgd.zero_grad();
        const Tensor loss = tinytensor::mse_loss(model.forward(xor_inputs()), xor_targets());
        losses.push_back(loss.item());
        loss.backward();
        sgd.step();
    }
    return losses;
}

}  // namespace

TEST_CASE("an MLP learns XOR to near-zero loss, for several seeds", "[training]") {
    // Not one hand-picked seed: in a sweep of seeds 1-50, 46 converged and 4
    // stalled on the plateau where some relu units die (loss 0.125 or 1/6),
    // a known trait of tiny relu nets on XOR rather than a bug. Seeds 1-5 all
    // reach below 1e-8 within 500 epochs; the threshold leaves four orders
    // of magnitude for compilers whose randn differs in the last bit.
    const auto seed = static_cast<std::uint64_t>(GENERATE(1, 2, 3, 4, 5));
    XorMlp model(seed);

    const std::vector<float> losses = train(model, 500, 0.1F);

    INFO("seed " << seed << ": loss " << losses.front() << " -> " << losses.back());
    CHECK(losses.front() > 0.1F);
    CHECK(losses.back() < 1e-4F);

    const tinytensor::NoGradGuard no_grad;
    const Tensor prediction = model.forward(xor_inputs());
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(std::abs(prediction.data()[i] - xor_targets().data()[i]) < 0.05F);
    }
}

TEST_CASE("training is deterministic for a fixed seed", "[training]") {
    // Bit for bit, on one machine: no threads, a fixed summation order, and
    // a seeded initialisation. Across standard libraries only randn's last
    // bit can differ.
    XorMlp first(1);
    XorMlp second(1);

    CHECK(train(first, 50, 0.1F) == train(second, 50, 0.1F));
}
