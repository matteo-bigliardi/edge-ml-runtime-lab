#include "tinytensor/nn.hpp"
#include "tinytensor/ops.hpp"
#include "tinytensor/optim.hpp"
#include "tinytensor/tensor.hpp"

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <stdexcept>
#include <vector>

using tinytensor::Tensor;
using tinytensor::nn::Linear;
using tinytensor::optim::SGD;
using tinytensor::testing::values;

namespace {

Tensor parameter(Tensor tensor) {
    tensor.set_requires_grad(true);
    return tensor;
}

}  // namespace

TEST_CASE("SGD subtracts the learning rate times the gradient", "[optim][sgd]") {
    const Tensor p = parameter(Tensor::from_vector({3}, {1.0F, 2.0F, 3.0F}));
    SGD sgd({p}, 0.25F);

    // d/dp sum(p * p) = 2p = [2, 4, 6]; times 0.25 is exact in float.
    tinytensor::sum(p * p).backward();
    sgd.step();

    CHECK(values(p) == std::vector<float>{0.5F, 1.0F, 1.5F});
}

TEST_CASE("SGD leaves parameters without a gradient untouched", "[optim][sgd]") {
    const Tensor used = parameter(Tensor::ones({2}));
    const Tensor unused = parameter(Tensor::ones({2}));
    SGD sgd({used, unused}, 0.5F);

    tinytensor::sum(used).backward();
    sgd.step();

    CHECK(values(used) == std::vector<float>{0.5F, 0.5F});
    CHECK(values(unused) == std::vector<float>{1.0F, 1.0F});
}

TEST_CASE("SGD zero_grad drops every gradient", "[optim][sgd]") {
    const Tensor a = parameter(Tensor::ones({2}));
    const Tensor b = parameter(Tensor::ones({2}));
    SGD sgd({a, b}, 0.1F);

    tinytensor::sum(a * b).backward();
    REQUIRE(a.grad().has_value());
    REQUIRE(b.grad().has_value());
    sgd.zero_grad();

    CHECK_FALSE(a.grad().has_value());
    CHECK_FALSE(b.grad().has_value());
}

TEST_CASE("SGD updates the layer its parameters came from", "[optim][sgd]") {
    const Linear layer(2, 1, 1);
    const std::vector<float> before = values(layer.bias());
    SGD sgd(layer.parameters(), 0.5F);

    // The bias is added to one row with weight one: its gradient is 1.
    tinytensor::sum(layer.forward(Tensor::ones({1, 2}))).backward();
    sgd.step();

    CHECK(values(layer.bias()) == std::vector<float>{before[0] - 0.5F});
}

TEST_CASE("SGD rejects a learning rate that is not positive and finite", "[optim][sgd]") {
    const std::vector<Tensor> params{parameter(Tensor::ones({1}))};

    CHECK_THROWS_AS(SGD(params, 0.0F), std::invalid_argument);
    CHECK_THROWS_AS(SGD(params, -0.1F), std::invalid_argument);
    CHECK_THROWS_AS(SGD(params, std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
    CHECK_THROWS_AS(SGD(params, std::numeric_limits<float>::infinity()), std::invalid_argument);
}
