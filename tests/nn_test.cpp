#include "tinytensor/nn.hpp"
#include "tinytensor/ops.hpp"
#include "tinytensor/tensor.hpp"

#include "test_helpers.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

using tinytensor::Shape;
using tinytensor::Tensor;
using tinytensor::nn::Linear;
using tinytensor::testing::values;

TEST_CASE("Linear holds a [in, out] weight and an [out] bias, both trainable", "[nn][linear]") {
    const Linear layer(3, 5, 1);

    CHECK(layer.weight().shape() == Shape{3, 5});
    CHECK(layer.bias().shape() == Shape{5});
    CHECK(layer.weight().requires_grad());
    CHECK(layer.bias().requires_grad());
    CHECK(values(layer.bias()) == std::vector<float>(5, 0.0F));
}

TEST_CASE("Linear computes x W + b", "[nn][linear]") {
    const Linear layer(2, 3, 1);
    std::vector<Tensor> params = layer.parameters();
    const std::vector<float> w{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::vector<float> b{0.5F, -0.5F, 1.0F};
    std::copy(w.begin(), w.end(), params[0].mutable_data().begin());
    std::copy(b.begin(), b.end(), params[1].mutable_data().begin());

    // [1, 1] W = [5, 7, 9]; [2, -1] W = [-2, -1, 0].
    const Tensor x = Tensor::from_vector({2, 2}, {1.0F, 1.0F, 2.0F, -1.0F});
    const Tensor y = layer.forward(x);

    CHECK(y.shape() == Shape{2, 3});
    CHECK(values(y) == std::vector<float>{5.5F, 6.5F, 10.0F, -1.5F, -1.5F, 1.0F});
}

TEST_CASE("Linear parameters share storage with the layer", "[nn][linear]") {
    const Linear layer(2, 2, 1);
    std::vector<Tensor> params = layer.parameters();

    params[0].mutable_data()[0] = 42.0F;
    params[1].mutable_data()[1] = -7.0F;

    CHECK(layer.weight().data()[0] == 42.0F);
    CHECK(layer.bias().data()[1] == -7.0F);
}

TEST_CASE("Linear initialisation is fixed by the seed", "[nn][linear]") {
    CHECK(values(Linear(4, 3, 7).weight()) == values(Linear(4, 3, 7).weight()));
    CHECK(values(Linear(4, 3, 7).weight()) != values(Linear(4, 3, 8).weight()));
}

TEST_CASE("Linear initialisation has the He standard deviation", "[nn][linear]") {
    // 20000 samples: the sample standard deviation is within about 0.5% of
    // the true one, so 3% leaves room without accepting a wrong scale.
    const Linear layer(200, 100, 3);
    double sum_of_squares = 0.0;
    for (const float value : layer.weight().data()) {
        sum_of_squares += static_cast<double>(value) * static_cast<double>(value);
    }
    const double std_dev = std::sqrt(sum_of_squares / 20000.0);

    CHECK_THAT(std_dev, Catch::Matchers::WithinRel(std::sqrt(2.0 / 200.0), 0.03));
}

TEST_CASE("Linear rejects non-positive sizes and inputs of the wrong width", "[nn][linear]") {
    CHECK_THROWS_AS(Linear(0, 3, 1), std::invalid_argument);
    CHECK_THROWS_AS(Linear(3, -1, 1), std::invalid_argument);

    const Linear layer(3, 2, 1);
    CHECK_THROWS_AS(layer.forward(Tensor::zeros({4, 2})), std::invalid_argument);
    CHECK_THROWS_AS(layer.forward(Tensor::zeros({3})), std::invalid_argument);
}

TEST_CASE("backward through Linear reaches its weight and bias", "[nn][linear]") {
    const Linear layer(3, 2, 1);

    tinytensor::sum(layer.forward(Tensor::ones({4, 3}))).backward();

    REQUIRE(layer.weight().grad().has_value());
    REQUIRE(layer.bias().grad().has_value());
    // Each output column sums four rows of ones: dW = x^T 1 = 4 everywhere,
    // and each bias entry was added to four rows.
    CHECK(values(*layer.weight().grad()) == std::vector<float>(6, 4.0F));
    CHECK(values(*layer.bias().grad()) == std::vector<float>(2, 4.0F));
}
