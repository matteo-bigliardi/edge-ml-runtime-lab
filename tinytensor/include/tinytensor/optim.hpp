#pragma once

#include "tinytensor/tensor.hpp"

#include <vector>

namespace tinytensor::optim {

/// Plain stochastic gradient descent: p -= learning_rate * grad(p).
///
/// It holds handles to the parameters, so updating them updates whatever
/// layer they came from. The update writes the values in place and calls no
/// operation, so it records nothing in any graph. Like any in-place write,
/// it invalidates the graphs that used the old values: call backward() before
/// step(), and build the next forward pass afterwards.
class SGD {
public:
    /// Throws std::invalid_argument unless the learning rate is positive and
    /// finite.
    SGD(std::vector<Tensor> parameters, float learning_rate);

    /// Updates every parameter that has a gradient; the others are left as
    /// they are, as in PyTorch.
    void step();

    /// Drops the gradient of every parameter, ready for the next backward().
    void zero_grad() noexcept;

private:
    std::vector<Tensor> parameters_;
    float learning_rate_;
};

}  // namespace tinytensor::optim
