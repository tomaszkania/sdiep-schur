// Optional CPU backend for the unnormalised Sylvester transform.
// Build instructions are in large_scale_experiments.py. The input is a
// contiguous array of n doubles, n a positive power of two, checked by Python.
#include <cstddef>

namespace {
void transform(double* data, std::size_t n) {
    if (n > 8192) {
        const std::size_t half = n / 2;
        transform(data, half);
        transform(data + half, half);
        for (std::size_t i = 0; i < half; ++i) {
            const double a = data[i], b = data[i + half];
            data[i] = a + b;
            data[i + half] = a - b;
        }
        return;
    }
    for (std::size_t h = 1; h < n; h *= 2) {
        for (std::size_t start = 0; start < n; start += 2 * h) {
            double* block = data + start;
            for (std::size_t i = 0; i < h; ++i) {
                const double a = block[i], b = block[i + h];
                block[i] = a + b;
                block[i + h] = a - b;
            }
        }
    }
}
}  // namespace

extern "C" void sdiep_fwht(double* data, std::size_t n) {
    transform(data, n);
}
