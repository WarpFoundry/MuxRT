// g++ -std=c++17 tests/frequency.cpp -o /tmp/rotary-test
#include "../frequency.hpp"
#include <cassert>
#include <initializer_list>
#include <cmath>

int main() {
    const dense::FrequencyScaling scaled{32,8192,1,4};
    const double tau=2*std::acos(-1.);
    int low=0, high=0, middle=0;
    for (int dim : {64,128}) {
        for (int i=0; i<dim/2; ++i) {
            const double inv=std::pow(500000.,-2.*i/dim);
            assert(dense::FrequencyScaling{}.apply(float(inv))==float(inv));
            const double wavelength=tau/inv;
            double expected=inv;
            if (wavelength>8192.) {
                expected/=32;
                ++low;
            } else if (wavelength<2048.) {
                ++high;
            } else {
                const double t=(8192./wavelength-1)/3;
                expected*=t+(1-t)/32;
                ++middle;
            }
            assert(std::abs(scaled.apply(float(inv))-expected)<2e-6*expected);
        }
    }
    assert(low && middle && high);
}
