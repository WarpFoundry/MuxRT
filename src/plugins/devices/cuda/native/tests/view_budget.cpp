#include <muxrt/view_budget.hpp>
#include <cassert>
#include <limits>
#include <algorithm>
using namespace muxrt::cuda;

int main() {
    assert(place_views({},0).empty());
    for (unsigned grant=0;grant<=80;++grant) {
        // Greedy picks the six-byte object first and loses at ten bytes.
        auto n=place_views({{6,5,13},{5,7,10},{3,2,4},{1,8,-2}},grant);
        assert(n.size()==4 && !n[3] && n[0]<=5 && n[1]<=7 && n[2]<=2);
        unsigned best=0,used=0;
        for (unsigned a=0;a<=5;++a) for (unsigned b=0;b<=7;++b) for (unsigned c=0;c<=2;++c) {
            unsigned charge=6*a+5*b+3*c,benefit=13*a+10*b+4*c;
            if (charge<=grant && (benefit>best || (benefit==best && charge<used))) {
                best=benefit;
                used=charge;
            }
        }
        assert(n[0]*6+n[1]*5+n[2]*3==used && n[0]*13+n[1]*10+n[2]*4==best);
    }
    assert(place_views({{SIZE_MAX,3,1}},SIZE_MAX)[0]==1);
    assert(place_views({{1,UINT32_MAX,1}},9)[0]==9);
    for (auto cost:{ViewCost{0,1,1},ViewCost{1,1,std::numeric_limits<double>::quiet_NaN()}}) {
        bool caught=false;
        try { place_views({cost},1); } catch(const std::invalid_argument&) {caught=true;}
        assert(caught);
    }
}
