// Differential checks for the native protocol and binary attachment adapter.
#include <muxrt/command_json.hpp>
#include "../../../extensions/cuda-common/media.hpp"
#include <cassert>

int main() {
    using nlohmann::json;
    const std::string plain(65536,'x');
    auto compare = [](const std::string& s) {
        auto expected=json::parse(s,nullptr,false);
        try {
            auto actual=muxrt::detail::parse_command(s);
            assert(!expected.is_discarded() && actual==expected);
        } catch(const json::parse_error&) {
            assert(expected.is_discarded());
        }
    };
    for(auto data : {plain, plain+"\\",plain+"\n",plain+"中文",plain+"__muxrt_plain_string__"}) {
        compare(json{{"op","open"},{"input",{{"blob",data},{"other",plain}}}}.dump());
        compare(json{{data,"value"},{"other",data}}.dump());
        compare(json{{"nested",json::array({data,123,nullptr})}}.dump());
        compare(json{{"marker","__muxrt_plain_string__"},{"real",data}}.dump());
    }
    compare("{\"a\":\""+plain+"\",\"a\":null}");
    compare("{\"a\":\""+plain+"\n\"}");
    compare("{\"a\":\""+plain+"\" trailing}");
    compare("{\"a\":\""+plain);
    using muxrt_media::decode;
    for(auto s : {"Zm9vYg==","Zm9vYmE=","Zm9vYmFy"}) {
        auto bytes=decode(s,6);
        assert(std::string(bytes.begin(),bytes.end())==std::string("foobar").substr(0,bytes.size()));
    }
    for(auto s : {"Zm9vYg==","Zm9vYh==","Zm9vYmF=","Zm=vYmFy","=m9vYmFy","Zm9vY==="}) {
        try { decode(s,std::string(s)=="Zm9vYg==" ? 3 : 6); assert(false); }
        catch(const std::runtime_error&) {}
    }
}
