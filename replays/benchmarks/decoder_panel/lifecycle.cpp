// Standalone test client for a dedicated, prewarmed MuxRT Unix socket.
#include <algorithm>
#include <string>
#include <nlohmann/json.hpp>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
using Json = nlohmann::json;
using namespace std;

static void require(bool ok, const string& reason) {
    if (!ok) throw runtime_error(reason);
}

class Channel {
    struct Socket {
        int fd=socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0);
        ~Socket() { if(fd>=0) close(fd); }
    } s;
    string pending;
public:
    Channel(const Channel&)=delete;
    Channel& operator=(const Channel&)=delete;
    Channel(const string& path, const Json& message) {
        sockaddr_un addr{};
        addr.sun_family=AF_UNIX;
        require(path.size()<sizeof(addr.sun_path),"socket path too long");
        memcpy(addr.sun_path,path.c_str(),path.size()+1);
        timeval timeout{60,0};
        require(s.fd>=0 && !setsockopt(s.fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout))
             && !setsockopt(s.fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout))
             && !connect(s.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)),"connection failed");
        auto text=message.dump()+"\n";
        size_t sent=0;
        while(sent<text.size()) {
            auto n=send(s.fd,text.data()+sent,text.size()-sent,MSG_NOSIGNAL);
            require(n>0,"request failed");
            sent+=n;
        }
    }
    Json read() {
        for(;;) {
            auto end=pending.find('\n');
            if(end!=string::npos) {
                auto line=pending.substr(0,end);
                pending.erase(0,end+1);
                return Json::parse(line);
            }
            char buf[4096];
            auto n=recv(s.fd,buf,sizeof(buf),0);
            require(n>0 && pending.size()<1024*1024,"missing or oversized reply");
            pending.append(buf,n);
        }
    }
};

struct Probe {
    string path, names[2];
    Json expected[2];
    bool same_prompt=false;
    Channel submit(int i,int count) const {
        Json ids=Json::array();
        for(int token=16;token<32;token++) ids.push_back(token+(same_prompt ? 0 : 32*i));
        Json input={{"input_ids",ids},{"max_new_tokens",count},{"stream",true}};
        return Channel(path,{{"submit",{{"model",names[i]},{"id",to_string(i)},
                            {"task","generate"},{"input",input}}}});
    }
    Json check(Channel& ch,int i,bool acceptance=false) const {
        Json result=ch.read();
        require(result.at("id")==to_string(i),"unexpected request ID");
        if(acceptance) require(result.at("accepted")==true,"not accepted");
        return result;
    }
    void delta(const Json& row,int i,int pos) const {
        const auto& part=row.at("delta");
        require(part.at("token_id").is_number_unsigned() && part.at("index")==pos && (expected[i].is_null() || size_t(pos)>=expected[i].size() ||
            part.at("token_id")==expected[i].at(pos)),"stream mismatch");
    }
    void complete(Channel& ch,int i) {
        check(ch,i,true);
        Json ids=Json::array();
        for(int j=0;j<15;j++) {
            auto row=check(ch,i);
            delta(row,i,j);
            ids.push_back(row.at("delta").at("token_id"));
        }
        auto all=check(ch,i).at("ok").at("token_ids");
        require(all.is_array() && all.size()==16 && all.back().is_number_unsigned() && equal(ids.begin(),ids.end(),all.begin()) &&
                (expected[i].is_null() || all==expected[i]),"replay mismatch");
        expected[i]=all;
    }
    Json idle() const {
        auto state=Channel(path,{{"resources",true}}).read();
        auto owners=state.at("owners");
        require(state.at("deadlines").empty() && owners.size()==2,"outstanding request");
        for(auto& owner:owners) require(owner.at("kind")=="resident","unexpected lease");
        sort(owners.begin(),owners.end());
        return owners;
    }
    // Drop the consumer after the first committed token. At the next failed
    // delta delivery the service must release the abandoned generation.
    void disconnect(int i,const Json& baseline) {
        {
            auto job=submit(i,1000);
            check(job,i,true);
            delta(check(job,i),i,0);
        }
        auto sibling=submit(1-i,16);
        complete(sibling,1-i);
        auto until=chrono::steady_clock::now()+chrono::seconds(1);
        while(Channel(path,{{"resources",true}}).read().at("owners").size()!=baseline.size()) {
            require(chrono::steady_clock::now()<until,"abandoned generation still owns resources");
            usleep(10000);
        }
        auto retry=submit(i,16);
        complete(retry,i);
        require(idle()==baseline,"resources changed after disconnect");
    }
    // Both routes hold live KV. Cancel one, replace it and resume the
    // other twice. Every answer is compared to a standalone generation.
    void resume(int drop,const Json& baseline) {
        auto append=[&](int i,int seq,int count,bool end) {
            return Channel(path,{{"append_input",to_string(i)},{"chunk",{
                {"sequence",seq},{"end",end},{"data",{{"max_new_tokens",count}}}}}}).read();
        };
        auto partial=[&](const Json& row,int i,int count) {
            const auto& update=row.at("partial");
            require(row.at("id")==to_string(i) && row.at("await_input")==true &&
                    update.at("position")==15+count && update.at("token_ids").size()==size_t(count) &&
                    equal(update.at("token_ids").begin(),update.at("token_ids").end(),expected[i].begin()),
                    "paused generation mismatch: "+row.dump());
        };
        Json ids=Json::array();
        for(int token=16;token<32;token++) ids.push_back(token);
        for(int i=0;i<2;i++) {
            Json input={{"input_ids",ids},{"max_new_tokens",1},{"more_generation",true}};
            auto reply=Channel(path,{{"model",names[i]},{"id",to_string(i)},
                                     {"task","generate"},{"input",input}}).read();
            partial(reply,i,1);
        }
        int keep=1-drop;
        require(Channel(path,{{"cancel",to_string(drop)}}).read().at("cancel_requested")==true,
                "paused cancellation rejected");
        auto late=append(drop,0,15,true);
        auto reason=late.at("error").get<string>();
        require(reason.find("unknown session")!=string::npos || reason.find("not waiting")!=string::npos,
                "unexpected late append response: "+late.dump());
        auto early=append(keep,1,7,false);
        require(early.at("error").get<string>().find("expected input sequence")!=string::npos,
                "unexpected out-of-order reply: "+early.dump());
        auto oversized=append(keep,0,1024,true);
        require(oversized.contains("error") && !oversized.contains("ok"),
                "oversized continuation accepted");
        partial(append(keep,0,7,false),keep,8);
        auto replacement=submit(drop,16);
        auto final=append(keep,1,8,true);
        require(final.at("id")==to_string(keep) && final.at("ok").at("token_ids")==expected[keep],
                "resumed generation mismatch");
        complete(replacement,drop);
        require(idle()==baseline,"resources changed after resume");
    }
    // Explicit cancellation while another model has a live stream.
    void cycle(int i) {
        auto job=submit(i,256);
        check(job,i,true);
        delta(check(job,i),i,0);
        auto sibling=submit(1-i,16);
        auto ack=Channel(path,{{"cancel",to_string(i)}}).read();
        require(ack.at("cancel_requested")==true && ack.at("id")==to_string(i),"cancel rejected");
        for(int pos=1;;++pos) {
            auto row=check(job,i);
            if(!row.contains("delta")) {
                require(row.at("error_kind")=="cancelled","expected cancellation");
                break;
            }
            delta(row,i,pos);
        }
        auto retry=submit(i,16);
        complete(sibling,1-i);
        complete(retry,i);
    }
};

int main(int argc,char** argv) try {
    require(argc==5 || argc==6 || (argc==7 && string(argv[6])=="--resume"),
            "usage: lifecycle SOCKET MODEL_A MODEL_B CYCLES [ISOLATED_IDS [--resume]]");
    int cycles=stoi(argv[4]);
    Probe p{argv[1],{argv[2],argv[3]},{}};
    require(cycles>=2 && p.names[0]!=p.names[1],"expected two models and at least two cycles");
    if(argc>=6) {
        const auto isolated=Json::parse(argv[5]);
        require(isolated.is_array() && isolated.size()==2 && isolated[0]!=isolated[1],
                "expected distinct isolated sequences for the same prompt");
        p.same_prompt=true;
        for(int i=0;i<2;i++) {
            auto& ids=isolated.at(i);
            require(ids.is_array() && ids.size()==16 && all_of(ids.begin(),ids.end(),
                    [](const Json& v){return v.is_number_unsigned();}),"invalid isolated IDs");
            p.expected[i]=ids;
        }
    }
    for(int i=0;i<2;i++) { auto job=p.submit(i,16); p.complete(job,i); }
    auto initial=p.idle();
    if(argc==7) for(int i=0;i<2;i++) p.resume(i,initial);
    for(int i=0;i<2;i++) p.disconnect(i,initial);
    auto start=chrono::steady_clock::now();
    for(int i=0;i<cycles;i++) {
        p.cycle(i%2);
        require(p.idle()==initial,"resident owners changed");
        if(i%100==99 || i==cycles-1)
            cout<<Json{{"cycles",i+1},{"seconds",chrono::duration<double>(chrono::steady_clock::now()-start).count()}}<<endl;
    }
    return 0;
} catch(const exception& e) {
    cerr<<e.what()<<endl;
    return 1;
}
