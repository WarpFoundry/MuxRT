            if (prefix_=="model.language_model.layers.0.mlp.") {
                static std::ofstream file(std::getenv("MUXRT_LOGIT_FILE"),std::ios::binary);
                auto save=[&](const void* src,size_t bytes) {
                    std::vector<char> tmp(bytes);
                    checked(cudaMemcpy(tmp.data(),src,bytes,cudaMemcpyDeviceToHost));
                    file.write(tmp.data(),bytes);
                };
                if (!file.tellp()) {
                    save(router_.values,256*2048*2);
                    save(shared_gate_.values,2048*2);
                }
                file.write(reinterpret_cast<const char*>(&rows),sizeof(rows));
                save(x,size_t(rows)*2048*2);
                save(p,size_t(rows)*257*4);
                if(!file.flush()) throw std::runtime_error("router capture");
            }
