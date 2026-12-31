        if ((rows==128 || rows==256) && prefix_=="model.language_model.layers.0.mlp.") {
            static std::ofstream saved(std::getenv("MUXRT_LAYER_FILE"),std::ios::binary);
            std::vector<__nv_bfloat16> host(rows*hidden_);
            checked(cudaMemcpy(host.data(),x,host.size()*2,cudaMemcpyDeviceToHost));
            saved.write(reinterpret_cast<const char*>(host.data()),host.size()*2);
            saved.write(reinterpret_cast<const char*>(weights.data()),rows*k_*sizeof(float));
            if (!saved.flush()) throw std::runtime_error("capture");
        }
