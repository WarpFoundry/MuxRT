        if (prefix_=="model.language_model.layers.0.mlp.") {
            static std::ofstream file(std::getenv("MUXRT_COEFF_FILE"),std::ios::binary);
            file.write(reinterpret_cast<const char*>(winners.data()),winners.size()*4);
            file.write(reinterpret_cast<const char*>(weights.data()),rows*k_*4);
            if(!file.flush())throw std::runtime_error("coefficient capture");
        }
