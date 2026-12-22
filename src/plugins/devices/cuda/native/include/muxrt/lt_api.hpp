#pragma once
#include <cublasLt.h>
#include "cublas_loader.hpp"

namespace muxrt::cuda {
class LtApi {
protected:
    struct Library {
        void* module=open_blas("libcublasLt.so.13");
        template<class T> T find(const char* name) const {
            return module ? reinterpret_cast<T>(dlsym(module,name)) : nullptr;
        }
        decltype(&cublasLtCreate) Create=find<decltype(Create)>("cublasLtCreate");
        decltype(&cublasLtDestroy) Destroy=find<decltype(Destroy)>("cublasLtDestroy");
        decltype(&cublasLtMatmulDescCreate) MatmulDescCreate=find<decltype(MatmulDescCreate)>("cublasLtMatmulDescCreate");
        decltype(&cublasLtMatmulDescDestroy) MatmulDescDestroy=find<decltype(MatmulDescDestroy)>("cublasLtMatmulDescDestroy");
        decltype(&cublasLtMatmulDescSetAttribute) MatmulDescSetAttribute=find<decltype(MatmulDescSetAttribute)>("cublasLtMatmulDescSetAttribute");
        decltype(&cublasLtMatrixLayoutCreate) MatrixLayoutCreate=find<decltype(MatrixLayoutCreate)>("cublasLtMatrixLayoutCreate");
        decltype(&cublasLtMatrixLayoutDestroy) MatrixLayoutDestroy=find<decltype(MatrixLayoutDestroy)>("cublasLtMatrixLayoutDestroy");
        decltype(&cublasLtMatmulPreferenceCreate) MatmulPreferenceCreate=find<decltype(MatmulPreferenceCreate)>("cublasLtMatmulPreferenceCreate");
        decltype(&cublasLtMatmulPreferenceDestroy) MatmulPreferenceDestroy=find<decltype(MatmulPreferenceDestroy)>("cublasLtMatmulPreferenceDestroy");
        decltype(&cublasLtMatmulPreferenceSetAttribute) MatmulPreferenceSetAttribute=find<decltype(MatmulPreferenceSetAttribute)>("cublasLtMatmulPreferenceSetAttribute");
        decltype(&cublasLtMatmulAlgoGetHeuristic) MatmulAlgoGetHeuristic=find<decltype(MatmulAlgoGetHeuristic)>("cublasLtMatmulAlgoGetHeuristic");
        decltype(&cublasLtMatmul) Matmul=find<decltype(Matmul)>("cublasLtMatmul");
        ~Library() { if(module) dlclose(module); }
    };
    static const Library& api() {
        static const Library lib;
        return lib;
    }
public:
    static bool available() {
        auto& l=api();
        return l.Create &&
               l.Destroy &&
               l.MatmulDescCreate &&
               l.MatmulDescDestroy &&
               l.MatmulDescSetAttribute &&
               l.MatrixLayoutCreate &&
               l.MatrixLayoutDestroy &&
               l.MatmulPreferenceCreate &&
               l.MatmulPreferenceDestroy &&
               l.MatmulPreferenceSetAttribute &&
               l.MatmulAlgoGetHeuristic &&
               l.Matmul;
    }
};
} // namespace muxrt::cuda
