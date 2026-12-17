// Sequential greedy speculation. At each round both KV caches end just before pending.
#include "llama.h"
#include "specialist_bank.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>

using json=nlohmann::json;
using Tokens=std::vector<llama_token>;
using Clock=std::chrono::steady_clock;

struct Decoder {
    llama_model * model;
    llama_context * ctx;
    llama_batch_ext * batch;
    int nv;
    Decoder(const char * path, bool gpu) {
        auto mp=llama_model_default_params();
        ggml_backend_dev_t devices[]={gpu ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr, nullptr};
        if (gpu && !devices[0]) throw std::runtime_error("GPU required");
        mp.devices=devices;
        mp.n_gpu_layers=gpu ? 99 : 0;
        if (!gpu) {
            mp.use_extra_bufts=false;
            mp.load_mode=LLAMA_LOAD_MODE_NONE;
        }
        model=llama_model_load_from_file(path,mp);
        if (!model) throw std::runtime_error("model load failed");
        nv=llama_vocab_n_tokens(llama_model_get_vocab(model));
        auto cp=llama_context_default_params();
        cp.n_ctx=cp.n_batch=2048;
        cp.n_threads=cp.n_threads_batch=6;
        cp.offload_kqv=cp.op_offload=gpu;
        ctx=llama_init_from_model(model,cp);
        if (!ctx || nv!=151936) throw std::runtime_error("context or vocab");
        batch=llama_batch_ext_init(ctx);
        if (!batch) throw std::runtime_error("batch");
    }
    ~Decoder() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
    void clear() { llama_memory_clear(llama_get_memory(ctx),true); }
    void trim(int pos) {
        auto * mem=llama_get_memory(ctx);
        if (llama_memory_seq_pos_max(mem,0)>=pos && !llama_memory_seq_rm(mem,0,pos,-1))
            throw std::runtime_error("rollback failed");
        if (llama_memory_seq_pos_max(mem,0)!=pos-1) throw std::runtime_error("KV misalignment");
    }
    void feed(const Tokens & tokens,int pos,bool all=false) {
        llama_batch_ext_clear(batch);
        int n=int(tokens.size());
        for(int i=0;i<n;++i) {
            llama_pos p=pos+i;
            if(tokens[i]<0 || tokens[i]>=nv || llama_batch_ext_add_token(batch,0,tokens[i])!=i ||
               !llama_batch_ext_set_pos(batch,i,&p) ||
               ((all || i==n-1) && !llama_batch_ext_set_output_logits(batch,i,true)))
                throw std::runtime_error("bad input");
        }
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)) throw std::runtime_error("decode");
    }
    int best(int index=-1) {
        auto * x=llama_get_logits_ith(ctx,index);
        if(!x) throw std::runtime_error("logits");
        auto * v=std::max_element(x,x+nv);
        if (!std::isfinite(*v)) throw std::runtime_error("invalid logits");
        return int(v-x);
    }
};

int main(int argc,char ** argv) try {
    if (argc!=2 && argc!=4) return 2;
    llama_backend_init();
    Decoder target(argv[1],true);
    auto * vocab=llama_model_get_vocab(target.model);
    std::unique_ptr<Decoder> draft;
    std::unique_ptr<SpecialistBank> bank;
    if (argc==4) {
        draft=std::make_unique<Decoder>(argv[2],false);
        bank=std::make_unique<SpecialistBank>(draft->model,argv[3]);
    }
    std::cout << json{{"draft_bytes",draft ? llama_model_size(draft->model) : 0}}.dump() << std::endl;
    std::string line;
    while (std::getline(std::cin,line)) {
        auto row=json::parse(line);
        auto text=row.at("prompt").get<std::string>();
        int pos=row.at("prompt_n"), limit=64, gamma=draft ? 4 : 0;
        if (pos<=0 || pos+limit>2048) throw std::runtime_error("bad length");
        Tokens prefix(pos);
        auto t0=Clock::now();
        if (llama_tokenize(vocab,text.data(),text.size(),prefix.data(),pos,true,true)!=pos)
            throw std::runtime_error("tokenization mismatch");
        target.clear();
        if (draft) {
            draft->clear();
            bank->select(row.at("route").get<int>());
            draft->feed(prefix,0);
        }
        target.feed(prefix,0);
        int pending=target.best();
        auto elapsed=[](auto start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
        std::cout << json{{"prefill_ms",elapsed(t0)}}.dump() << std::endl;
        if (!std::getline(std::cin,line) || line!="go") throw std::runtime_error("controller");
        t0=Clock::now();
        Tokens output;
        int accepted=0,proposed=0;
        while (!llama_vocab_is_eog(vocab,pending)) {
            output.push_back(pending);
            int remaining=limit-int(output.size());
            if (!remaining) break;
            Tokens verify{pending};
            int n=std::min(gamma,remaining-1);
            for(int i=0;i<n;++i) {
                draft->feed({verify.back()},pos+i);
                verify.push_back(draft->best());
                if (llama_vocab_is_eog(vocab,verify.back())) break;
            }
            n=int(verify.size())-1;
            proposed+=n;
            target.feed(verify,pos,true);
            int hits=0;
            while (true) {
                pending=target.best(hits);
                if (hits==n || pending!=verify[hits+1] || llama_vocab_is_eog(vocab,pending)) break;
                output.push_back(pending);
                ++hits;
            }
            accepted+=hits;
            if (llama_vocab_is_eog(vocab,pending)) break;
            if (draft && n==hits) draft->feed({verify.back()},pos+n);
            pos+=1+hits;
            if (draft) {
                target.trim(pos);
                draft->trim(pos);
            }
        }
        std::cout << json{{"decode_ms",elapsed(t0)},{"tokens",output},{"proposed",proposed},
                          {"accepted",accepted}}.dump() << std::endl;
    }
    return 0;
} catch(const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
