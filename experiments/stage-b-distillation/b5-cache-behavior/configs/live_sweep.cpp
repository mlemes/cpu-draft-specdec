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
    json top_two(int index) {
        const auto * x=llama_get_logits_ith(ctx,index);
        int first=best(index), second=first==0 ? 1 : 0;
        for(int i=0;i<nv;++i)
            if(i!=first && x[i]>x[second]) second=i;
        return {{"first",first},{"second",second},{"logit",x[first]},
                {"runner_up",x[second]},{"margin",x[first]-x[second]}};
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
        int pos=row.at("prompt_n"), limit=row.value("cap",64);
        const int gamma=row.value("gamma",draft ? 4 : 0);
        if (draft ? (gamma!=2 && gamma!=4 && gamma!=6) : gamma!=0)
            throw std::runtime_error("invalid speculation length");
        const int probe=row.value("diagnose_at",-1);
        const bool direct=row.value("direct",false);
        if(limit<=0 || limit>512 || probe>=limit) throw std::runtime_error("bad limit or probe");
        if(!pos && direct) pos=-llama_tokenize(vocab,text.data(),text.size(),nullptr,0,true,true);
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
        const double prefill=elapsed(t0);
        if(!direct) {
            std::cout << json{{"prefill_ms",prefill}}.dump() << std::endl;
            if (!std::getline(std::cin,line) || line!="go") throw std::runtime_error("controller");
        }
        json diagnostic;
        Tokens probe_block;
        int probe_pos=-1, probe_index=-1;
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
                // The next output index is the size of the committed prefix.
                if(probe==int(output.size())) {
                    diagnostic["live"]=target.top_two(hits);
                    probe_block=verify;
                    probe_pos=pos;
                    probe_index=hits;
                }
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
        json result={{"decode_ms",elapsed(t0)},{"tokens",output},{"proposed",proposed},
                     {"accepted",accepted},{"prefill_ms",prefill},{"prompt_n",prefix.size()},
                     {"ended",llama_vocab_is_eog(vocab,pending)}};
        if (row.contains("gamma")) result["gamma"]=gamma;
        if(probe>=0) {
            if(probe_pos<0 || probe_pos+probe_index+1!=int(prefix.size())+probe ||
               probe>=int(output.size())) throw std::runtime_error("missing probe or position mismatch");
            // Rebuild the cache from identical tokens for each contrast. Change
            // only the final block's batch shape on a common sequential history.
            int before=probe_pos-int(prefix.size());
            for(int i=0;i<=probe_index;++i)
                if(probe_block.at(i)!=output.at(before+i)) throw std::runtime_error("prefix mismatch");
            for(bool batched:{false,true}) {
                target.clear();
                target.feed(prefix,0);
                for(int i=0;i<(batched ? before : probe);++i)
                    target.feed({output.at(i)},int(prefix.size())+i);
                if(batched) target.feed(probe_block,probe_pos,true);
                diagnostic[batched ? "batch" : "sequential"]=target.top_two(batched ? probe_index : -1);
            }
            diagnostic["size"]=probe_block.size();
            diagnostic["index"]=probe_index;
            result["probe"]=diagnostic;
        }
        std::cout << result.dump() << std::endl;
        if(row.value("text",false)) {
            // A second response is outside the client timer.
            std::string decoded(256*output.size()+16,' ');
            int count=llama_detokenize(vocab,output.data(),int(output.size()),decoded.data(),
                                       int(decoded.size()),false,true);
            if(count<0) throw std::runtime_error("detokenization failed");
            decoded.resize(count);
            std::cout << json(decoded).dump(-1,' ',false,json::error_handler_t::replace) << std::endl;
        }
    }
    return 0;
} catch(const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
