import json, re
H="./bench-work/history/"; R="./bench-work/results/"
CATS=["agent","code","prose","math","extraction"]
def J(p): return json.load(open(p))
def s1(tag):
    d=J(R+tag+".json"); return " / ".join(str(d["single"][c]["net_tok_s"]) for c in CATS)
def cn(tag,n):
    d=J(R+tag+".json")
    try: return " / ".join(str(d["conc"]["%s@%d"%(c,n)]["agg_tok_s"]) for c in CATS)
    except KeyError: return "not measured"
def vals(s):
    try: return [float(x) for x in s.split(" / ")]
    except: return None
t=open(H+"bench_confirm_b8.log").read()
b1=re.search(r"'batch': 1, 'max_new': 64.*?'tok_s_total': ([0-9.]+)",t).group(1)
b8=re.search(r"'batch': 8, 'max_new': 256.*?'tok_s_total': ([0-9.]+)",t).group(1)
tb=re.findall(r"-> ([0-9.]+) tok/s/seq, ([0-9.]+) tok/s total",open(H+"throughput_bench.log").read())
m2=open(H+"M2_RESULTS.md").read()
m1=re.search(r"M1 \(eager\) was ([0-9.]+) / ([0-9.]+) tok/s",m2)
r6s=re.search(r"Single-stream decode.*?\| ([0-9.]+) tok/s \(runs",m2).group(1); r6c=re.search(r"8 concurrent.*?\| ([0-9.]+) tok/s \|",m2).group(1)
d3=J(H+"if74_d3.json"); d3s=" / ".join(str(d3["single"][c]["net_tok_s"]) for c in CATS)
rows=[
 ("0","HF transformers, eager, stock weights split over both GPUs (Nov 21)","%s (64 new tokens); %s in a second run"% (b1, tb[0][1]),"-","%s aggregate (8 x 256 new tokens); %s (8 x 64)"%(b8, tb[1][1]),"history/bench_confirm_b8.log, history/throughput_bench.log"),
 ("1","First native ROCm vLLM engine (r6 M1), eager, ONE GPU","%s"%m1.group(1),"-",m1.group(2),"history/M2_RESULTS.md"),
 ("2","r6 M2 custom gfx1201 decode kernels + HIP graphs, ONE GPU, no spec",r6s,"-",r6c,"history/M2_RESULTS.md"),
 ("3","NAIVE upstream vLLM ROCm nightly (vllm 0.35.0rc1.dev928+g44d15cc43), stock weights, TP=2, default settings, no spec, util 0.85",s1("naive_tp2"),"-",cn("naive_tp2",8),"results/naive_tp2.json (32 streams: %s)"%cn("naive_tp2",32)),
 ("4","Our r7 image, TP=2, no spec, abliterated weights",s1("b0"),"-",cn("b0",8),"results/b0.json; earlier run history/if74_d0.json, if74_d0conc.json"),
 ("5","r7 TP=2, DSpark depth 3 BEFORE the GEMV fix",d3s,"-","not measured","history/if74_d3.json"),
 ("6","r7 TP=2, DSpark depth 4 (the serve as it stood before this build; SHM all-reduce, 8 seqs)",s1("b4"),"-",cn("b4",8),"results/b4.json"),
 ("7","SHIPPED: r8 slim image, DFlash2 k7, P2P, 32 seqs, FP8 draft lm_head (MODE=ident)",s1("ident2"),"-",cn("ident2",8),"results/ident2.json (32 streams: %s)"%cn("ident2",32)),
 ("8","OPT-IN max: shipped + skinny GEMMs + TunableOp (changes numerics, not byte-identical)",s1("max"),"-",cn("max",8),"results/max.json (32 streams: %s)"%cn("max",32)),
]
L=["# Speed ladder: Inkling-2-Mini on 2x Radeon AI PRO R9700 (gfx1201)","",
"tok/s, greedy, 256 output tokens unless noted. vLLM rows 3-8 use the same bench.py prompt sets, reported as agent / code / prose / math / extraction. Rows 0-2 used different prompts and output lengths, so treat cross-row ratios involving them as indicative. Every number is copied from the source file named in the last column.","",
"| # | setup | 1 stream tok/s | 4 streams | 8 streams aggregate | source |","|---|---|---|---|---|---|"]
for r in rows: L.append("| "+" | ".join(r)+" |")
L+=["","Row 4 at 4 streams (r7 no-spec, before GEMV fix): 64.4 / 69.0 / 74.3 / 74.8 / 71.0 aggregate (history/if74_d0conc.json). r6 one-GPU 79.2 vs r7 one-GPU ~53 tok/s: the ~53 is not in any result file here, so it is not used.",""]
nv=vals(s1("naive_tp2")); nv8=vals(cn("naive_tp2",8)); idn=vals(s1("ident2")); id8=vals(cn("ident2",8)); mx=vals(s1("max")); mx8=vals(cn("max",8))
L+=["## Gain over the naive upstream baseline (same bench, same prompts)","",
"| comparison | 1 stream | 8 streams |","|---|---|---|",
"| shipped ident / naive | "+" / ".join("%.2fx"%(a/b) for a,b in zip(idn,nv))+" | "+" / ".join("%.2fx"%(a/b) for a,b in zip(id8,nv8))+" |",
"| opt-in max / naive | "+" / ".join("%.2fx"%(a/b) for a,b in zip(mx,nv))+" | "+" / ".join("%.2fx"%(a/b) for a,b in zip(mx8,nv8))+" |",
"","Caveat: the naive row serves the STOCK weights; rows 4-8 serve the earlier abliterated Inkling checkpoint. Same architecture and same quantized expert bytes, but not the same weights.",""]
g=J(R+"naive_tp2.gsm.json")["summary"]
FENCE="~~~"
L+=["## Naive baseline: exact setup","",
"Image: vllm/vllm-openai-rocm:nightly, digest sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac (pulled Dec 16), vLLM 0.35.0rc1.dev928+g44d15cc43, torch 2.14.0+rocm10.1.0. Upstream main already contains the Inkling 2 ROCm support (PR #70848), and this image registers Inkling2LoopForConditionalGeneration with the gfx1201 AMD path, so a naive user CAN run the model with upstream vLLM.",
"","TP=1 (the default) did NOT start at max-model-len 131072: KV cache 7.81 GiB needed vs 6.34 GiB available, estimated maximum model length 82624 (logs/naive_tp1.serve.log). TP=2 is therefore required for the bench context length.","",
FENCE+"bash",
"docker run -d --name naive-upstream --network host \\",
"  --device /dev/kfd --device /dev/dri --group-add 44 --group-add 991 --ipc=host --shm-size 16g \\",
"  -e HIP_VISIBLE_DEVICES=0,1 -e HF_HUB_OFFLINE=1 \\",
"  -v /path/to/Inkling-2-Mini:/model:ro \\",
"  vllm/vllm-openai-rocm:nightly /model --served-model-name inkling --host 0.0.0.0 --port 18190 \\",
"  --tensor-parallel-size 2 --gpu-memory-utilization 0.85 --max-model-len 131072",
FENCE,
"No speculative decoding, no NCCL/P2P env, no AEON env, default max-num-seqs, default prefix caching, default cudagraph settings. --served-model-name only names the endpoint for the bench client.","",
"## Naive baseline: correctness","",
"- GSM8K-300 greedy: %s strict / %s flex, %s length-capped, %s loops, %s errors (results/naive_tp2.gsm.json)."%(g["strict"],g["flexible"],g["len_capped"],g["loops"],g["errors"]),
"- Output is coherent (samples in results/naive_tp2.json), but byte identity vs our r7 no-spec run b0 is 0/30 even ignoring the reasoning/content channel split (bench/cmp_naive.py): stock vs abliterated weights plus a different engine build. The naive server was started without --reasoning-parser inkling, so reasoning text arrives in the content field.",
"- Vision test without our serve flags: text PASS, image PASS, tool_call FAIL (HTTP 400: auto tool choice requires --enable-auto-tool-choice and --tool-call-parser), reasoning FAIL (reasoning_len=0, no reasoning parser) (logs/naive_tp2.vision.log).",
"- 0 HIP fault / traceback lines; VRAM peak 81.23%% (logs/naive_gates.log). Long-context decode 8K/32K/64K: %s tok/s (results/naive_tp2.lc.json)."%" / ".join(str(v["decode_tok_s"]) for v in J(R+"naive_tp2.lc.json").values()),
]
open("./bench-work/LADDER.md","w").write("\n".join(L)+"\n"); print("\n".join(L))
