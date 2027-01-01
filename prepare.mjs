// Apply only to the pinned native CLI in a dedicated build checkout.
import fs from 'node:fs'
import { join } from 'node:path'
import { execFileSync } from 'node:child_process'

const root = process.argv[2]
const revision = '86a6b1be73b1b3a109edbff6094cb9ea158391ed'
const git = (...args) => execFileSync('git', ['-C', root, ...args], { encoding: 'utf8' })
if (git('rev-parse', 'HEAD').trim() !== revision) throw new TypeError('LocAvatar 版本不匹配')
const path = 'engines/nvidia/loxi-edit/native/src/main.cpp'
let src = git('show', 'HEAD:' + path)
function patch(before, after) {
  if (!src.includes(before)) throw new TypeError('上游接口已变更 ' + before)
  src = src.replace(before, () => after)
}
patch(
  '#include <algorithm>',
  `#include <algorithm>
#include "stream-state.h"
#include <io.h>
#include <fcntl.h>`
)

patch(
  '    vae.load(vae_enc_ckpt, vae_dec_ckpt);',
  `    vae.load(vae_enc_ckpt, vae_dec_ckpt);
    const bool camera = input_video == "jingliu:rgb24";
    if (camera) {
        warmup_runs = 0;
        async_overlap = false;
        _setmode(_fileno(stdin), _O_BINARY);
    }`
)
// Redirect all diagnostic stdout (including CUDA library messages) before initializing CUDA.
patch(
  'int main(int argc, char** argv) {',
  `int main(int argc, char** argv) {
    FILE* jl_out = nullptr;
    for(int i=1;i<argc;++i) if(std::string(argv[i])=="jingliu:rgb24"){
        jl_out = _fdopen(_dup(_fileno(stdout)), "wb");
        if (!jl_out || _dup2(_fileno(stderr), _fileno(stdout))) return 3;
        _setmode(_fileno(jl_out), _O_BINARY);
        break;
    }`
)
patch(
  'vid_rgb = decode_video_via_ffmpeg(input_video, width, height, max_frames, orig_count);',
  `vid_rgb;
    if(camera){
        if (!active_segments_arg.empty()) return 6;
        orig_count=9;
        vid_rgb.resize(size_t(width)*height*3*orig_count);
    }else {vid_rgb=decode_video_via_ffmpeg(input_video,width,height,max_frames,orig_count); if(orig_count<5)return 4;}`
)
fs.copyFileSync(new URL('./stream-state.h', import.meta.url), join(root,'engines/nvidia/loxi-edit/native/src/stream-state.h'))
patch('    int max_seg_chunks = total_chunks;', '    int max_seg_chunks = camera ? JlStreamState::poolSize : total_chunks;')
patch('    auto run_dit_chunk =', '    JlStreamState live;\n    auto run_dit_chunk =')
patch('d_noise_chunk[cid];','d_noise_chunk[camera ? live.noise : cid];')
patch('dit.run_chunk(cid, d_ref_lat,','dit.run_chunk(camera ? live.stage : cid, d_ref_lat,')
patch('            for (int cid = 0; cid < n_chunks; ++cid) {',
      '            for (int cid = 0; camera || cid < n_chunks; cid = camera ? 1 : cid + 1) {')
patch(
  '                encode_chunk_cond(src_base, cid, d_cond_lat[0], vae_stream);',
  `                if (camera) {
                    const size_t bytes = live.frames() * frame_bytes;
                    auto* dst = vid_rgb.data() + live.offset() * frame_bytes;
                    const size_t got = fread(dst, 1, bytes, stdin);
                    if (got != bytes) std::exit(got == 0 && feof(stdin) ? 0 : 7);
                }
                encode_chunk_cond(src_base, cid, d_cond_lat[0], vae_stream);`
)
patch(
  '                copy_clamped(cursor, got_f);',
  `                if (camera) {
                    if (got_f != live.frames()) std::exit(8);
                    const size_t bytes = size_t(got_f) * out_frame_bytes;
                    if (fwrite(h_pinned_out, 1, bytes, jl_out) != bytes || fflush(jl_out)) std::exit(9);
                    live.advance(d_noise_chunk, rng);
                    continue; // Keep caches alive; skip clip statistics and cursor accumulation.
                }
                copy_clamped(cursor, got_f);`
)
fs.writeFileSync(join(root, path), src)

const ops = 'engines/nvidia/loxi-edit/native/src/cuda_ops.cu'
src = git('show', 'HEAD:' + ops)
if (process.argv[3] === '86') {
  patch('void BlasContext::fp8_gemm(', `
__global__ void jl_expand_fp8(const __nv_fp8_e4m3* in, const float* scale,
                              __nv_bfloat16* out, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16(float(in[i]) * scale[0]);
}

void BlasContext::fp8_gemm(`)
  const begin = src.indexOf('    Fp8Plan* plan = impl_->get_or_create_plan(')
  const end = src.indexOf('\n}',begin)
  if (begin < 0 || end < begin) throw new TypeError('Missing GEMM implementation')
  src = src.slice(0,begin) + `    // SM86: preserve E4M3 storage, dequantize both operands on the caller stream.
    size_t nx = size_t(M_pad) * K, nw = size_t(N) * K;
    __nv_bfloat16* tmp = nullptr;
    cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&tmp), (nx+nw)*sizeof(*tmp), stream), "BF16 buffer");
    try {
        jl_expand_fp8<<<unsigned((nx+255)/256),256,0,stream>>>(x_fp8,x_scale,tmp,nx);
        cuda_check(cudaGetLastError(), "BF16 activation");
        jl_expand_fp8<<<unsigned((nw+255)/256),256,0,stream>>>(w_fp8,w_scale,tmp+nx,nw);
        cuda_check(cudaGetLastError(), "BF16 weight");
        bf16_gemm(tmp,tmp+nx,bias,y_bf16,M_pad,N,K,stream);
    } catch (...) {
        cudaFreeAsync(tmp,stream);
        throw;
    }
    cuda_check(cudaFreeAsync(tmp,stream), "BF16 release");` + src.slice(end)
  src = src.replace('cuda_check(cudaMalloc(&workspace, workspace_bytes), "cudaMalloc cublasLt workspace");','')
  let main = fs.readFileSync(join(root,path),'utf8')
  main=main.replace('dit.set_use_cuda_graph(use_cuda_graph);','use_cuda_graph = false; dit.set_use_cuda_graph(false);')
           .replace('pure_cpp_cuda_fp8_', 'experimental_sm86_bf16_')
  fs.writeFileSync(join(root,path),main)
}
fs.writeFileSync(join(root,ops),src)

