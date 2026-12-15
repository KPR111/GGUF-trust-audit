"""Write a tiny random LLaMA-architecture GGUF (for plumbing tests only; its outputs are meaningless)."""
import sys
import numpy as np
import gguf

def main(vocab_gguf: str, out: str, n_embd=256, n_ff=512, n_layer=2, n_head=4, seed=0):
    src = gguf.GGUFReader(vocab_gguf)
    w = gguf.GGUFWriter(out, "llama")
    n_vocab = None
    for f in src.fields.values():
        if not f.name.startswith("tokenizer."):
            continue
        val, t = f.contents(), f.types[0]
        if t == gguf.GGUFValueType.ARRAY:
            w.add_array(f.name, val)
        elif t == gguf.GGUFValueType.STRING:
            w.add_string(f.name, val)
        elif t == gguf.GGUFValueType.BOOL:
            w.add_bool(f.name, val)
        else:
            w.add_uint32(f.name, val)
        if f.name == "tokenizer.ggml.tokens":
            n_vocab = len(val)
    w.add_context_length(2048); w.add_embedding_length(n_embd); w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff); w.add_head_count(n_head); w.add_head_count_kv(n_head)
    w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(n_embd // n_head)
    w.add_vocab_size(n_vocab); w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    rng = np.random.default_rng(seed)
    mat = lambda r, c: (rng.standard_normal((r, c)) * 0.08).astype(np.float16)
    ones = lambda n: np.ones(n, dtype=np.float32)
    w.add_tensor("token_embd.weight", mat(n_vocab, n_embd))
    for i in range(n_layer):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", ones(n_embd))
        for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
            w.add_tensor(p + name + ".weight", mat(n_embd, n_embd))
        w.add_tensor(p + "ffn_norm.weight", ones(n_embd))
        w.add_tensor(p + "ffn_gate.weight", mat(n_ff, n_embd))
        w.add_tensor(p + "ffn_up.weight", mat(n_ff, n_embd))
        w.add_tensor(p + "ffn_down.weight", mat(n_embd, n_ff))
    w.add_tensor("output_norm.weight", ones(n_embd))
    w.add_tensor("output.weight", mat(n_vocab, n_embd))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

if __name__ == "__main__":
    main(*sys.argv[1:3])
