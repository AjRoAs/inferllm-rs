"""Un T5 1.1 diminuto con pesos al azar, como MADLAD-400, y lo que transformers genera con él.

    python scripts/gen_tiny_t5.py

Escribe tests/data/tiny-t5: el modelo y cases.jsonl, con las mismas claves que gen_tiny_fixtures.py.
Son dos haces, para que se pruebe también la búsqueda; MADLAD-400 usa uno.
"""

import json
import pathlib

import sentencepiece as spm
import torch
from safetensors.torch import save_file
from sentencepiece import sentencepiece_model_pb2 as proto
from transformers import GenerationConfig, T5Config, T5ForConditionalGeneration

root = pathlib.Path(__file__).parent.parent
target = root / "tests/data/tiny-t5"
target.mkdir(parents=True, exist_ok=True)

# El vocabulario de las pruebas de SentencePiece, con los idiomas como símbolos propios y hasta un
# múltiplo de 64, que es lo que tiene MADLAD-400.
model = proto.ModelProto()
model.ParseFromString((root.parent / "spm/tests/data/unigram.model").read_bytes())
size = (len(model.pieces) + 2 + 63) // 64 * 64
for text in ["<2es>", "<2en>", *(f"<extra{i}>" for i in range(size - len(model.pieces) - 2))]:
    model.pieces.add(piece=text, score=0.0, type=proto.ModelProto.SentencePiece.USER_DEFINED)
(target / "spiece.model").write_bytes(model.SerializeToString())
sp = spm.SentencePieceProcessor(model_file=str(target / "spiece.model"))
eos, unk = sp.piece_to_id("</s>"), sp.unk_id()
pad = sp.piece_to_id("<s>")

torch.manual_seed(4)
config = T5Config(
    vocab_size=size, d_model=32, d_kv=12, d_ff=48, num_layers=2, num_decoder_layers=2, num_heads=4,
    relative_attention_num_buckets=8, relative_attention_max_distance=20, feed_forward_proj="gated-gelu",
    tie_word_embeddings=False, decoder_start_token_id=unk, eos_token_id=eos, pad_token_id=pad, layer_norm_epsilon=1e-6,
)
net = T5ForConditionalGeneration(config).eval()
# transformers 5 ata siempre la matriz de salida a la tabla, salvo que el archivo tenga las dos.
net.lm_head = torch.nn.Linear(32, size, bias=False)
with torch.no_grad():
    for name, p in net.named_parameters():
        if "layer_norm" in name:
            p.copy_(1 + 0.3 * torch.randn_like(p))
        else:
            p.normal_(0.0, 1.0 if "relative" in name or "embed" in name or "shared" in name else 0.25)
    # Que unas frases terminen pronto y otras lleguen al límite, que pasa dos veces de `ROOM`.
    net.lm_head.weight[eos] *= 2.5
net.generation_config = GenerationConfig(
    num_beams=2, max_length=70, forced_eos_token_id=eos, eos_token_id=eos, pad_token_id=pad,
    decoder_start_token_id=unk, renormalize_logits=True,
)
assert net.lm_head.weight is not net.shared.weight
tensors = {k: v.clone().contiguous() for k, v in net.state_dict().items()}
del tensors["shared.weight"], tensors["encoder.embed_tokens.weight"]
save_file(tensors, target / "model.safetensors", metadata={"format": "pt"})
net.config.save_pretrained(target)
net.generation_config.save_pretrained(target)
# Con las claves de los archivos publicados, que son anteriores a transformers 5.
written = json.loads((target / "config.json").read_text())
written.update(tie_word_embeddings=False, feed_forward_proj="gated-gelu", model_type="t5")
(target / "config.json").write_text(json.dumps(written, indent=1) + "\n")

texts = [json.loads(line)[0] for line in open(root.parent / "spm/tests/data/unigram.jsonl")]
texts = [t for t in texts if t.strip() and len(t) < 200 and "<" not in t and "\0" not in t][:60]
lengths = []
with open(target / "cases.jsonl", "w") as f, torch.no_grad():
    for t in texts:
        ids = sp.encode(f"<2en> {t}") + [eos]
        out = net.generate(
            input_ids=torch.tensor([ids]), return_dict_in_generate=True, output_scores=True, num_return_sequences=2
        )
        beams = []
        for s, score in zip(out.sequences.tolist(), out.sequences_scores.tolist()):
            s = s[1:]
            beams.append([s[: s.index(eos) + 1], score])
        lengths.append(len(beams[0][0]))
        text = sp.decode([i for i in beams[0][0] if i not in (eos, pad)]).strip()
        f.write(json.dumps(dict(source=t, input=ids, beams=beams, text=text)) + "\n")
print("longitudes", sorted(lengths), "vocabulario", size)
