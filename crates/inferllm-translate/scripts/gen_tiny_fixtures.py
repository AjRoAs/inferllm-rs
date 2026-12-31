"""Modelos Marian diminutos con pesos al azar, y lo que transformers genera con ellos.

    python scripts/gen_tiny_fixtures.py

Escribe tests/data/tiny-{a,b}: el modelo y cases.jsonl. El sesgo de </s> hace que unas frases
terminen pronto y otras lleguen al límite de longitud.
"""

import json
import pathlib
import random
import shutil

import torch
from transformers import GenerationConfig, MarianConfig, MarianMTModel, MarianTokenizer

root = pathlib.Path(__file__).parent.parent
source = root / "crates/spm/tests/data/unigram.model"
texts = [json.loads(line)[0] for line in open(root / "crates/spm/tests/data/unigram.jsonl")]
texts = [t for t in texts if t.strip() and len(t) < 200 and "<" not in t and "\0" not in t][:60]

import sentencepiece as spm  # noqa: E402

sp = spm.SentencePieceProcessor(model_file=str(source))
for name, seed, options, generation in [
    ("tiny-a", 1, dict(activation_function="swish", scale_embedding=True), dict(num_beams=4, max_length=40)),
    (
        "tiny-b", 2, dict(activation_function="relu", scale_embedding=False),
        dict(num_beams=3, max_length=24, length_penalty=0.6),
    ),
]:
    torch.manual_seed(seed)
    target = root / "tests/data" / name
    target.mkdir(parents=True, exist_ok=True)
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size()) if sp.id_to_piece(i) not in ("<s>", "</s>", "<unk>")]
    random.Random(seed).shuffle(pieces)
    vocab = {p: i for i, p in enumerate(["</s>", "<unk>", *pieces, "<pad>"])}
    n = len(vocab)
    config = MarianConfig(
        vocab_size=n, decoder_vocab_size=n, d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4,
        decoder_attention_heads=2, encoder_ffn_dim=48, decoder_ffn_dim=64, max_position_embeddings=256,
        pad_token_id=n - 1, eos_token_id=0, decoder_start_token_id=n - 1, init_std=0.25, **options,
    )
    model = MarianMTModel(config).eval()
    model.final_logits_bias[0, 0] = 3.0 if name == "tiny-a" else 4.5
    model.generation_config = GenerationConfig(
        bad_words_ids=[[n - 1]], forced_eos_token_id=0, eos_token_id=0, pad_token_id=n - 1,
        decoder_start_token_id=n - 1, renormalize_logits=True, **generation,
    )
    model.save_pretrained(target)
    # Que quede escrito como en los modelos publicados.
    written = json.loads((target / "config.json").read_text())
    written.update(vocab_size=n, normalize_before=False)
    (target / "config.json").write_text(json.dumps(written, indent=1))
    (target / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    shutil.copy(source, target / "source.spm")
    shutil.copy(source, target / "target.spm")
    tokenizer = MarianTokenizer(*(str(target / f) for f in ("source.spm", "target.spm", "vocab.json")))
    (target / "target.spm").unlink()  # translate-rs no lo usa
    lengths = []
    with open(target / "cases.jsonl", "w") as f, torch.no_grad():
        for t in texts:
            batch = tokenizer([t], return_tensors="pt")
            beams = generation["num_beams"]
            out = model.generate(**batch, return_dict_in_generate=True, output_scores=True, num_return_sequences=beams)
            all_beams = []
            for s, score in zip(out.sequences.tolist(), out.sequences_scores.tolist()):
                s = s[1:]
                all_beams.append([s[: s.index(0) + 1], score])
            text = tokenizer.decode(out.sequences[0], skip_special_tokens=True)
            lengths.append(len(all_beams[0][0]))
            row = dict(source=t, input=batch["input_ids"][0].tolist(), beams=all_beams, text=text)
            f.write(json.dumps(row) + "\n")
    print(name, "longitudes", sorted(lengths))
