//! Whole tokens in GBNF grammars.

mod small;

use inferllm_rs::Source;
use inferllm_rs::grammar::Grammar;
use small::{Dir, setup, write};

/// Tokens by themselves, with those of a model whose 256 is `he`, 257 `hel` and 258 ends the text.
#[test]
fn whole_tokens() {
    let dir = Dir::new("whole-tokens");
    write(&dir, 2);
    let source = Source::open(&dir.0, &setup()).unwrap();
    let tokenizer = source.tokenizer().unwrap();
    let vocab: Vec<Vec<u8>> = (0..tokenizer.vocab_size() as u32 + 3).map(|id| tokenizer.bytes(id, false)).collect();
    assert_eq!((&vocab[256][..], &vocab[257][..], tokenizer.is_end(258)), (&b"he"[..], &b"hel"[..], true));
    let id = |text: &str| tokenizer.encode_raw(text, true)[0];
    let byte = |b: u8| vocab.iter().position(|x| *x == [b]).unwrap() as u32;
    let (h, l) = (id("h"), id("l"));
    // Whether the grammar takes each token in turn, and whether the text can end after the last one.
    let run = |src: &str, ids: &[u32]| {
        let mut st = Grammar::gbnf_of(src, &tokenizer).unwrap_or_else(|e| panic!("{src}: {e}")).state();
        for &id in ids {
            let taken = st.allowed_tokens(&vocab, |id| tokenizer.is_end(id))[id as usize];
            st.accept(id, &vocab[id as usize]);
            assert_eq!(taken, !st.is_dead(), "{src}, {id}");
            if !taken {
                return None;
            }
        }
        Some((st.can_finish(), st.is_over()))
    };
    let (go, end, over) = (Some((false, false)), Some((true, false)), Some((true, true)));
    for (src, ids, want) in [
        ("root ::= <[256]>", &[256][..], over),
        ("root ::= <[256]>", &[257], None),
        // Its characters are not the token.
        ("root ::= <[256]>", &[h], None),
        // Nor is the token its characters, once it has a name.
        ("root ::= <[256]> | \"hel\"", &[256, l], None),
        ("root ::= <[256]> | \"hel\"", &[257], over),
        ("root ::= <[256]> | \"hel\"", &[h], go),
        ("root ::= \"hel\"", &[256, l], over),
        // Never in the middle of one.
        ("root ::= \"h\" <[257]>", &[257], None),
        ("root ::= \"h\" <[257]>", &[h, 257], over),
        ("root ::= \"hel\" <[257]>?", &[257], None),
        ("root ::= <[1,255-257]>+", &[1, 256, 257, 1], end),
        ("root ::= <[1,255-257]>+", &[2], None),
        ("root ::= !<[256]>* <[256]> .*", &[h, 257, 1, 256, h], end),
        ("root ::= !<[256]>* <[256]> .*", &[h, 256, 256], None),
        ("root ::= !<[256,257]> | !<[257,1]>", &[256], over),
        ("root ::= !<[256,257]> | !<[257,1]>", &[257], None),
        // Both ways at once.
        ("root ::= !<[1]> \"l\" | \"hell\"", &[257, l], over),
        ("root ::= (<[256]> \"l\"){2}", &[256, l, 256, l], over),
        // A character in parts, which only the rest of it follows: the bytes 0xe2, 0x82 and 0xac.
        ("root ::= !<[1]>", &[byte(0xe2)], go),
        ("root ::= !<[1]> !<[1]>", &[byte(0xe2), byte(0x82), byte(0xac)], go),
        ("root ::= !<[1]> \"l\"", &[byte(0xe2), byte(0x82), byte(0xac), l], over),
        ("root ::= !<[1]>*", &[byte(0xe2), l], None),
        ("root ::= !<[1]>*", &[byte(0x82)], None),
        ("root ::= !<[1]>* | .*", &[byte(0xe2), byte(0x82), byte(0xac)], end),
        // The end comes where the rules end, and what is not a token never does.
        ("root ::= !<[1]>", &[258], None),
        ("root ::= !<[1]>*", &[vocab.len() as u32 - 1], None),
    ] {
        assert_eq!(run(src, ids), want, "{src}, {ids:?}");
    }
    let mut st = Grammar::gbnf_of("root ::= !<[1]> <[2]>?", &tokenizer).unwrap().state();
    assert!(!st.allowed_tokens(&vocab, |id| id == 258)[258]);
    st.accept(5, &vocab[5]);
    assert!(st.allowed_tokens(&vocab, |id| id == 258)[258]);
    for src in ["<[258]>", "<[99999]>", "<[1-99999]>", "<[99999999999]>", "<[3-1]>", "<[]>", "<[1,]>", "<[1]", "<he>", "<he", "!", "!\"a\"", "<[-1]>"] {
        assert!(Grammar::gbnf_of(&format!("root ::= {src}"), &tokenizer).is_err(), "{src}");
    }
    assert!(Grammar::gbnf("root ::= <[1]>").unwrap_err().to_string().contains("tokenizer"));
    // Many of them are not slow.
    let many: Vec<String> = (0..20_000).map(|i| format!("{}<[{}]>", ["", "!"][i % 2], 1 + i % 250)).collect();
    let mut st = Grammar::gbnf_of(&format!("root ::= {}", many.join(" | ")), &tokenizer).unwrap().state();
    assert!(st.allowed_tokens(&vocab, |id| id == 258)[1]);
}
