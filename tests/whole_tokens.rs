//! Whole tokens in GBNF grammars.

mod small;

use inferllm_rs::Source;
use inferllm_rs::grammar::{Grammar, Trigger};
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

/// Any text until a trigger, and the grammar from its start on.
#[test]
fn lazy_grammars() {
    let dir = Dir::new("lazy-grammars");
    write(&dir, 2);
    let source = Source::open(&dir.0, &setup()).unwrap();
    let tokenizer = source.tokenizer().unwrap();
    let vocab: Vec<Vec<u8>> = (0..tokenizer.vocab_size() as u32).map(|id| tokenizer.bytes(id, false)).collect();
    let id = |b: u8| vocab.iter().position(|x| *x == [b]).unwrap() as u32;
    let start = |src: &str, words: &[&str], tokens: &[u32]| {
        // Those between two `/` are regular expressions.
        let of = |w: &&str| match w.strip_prefix('/').and_then(|w| w.strip_suffix('/')) {
            Some(src) => Trigger::Regex(src.to_string()),
            None => Trigger::Text(w.to_string()),
        };
        let words: Vec<Trigger> = words.iter().map(of).collect();
        Grammar::gbnf_of(src, &tokenizer).unwrap().lazy(&tokenizer, &words, tokens).unwrap().state()
    };
    // The trigger can start and end inside a token: 256 is "he" and 257 "hel".
    let mut st = start("root ::= \"elhx\" [0-9]", &["zzz", "elh"], &[]);
    for id in [257, id(b'z'), 257] {
        assert!(st.is_waiting() && !st.is_over());
        st.accept(id, &vocab[id as usize]);
    }
    assert!(st.is_waiting());
    st.accept(id(b'h'), b"h");
    assert!(!st.is_waiting() && !st.is_dead());
    let mask = st.allowed_tokens(&vocab, |_| false);
    assert_eq!(mask.iter().filter(|x| **x).count(), 1);
    assert!(mask[id(b'x') as usize]);
    st.accept(id(b'x'), b"x");
    st.accept(id(b'7'), b"7");
    assert!(st.is_over());
    // By a regular expression, from its group on, in the middle of a token.
    let mut st = start("root ::= \"lhx\"", &["zzz", "/z[^z]*?e(l+)h/"], &[]);
    for id in [257, id(b'z'), 257] {
        st.accept(id, &vocab[id as usize]);
        assert!(st.is_waiting());
    }
    st.accept(256, b"he");
    assert!(!st.is_waiting() && st.is_dead());
    let mut st = start("root ::= \"lhx\"", &["/z[^z]*?e(l+)h/"], &[]);
    for id in [id(b'z'), 257, id(b'h'), id(b'x')] {
        st.accept(id, &vocab[id as usize]);
    }
    assert!(st.is_over());
    // What the token of the trigger brings and the grammar does not take.
    let mut st = start("root ::= \"hh\"", &["h"], &[]);
    st.accept(256, b"he");
    assert!(!st.is_waiting() && st.is_dead());
    // A token, and not its characters.
    let mut st = start("root ::= <[256]> \"!\"", &[], &[256]);
    for id in [id(b'h'), id(b'e'), 257] {
        st.accept(id, &vocab[id as usize]);
        assert!(st.is_waiting());
    }
    st.accept(256, b"he");
    assert!(!st.is_waiting() && st.allowed_tokens(&vocab, |_| false)[id(b'!') as usize]);
    let lazy = |words: &[Trigger], tokens: &[u32]| Grammar::json_object().lazy(&tokenizer, words, tokens);
    assert!(lazy(&[], &[]).is_err() && lazy(&[Trigger::Text(String::new())], &[]).is_err());
    let large = Trigger::WholeRegex("a{3000}".into());
    assert!(lazy(std::slice::from_ref(&large), &[]).is_ok() && lazy(&[large.clone(), large], &[]).is_err());
    assert!(lazy(&[], &[258]).is_err() && lazy(&[], &[99_999]).is_err());
}
