//! Texts generated together against the same ones alone, on a small random model. Real ones are in
//! `models.rs`. `FORJA_TEST_DEVICE` says where; it is the CPU by default.

mod small;
#[path = "small/texts.rs"]
mod texts;

use forja::DType;
use forja::nn::KvPool;
use inferllm_rs::batch::{Batch, Event, Extra, Request};
use inferllm_rs::model::{BATCH, Next, Part};
use inferllm_rs::{Chat, Lora, Model, Sampler, Source, Template, Tokenizer, generate};
use texts::{All, Got, alone, finish, greedy, open, open_heads, step, tokens};

/// The logits of sequences of different lengths, together and alone.
#[test]
fn logits_do_not_depend_on_the_others() {
    let (model, _) = open("logits");
    forja::no_grad(|| {
        let texts: Vec<Vec<u32>> = [1, 70, 5, 200].iter().map(|&n| tokens(n, n as u64)).collect();
        let mut sessions: Vec<_> = texts.iter().map(|_| model.session(None)).collect();
        let (mut pool, mut ids) = (KvPool::new(), Vec::new());
        for round in 0..3 {
            let new: Vec<Vec<u32>> = match round {
                0 => texts.clone(),
                // One goes on with several tokens among others that write one.
                _ => (0..4).map(|i| tokens(if i == 2 { 9 } else { 1 }, 50 + 4 * round + i)).collect(),
            };
            // From the second round on, the first and the last go through a pool.
            let next: Vec<u32> = if round == 0 { vec![] } else { vec![new[3][0], new[0][0]] };
            let parts = new.iter().zip(&mut sessions).enumerate();
            let parts = parts.filter(|(i, _)| next.is_empty() || [1, 2].contains(i));
            let mut parts: Vec<Part> =
                parts.map(|(i, (tokens, session))| Part { tokens, session, logits: (i != 1).into() }).collect();
            let pooled = (round > 0).then_some(Next { pool: &mut pool, ids: &ids, tokens: &next });
            let got = model.forward_batch(pooled, &mut parts).unwrap();
            assert_eq!(got.shape(), [3, model.vocabulary()]);
            if round == 0 {
                ids = [3, 0].map(|i| pool.insert(sessions[i].caches())).to_vec();
            }
            let rows = if round == 0 { [0, 2, 3] } else { [3, 0, 2] };
            for (row, i) in rows.into_iter().enumerate() {
                let mut whole = texts[i].clone();
                (1..=round).for_each(|r| whole.extend(tokens(if i == 2 { 9 } else { 1 }, 50 + 4 * r + i as u64)));
                let want = model.forward(&whole, &mut model.session(None));
                let error = (&got.narrow(0, row, 1).reshape(&[model.vocabulary()]) - &want).abs().max().item();
                let size = want.abs().max().item();
                assert!(error <= 2e-5 * size, "round {round}, sequence {i}: {error} of {size}");
            }
        }
    });
}

/// Only the last token of a prompt goes through the whole last layer, and none of the parts before: the logits are those
/// of computing all the rows, also after going on.
#[test]
fn a_prompt_in_parts_gives_the_logits_of_the_whole() {
    let (model, _) = open("parts");
    forja::no_grad(|| {
        for n in [2, 512, 513, 1100] {
            let all = tokens(n + 1, n as u64);
            let mut session = model.session(None);
            for (from, to) in [(0, n), (n, n + 1)] {
                let got = model.forward(&all[from..to], &mut session);
                let want = model.logits(&all, to - 1, 1).reshape(&[model.vocabulary()]);
                let error = (&got - &want).abs().max().item();
                let size = want.abs().max().item();
                assert!(error <= 2e-5 * size, "{n} tokens, up to {to}: {error} of {size}");
            }
        }
    });
}

/// Thirteen texts of all lengths in three slots, some of them drawn at random, that arrive while
/// others are being written.
#[test]
fn every_text_is_the_one_it_gives_alone() {
    let ((many, tokenizer), (one, _)) = (open("alone"), open_heads("alone-one", 1, 1));
    let texts: Vec<(Vec<u32>, usize, Sampler)> = (0..13)
        .map(|i| {
            let length = [1, 300, 17, 64, 1100, 2, 129, 513, 40, 512, 7, 90, 33][i];
            let sampler = match i % 3 {
                0 => Sampler::new(0.9, 40, 0.95, 0.01, i as u64),
                _ => Sampler::greedy(),
            };
            (tokens(length, i as u64 + 1), 3 + i * 5 % 37, sampler)
        })
        .collect();
    for (model, cache) in [(&many, None), (&many, Some(DType::F16)), (&one, Some(DType::Q8_0))] {
        let mut batch = Batch::new(model, &tokenizer, 3, 4096, cache);
        let (mut all, mut ids) = (All::new(), Vec::new());
        for (prompt, max, sampler) in &texts {
            let (prompt, sampler) = (prompt.clone(), sampler.clone());
            ids.push(
                batch
                    .submit(Request { prompt, max: *max, sampler, ignore_end: false, grammar: None, strengths: None, mark: None })
                    .unwrap(),
            );
            (0..2).for_each(|_| step(&mut batch, &mut all));
        }
        finish(&mut batch, &mut all);
        let mut ended = 0;
        for (id, (prompt, max, sampler)) in ids.iter().zip(&texts) {
            let mut sampler = sampler.clone();
            let session = &mut model.session(cache);
            let want = generate(model, session, &tokenizer, &mut sampler, prompt, *max, |_| {});
            assert_eq!(all[id].tokens, want, "prompt of {} tokens, cache {cache:?}", prompt.len());
            let last = if want.len() == *max { Event::Length } else { Event::End };
            assert_eq!(all[id].last, Some(last));
            ended += (want.len() < *max) as usize;
        }
        assert!(ended < texts.len(), "all the texts were short");
    }
}

/// Those of a model that answers a text that it reads whole, with one cancelled among them.
#[test]
fn answers_are_those_it_gives_alone() {
    let source = Source::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/small-flan-t5"), &small::setup()).unwrap();
    let (model, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
    let (mut batch, mut all) = (Batch::new(&model, &tokenizer, 3, 1024, None), All::new());
    let ask = |prompt: Vec<u32>, max: usize| Request { ignore_end: true, ..greedy(prompt, max) };
    let prompts: Vec<Vec<u32>> = [1, 300, 17, 512, 40, 17].iter().map(|&n| tokens(n, n as u64).iter().map(|t| t % 256).collect()).collect();
    let mut ids = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        ids.push(batch.submit(ask(prompt.clone(), 5 + 7 * i)).unwrap());
        (0..2).for_each(|_| step(&mut batch, &mut all));
    }
    let gone = batch.submit(ask(prompts[1].clone(), 50)).unwrap();
    step(&mut batch, &mut all);
    batch.cancel(gone);
    assert!(batch.submit(ask(vec![5; 513], 5)).is_err() && batch.submit(ask(vec![5, 302], 5)).is_err());
    finish(&mut batch, &mut all);
    for (i, (id, prompt)) in ids.iter().zip(&prompts).enumerate() {
        let read = model.prompt(prompt.clone()).unwrap();
        let (mut session, mut want) = (model.session(None), Vec::<u32>::new());
        let mut next = read;
        while want.len() < 5 + 7 * i {
            let logits = model.forward(&next, &mut session).to_vec();
            next = vec![(0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32];
            want.extend(&next);
        }
        assert_eq!(all[id].tokens, want, "prompt of {} tokens", prompt.len());
    }
}

#[test]
fn a_known_beginning_is_not_read_again() {
    let (model, tokenizer) = open("prefix");
    let mut batch = Batch::new(&model, &tokenizer, 3, 4096, None);
    let mut all = All::new();
    let start = tokens(700, 3);
    let with = |more: &[u32]| [&start[..], more].concat();
    let check = |got: &Got, prompt: &[u32], cached: usize| {
        assert_eq!(got.cached, cached);
        assert_eq!(got.tokens, alone(&model, &tokenizer, prompt, 20, Sampler::greedy()));
    };

    // Two that start alike at the same time: the second waits for the first to read it.
    let (a, b) = (with(&[1, 2, 3]), with(&[4, 5]));
    let ids = [&a, &b].map(|p| batch.submit(greedy(p.clone(), 20)).unwrap());
    finish(&mut batch, &mut all);
    check(&all[&ids[0]], &a, 0);
    check(&all[&ids[1]], &b, 700);

    // The same again, a conversation that goes on, and one that goes back.
    let again = batch.submit(greedy(a.clone(), 20)).unwrap();
    finish(&mut batch, &mut all);
    check(&all[&again], &a, a.len() - 1);
    let more = [&b[..], &all[&ids[1]].tokens, &[9, 8, 7]].concat();
    let id = batch.submit(greedy(more.clone(), 20)).unwrap();
    finish(&mut batch, &mut all);
    // The last token written has not been through the model.
    check(&all[&id], &more, more.len() - 4);
    let back = batch.submit(greedy(start[..50].to_vec(), 20)).unwrap();
    finish(&mut batch, &mut all);
    check(&all[&back], &start[..50], 49);

    // A short beginning did not cost the long ones their place.
    let id = batch.submit(greedy(more.clone(), 20)).unwrap();
    finish(&mut batch, &mut all);
    check(&all[&id], &more, more.len() - 1);
}

/// A conversation that loses its slot goes on from where it was, if there is room for it on the host.
#[test]
fn what_loses_its_slot_waits_on_the_host() {
    let ((many, tokenizer), (one, _)) = (open("parked"), open_heads("parked-one", 1, 1));
    for (model, cache) in [(&many, None), (&many, Some(DType::F16)), (&one, Some(DType::Q8_0))] {
        let mut session = model.session(cache);
        forja::no_grad(|| model.forward(&tokens(10, 1), &mut session));
        let position = session.caches().iter().map(|c| c.bytes()).sum::<usize>() / 10;
        let run = |shelf: usize| {
            let mut batch = Batch::new(model, &tokenizer, 1, 4096, cache).park(shelf);
            let mut all = All::new();
            let mut ask = |prompt: &[u32]| {
                let id = batch.submit(Request { ignore_end: true, ..greedy(prompt.to_vec(), 20) }).unwrap();
                finish(&mut batch, &mut all);
                let got = all.remove(&id).unwrap();
                let session = &mut model.session(cache);
                let (mut next, mut want) = (prompt.to_vec(), Vec::new());
                for _ in 0..20 {
                    let logits = forja::no_grad(|| model.forward(&next, session)).to_vec();
                    want.push(Sampler::greedy().sample(&logits));
                    next = want[want.len() - 1..].to_vec();
                }
                assert_eq!(got.tokens, want, "{} tokens, {cache:?}, {shelf} bytes", prompt.len());
                got
            };
            let long = tokens(700, 5);
            let first = ask(&long);
            // The title of the conversation, which starts alike, and the next turn, twice.
            let title = [&long[..20], &tokens(30, 6)].concat();
            let more = [&long[..], &first.tokens, &tokens(9, 7)].concat();
            let more = [title.clone(), more.clone(), title, [&more[..], &tokens(5, 8)].concat()].map(|p| ask(&p).cached);
            // Back to the middle of what waits.
            let other = ask(&tokens(40, 9)).cached;
            let back = ask(&[&long[..300], &tokens(8, 10)].concat()).cached;
            (more, other, back)
        };
        assert_eq!(run(usize::MAX), ([20, 719, 49, 729], 0, 300));
        // Only the title fits, which starts like the last one, and nothing.
        assert_eq!(run(100 * position), ([20, 20, 49, 20], 0, 20));
        assert_eq!(run(0), ([20, 20, 20, 20], 0, 0));
    }
}

/// Nobody stops writing while a long prompt is read.
#[test]
fn a_long_prompt_leaves_room_for_the_others() {
    let (model, tokenizer) = open("long");
    let mut batch = Batch::new(&model, &tokenizer, 2, 4096, None);
    let mut all = All::new();
    let endless = |prompt| Request { ignore_end: true, ..greedy(prompt, 30) };
    let short = batch.submit(endless(tokens(3, 1))).unwrap();
    step(&mut batch, &mut all);
    let long = batch.submit(endless(tokens(4 * BATCH, 2))).unwrap();
    for i in 0..4 {
        step(&mut batch, &mut all);
        assert_eq!(all[&short].tokens.len(), 2 + i);
        assert!(all[&long].tokens.is_empty());
    }
    // Each step gave one place to the short text, so the last tokens need a fifth.
    step(&mut batch, &mut all);
    assert_eq!(all[&long].tokens.len(), 1);
}

#[test]
fn a_cancelled_text_leaves_its_place() {
    let (model, tokenizer) = open("cancel");
    let mut batch = Batch::new(&model, &tokenizer, 1, 4096, None);
    let mut all = All::new();
    let first = batch.submit(Request { ignore_end: true, ..greedy(tokens(40, 1), 4000) }).unwrap();
    let never = batch.submit(greedy(tokens(5, 2), 10)).unwrap();
    let last = batch.submit(greedy(tokens(6, 3), 10)).unwrap();
    (0..3).for_each(|_| step(&mut batch, &mut all));
    batch.cancel(first);
    batch.cancel(never);
    finish(&mut batch, &mut all);
    assert_eq!((all[&first].tokens.len(), all[&first].last.as_ref()), (3, None));
    assert!(!all.contains_key(&never));
    assert_eq!(all[&last].tokens, alone(&model, &tokenizer, &tokens(6, 3), 10, Sampler::greedy()));
}

#[test]
fn what_cannot_be_done_is_refused() {
    let (model, tokenizer) = open("refused");
    let mut batch = Batch::new(&model, &tokenizer, 1, 100, None);
    for (prompt, max) in [(vec![], 1), (vec![1], 0), (vec![1; 100], 1), (vec![259], 1)] {
        assert!(batch.submit(greedy(prompt, max)).is_err());
    }
    assert!(batch.is_idle());
    // The context ends the text.
    let id = batch.submit(Request { ignore_end: true, ..greedy(vec![1; 90], usize::MAX) }).unwrap();
    let mut all = All::new();
    finish(&mut batch, &mut all);
    assert_eq!((all[&id].tokens.len(), all[&id].last.as_ref()), (10, Some(&Event::Length)));
}

/// Qwen3.5, Dory 2.0, Mamba (whose state cannot go back to an earlier position), Mixtral (MoE), Hy-MT2, and some with a
/// parallel flow, other norms, or layers that do not rotate.
#[test]
fn other_kinds_of_layers() {
    let names = [
        "small-qwen35", "small-qwen35moe", "small-qwen3next", "small-qwen4", "small-qwen4moe", "small-hunyuan", "small-mixtral", "small-qwen2moe", "small-mamba", "small-dory/model.gguf", "small-cohere2",
        "small-gptneox", "small-olmo", "small-olmo3", "small-phi3", "small-smollm3", "small-mamba2",
        "small-rwkv7/model.gguf", "small-granitehybrid", "small-granitehybrid-experts",
        "small-falcon-h1", "small-jamba", "small-lfm2", "small-lfm2moe", "small-lfm3", "small-gemma4", "small-gemma4-moe",
        "small-mellum", "small-exaone-moe", "small-flint",
        "small-mistral4", "small-granite_swa",
    ];
    for name in names {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
        let source = Source::open(dir, &small::setup()).unwrap();
        let (model, tokenizer) = (source.load().unwrap(), source.tokenizer().unwrap());
        let text = |n: usize, seed: u64| -> Vec<u32> {
            tokens(n, seed).iter().map(|t| t % model.vocabulary() as u32).collect()
        };
        let mut batch = Batch::new(&model, &tokenizer, 4, 4096, None);
        let mut all = All::new();
        let endless = |prompt: &[u32], max| Request { ignore_end: true, ..greedy(prompt.to_vec(), max) };
        let mut check = |batch: &mut Batch, prompts: &[Vec<u32>]| -> Vec<Got> {
            let submit = |p: &Vec<u32>| {
                let id = batch.submit(endless(p, 12)).unwrap();
                step(batch, &mut all);
                id
            };
            let ids: Vec<u64> = prompts.iter().map(submit).collect();
            finish(batch, &mut all);
            let got: Vec<Got> = ids.iter().map(|id| all.remove(id).unwrap()).collect();
            for (prompt, got) in prompts.iter().zip(&got) {
                // One by one, without the tokens that end a text.
                let mut session = model.session(None);
                let (mut next, mut want) = (prompt.clone(), Vec::new());
                for _ in 0..12 {
                    let logits = forja::no_grad(|| model.forward(&next, &mut session)).to_vec();
                    let id = Sampler::greedy().sample(&logits);
                    want.push(id);
                    next = vec![id];
                }
                assert_eq!(got.tokens, want, "{name}, a prompt of {} tokens", prompt.len());
            }
            got
        };
        let start = text(100, 1);
        let first = check(&mut batch, &[start.clone(), text(1, 2), text(40, 3), text(7, 4)]);
        // It goes on after all that was read; another one leaves it halfway.
        let more = [&start[..], &first[0].tokens, &text(5, 5)].concat();
        let other = [&start[..60], &text(9, 6)].concat();
        let got = check(&mut batch, &[more, other]);
        let linear = LINEAR.contains(&name);
        let kept = if linear { [111, 0] } else { [111, 60] };
        assert_eq!([got[0].cached, got[1].cached], kept, "{name}");
    }
}

/// Models whose state is a summary of what was read, which cannot go back to any position.
const LINEAR: [&str; 16] = [
    "small-qwen35", "small-qwen35moe", "small-qwen3next", "small-qwen4", "small-qwen4moe", "small-mamba", "small-mamba2", "small-rwkv7/model.gguf", "small-dory/model.gguf", "small-granitehybrid",
    "small-granitehybrid-experts", "small-falcon-h1", "small-jamba", "small-lfm2", "small-lfm2moe", "small-lfm3",
];

fn linear(name: &str) -> (Model, Tokenizer) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    let source = Source::open(dir, &small::setup()).unwrap();
    let mut model = source.load().unwrap();
    model.config.context = 1 << 20;
    (model, source.tokenizer().unwrap())
}

fn small_tokens(model: &Model, n: usize, seed: u64) -> Vec<u32> {
    tokens(n, seed).iter().map(|t| t % model.vocabulary() as u32).collect()
}

/// Going back to a point gives the bits of never having gone on.
#[test]
fn a_state_goes_back_to_where_it_was_kept() {
    for name in LINEAR {
        let (model, _) = linear(name);
        let (text, other) = (small_tokens(&model, 120, 1), small_tokens(&model, 30, 2));
        let run = |tokens: &[u32], s: &mut _| forja::no_grad(|| model.forward(tokens, s)).to_vec();
        let mut session = model.session(None);
        assert_eq!((session.stop(Some(50), 120), session.stop(None, 120), session.stop(None, 5000)), (50, 120, 4096));
        for (from, to) in [(0, 50), (50, 90), (90, 120)] {
            run(&text[from..to], &mut session);
            session.keep(Some(if to == 120 { 7 } else { to }));
        }
        // One goes on in the same memory, and the other in a copy of it.
        let mut copy = session.clone();
        for (session, back, left) in [(&mut copy, 119, 90), (&mut session, 89, 50)] {
            assert_eq!((session.reachable(back), session.truncate(back), session.len()), (left, left, left), "{name}");
            let mut fresh = model.session(None);
            run(&text[..50], &mut fresh);
            if left == 90 {
                run(&text[50..90], &mut fresh);
            }
            for _ in 0..2 {
                assert_eq!(run(&other, session), run(&other, &mut fresh), "{name}, back to {left}");
            }
        }
        assert_eq!((session.truncate(49), session.reachable(60)), (0, 0));
        assert_eq!(run(&other, &mut session), run(&other, &mut model.session(None)));

        // The first point and the last ones stay.
        let mut session = model.session(None);
        for i in 0..12 {
            run(&text[i..i + 1], &mut session);
            session.keep(Some(i + 1));
        }
        assert_eq!([12, 11, 6, 5, 1].map(|n| session.reachable(n)), [12, 11, 6, 1, 1]);
    }
}

/// Several texts that start the same go on from there, also after a long conversation that begins so, and beside it.
#[test]
fn a_linear_state_keeps_the_start() {
    for name in LINEAR {
        let (model, tokenizer) = linear(name);
        for long in [40, 4200] {
            let start = small_tokens(&model, long, 1);
            let mut batch = Batch::new(&model, &tokenizer, 2, 20000, None);
            let submit = |batch: &mut Batch, prompt: &[u32], max| {
                let ask = Request { ignore_end: true, mark: Some(prompt.len() - 1), ..greedy(prompt.to_vec(), max) };
                batch.submit_with(ask, Extra { reuse: 0, start: Some(long) }).unwrap()
            };
            let mut text = start.clone();
            for turn in 0..12 {
                text.extend(small_tokens(&model, 20, 10 + turn));
                submit(&mut batch, &text, 1);
                finish(&mut batch, &mut All::new());
            }
            // Two at once: neither reads the start.
            let [one, two] = [50, 51].map(|seed| submit(&mut batch, &[&start[..], &small_tokens(&model, 30, seed)].concat(), 4));
            let mut all = All::new();
            finish(&mut batch, &mut all);
            assert_eq!([one, two].map(|id| all[&id].cached), [long; 2], "{name}");
        }
        // Without anything read, the second waits for the first to get to the end of the start.
        let start = small_tokens(&model, 40, 1);
        let mut batch = Batch::new(&model, &tokenizer, 2, 4096, None);
        let ids = [50, 51].map(|seed| {
            let prompt = [&start[..], &small_tokens(&model, 30, seed)].concat();
            let ask = Request { mark: Some(69), ..greedy(prompt, 4) };
            batch.submit_with(ask, Extra { reuse: 0, start: Some(40) }).unwrap()
        });
        let mut all = All::new();
        finish(&mut batch, &mut all);
        assert_eq!(ids.map(|id| all[&id].cached), [0, 40], "{name}");
    }
}

/// The same with a state that goes back only to some positions, which wait too.
#[test]
fn a_linear_state_waits_on_the_host() {
    for name in LINEAR {
        let (model, tokenizer) = linear(name);
        let ask = |batch: &mut Batch, prompt: &[u32], mark| {
            let mut all = All::new();
            let id = batch.submit(Request { ignore_end: true, mark: Some(mark), ..greedy(prompt.to_vec(), 8) }).unwrap();
            finish(batch, &mut all);
            all.remove(&id).unwrap()
        };
        let (long, other) = (small_tokens(&model, 100, 1), small_tokens(&model, 40, 2));
        let next = [&long[..93], &small_tokens(&model, 60, 3)].concat();
        let [stays, waits] = [(2, 0), (1, usize::MAX)].map(|(slots, shelf)| {
            let mut batch = Batch::new(&model, &tokenizer, slots, 4096, None).park(shelf);
            [(&long, 90), (&other, 30), (&next, 140), (&other, 30)].map(|(p, mark)| {
                let got = ask(&mut batch, p, mark);
                (got.cached, got.tokens)
            })
        });
        assert_eq!(waits, stays, "{name}");
        assert_eq!(waits.map(|(cached, _)| cached), [0, 0, 90, 30], "{name}");
    }
}

#[test]
fn a_conversation_that_changes_is_not_read_again() {
    for name in LINEAR {
        let (model, tokenizer) = linear(name);
        let mut batch = Batch::new(&model, &tokenizer, 2, 9000, None);
        let mut all = All::new();
        // The cuts are those of the batch: with others the last bits change.
        let want = |prompt: &[u32], cuts: &[usize]| {
            let (mut session, mut at) = (model.session(None), 0);
            for &cut in cuts {
                forja::no_grad(|| model.forward(&prompt[at..cut], &mut session));
                at = cut;
            }
            let (mut next, mut out) = (prompt[at..].to_vec(), Vec::new());
            for _ in 0..8 {
                out.push(Sampler::greedy().sample(&forja::no_grad(|| model.forward(&next, &mut session)).to_vec()));
                next = out[out.len() - 1..].to_vec();
            }
            out
        };
        let ask = |prompt: &[u32], mark| Request { ignore_end: true, mark, ..greedy(prompt.to_vec(), 8) };
        let start = small_tokens(&model, 100, 1);
        // Two alike: the second waits for the first to get to the mark.
        let ids = [0, 1].map(|_| batch.submit(ask(&start, Some(90))).unwrap());
        finish(&mut batch, &mut all);
        assert_eq!(ids.map(|id| all[&id].cached), [0, 90], "{name}");
        ids.iter().for_each(|id| assert_eq!(all[id].tokens, want(&start, &[90]), "{name}"));
        // The next turn is not what was written, and the one after it changes that one.
        let next = [&start[..93], &small_tokens(&model, 60, 2)].concat();
        let last = [&next[..141], &small_tokens(&model, 20, 3)].concat();
        for (prompt, mark, cached, cuts) in [(&next, 140, 90, &[90, 140][..]), (&last, 155, 140, &[90, 140, 155])] {
            let id = batch.submit(ask(prompt, Some(mark))).unwrap();
            finish(&mut batch, &mut all);
            assert_eq!((all[&id].cached, &all[&id].tokens), (cached, &want(prompt, cuts)), "{name}");
        }
        // Without a mark, those of every few thousand tokens.
        let long = small_tokens(&model, 8300, 4);
        for (end, cached) in [(8300, 0), (8250, 8192), (5000, 4096)] {
            let id = batch.submit(ask(&long[..end], None)).unwrap();
            finish(&mut batch, &mut all);
            assert_eq!(all[&id].cached, cached, "{name}");
        }
    }
}

/// A template that takes out of the answers what is not the last one, in [`Chat`].
#[test]
fn a_chat_with_a_linear_state_reads_only_what_is_new() {
    let template = "{% for m in messages %}[{{ m.role }}]{% if m.role == 'user' %}{{ m.content }}{% endif %}{% endfor %}\
        {% if add_generation_prompt %}[assistant]{% endif %}";
    let template = Template::new(template, Vec::new()).unwrap();
    let (model, tokenizer) = linear("small-qwen35");
    let mut chat = Chat::new(&model, &tokenizer, &template, model.session(None));
    let mut before = 0;
    for text in ["hello there", "and what else", "nothing"] {
        let turn = chat.send(text, &mut Sampler::greedy(), 6, |_| {}).unwrap();
        assert_eq!(turn.prompt - turn.read, before);
        before = turn.prompt - tokenizer.encode_chat("[assistant]").len();
    }
}

/// The answer in the conversation ends before the text, and the next turn goes on from there.
#[test]
fn a_chat_stops_at_a_text() {
    let (model, tokenizer) = linear("small-qwen35");
    let template = Template::of("chatml", Vec::new()).unwrap();
    let new = || Chat::new(&model, &tokenizer, &template, model.session(None));
    let whole = new().send("hello there", &mut Sampler::greedy(), 12, |_| {}).unwrap();
    let middle = whole.text.char_indices().nth(whole.text.chars().count() / 2).unwrap().0;
    let end = whole.text[middle..].chars().next().unwrap().to_string();
    let want = whole.text.split(&end).next().unwrap();
    let mut chat = new();
    chat.stops = vec![String::new(), end.clone()];
    let turn = chat.send("hello there", &mut Sampler::greedy(), 12, |_| {}).unwrap();
    assert_eq!(turn.text, want);
    assert!(turn.tokens < whole.tokens, "{end:?} in {:?}", whole.text);
    assert_eq!(chat.messages[1]["content"], want);
    chat.stops.clear();
    let second = chat.send("and more", &mut Sampler::greedy(), 5, |_| {}).unwrap().text;
    let mut other = new();
    other.messages = chat.messages[..2].to_vec();
    assert_eq!(other.send("and more", &mut Sampler::greedy(), 5, |_| {}).unwrap().text, second);
}

/// Texts with other strengths for two adapters go together, and each is the one of a model loaded with them. What one
/// has read is of no use to the others.
#[test]
fn each_text_has_its_adapters() {
    let dir = small::Dir::new("strengths");
    small::write(&dir, 2);
    let open = |[a, b]: [f32; 2]| {
        let loras = [small::adapter(&dir, "mlp.down_proj", [64, 128], a), small::adapter(&dir, "self_attn.q_proj", [64, 64], b)];
        let source = Source::open_with(&dir.0, &small::setup(), &loras, false).unwrap();
        (source.load().unwrap(), source.tokenizer().unwrap())
    };
    let (model, tokenizer) = open([0.5, 0.0]);
    assert!(model.adapters().eq([(0.5, true), (0.0, true)]));
    let all_strengths = [None, Some([1.0, 0.25]), Some([0.0, 0.0]), Some([0.5, 0.0]), Some([0.0, 1.0])];
    let mut batch = Batch::new(&model, &tokenizer, 4, 4096, None);
    let (mut all, mut ids) = (All::new(), Vec::new());
    let prompt = tokens(90, 8);
    for round in 0..2 {
        for strengths in all_strengths {
            let strengths = strengths.map(|s| s.to_vec());
            ids.push(batch.submit(Request { strengths, ..greedy(prompt.clone(), 25 + round) }).unwrap());
            step(&mut batch, &mut all);
        }
    }
    finish(&mut batch, &mut all);
    let mut different = std::collections::BTreeSet::new();
    for (i, id) in ids.iter().enumerate() {
        let strengths = all_strengths[i % 5];
        let want = alone(&open(strengths.unwrap_or([0.5, 0.0])).0, &tokenizer, &prompt, 25 + i / 5, Sampler::greedy());
        assert_eq!(all[id].tokens, want, "text {i}, {strengths:?}");
        different.insert(want[..20.min(want.len())].to_vec());
    }
    assert_eq!(different.len(), 4, "the adapters change nothing");
    // The first with each strengths reads it all, and the fourth waits for the first, which has the same.
    let cached: Vec<usize> = ids[..5].iter().map(|id| all[id].cached).collect();
    assert_eq!(cached, [0, 0, 0, 89, 0]);
    for wrong in [vec![1.0], vec![f32::NAN, 1.0]] {
        assert!(batch.submit(Request { strengths: Some(wrong), ..greedy(vec![1], 1) }).is_err());
    }
}

/// Adapters that come and go while others write. Each text is that of a model loaded with its own, also if it leaves
/// before the text ends.
#[test]
fn adapters_come_and_go() {
    let dir = small::Dir::new("come-and-go");
    small::write(&dir, 2);
    let loras = [
        small::adapter(&dir, "mlp.down_proj", [64, 128], 0.5),
        small::adapter(&dir, "self_attn.q_proj", [64, 64], 0.0),
        // The same matrix as the first, of another model.
        small::adapter(&dir, "mlp.up_proj", [128, 64], 0.0),
    ];
    let open = |loras: &[_]| Source::open_with(&dir.0, &small::setup(), loras, false).unwrap();
    let with = |strengths: [f32; 3]| {
        let each = loras.iter().zip(strengths).map(|(l, strength)| Lora { strength, ..l.clone() });
        open(&each.collect::<Vec<_>>()).load().unwrap()
    };
    let source = open(&loras[..1]);
    let (model, tokenizer, naming) = (source.load().unwrap(), source.tokenizer().unwrap(), source.naming().unwrap());
    let mut batch = Batch::new(&model, &tokenizer, 6, 4096, None);
    let (mut all, mut wanted) = (All::new(), Vec::new());
    let prompt = tokens(90, 8);
    let mut submit = |batch: &mut Batch, strengths: [f32; 3], given: Vec<f32>, len: usize| {
        let id = batch.submit(Request { strengths: Some(given), ..greedy(prompt.clone(), len) }).unwrap();
        wanted.push((id, strengths, len));
    };
    submit(&mut batch, [0.5, 0.0, 0.0], vec![0.5], 40);
    step(&mut batch, &mut all);
    assert_eq!(batch.load_adapter(&naming.open(&loras[1].path).unwrap()).unwrap(), 1);
    submit(&mut batch, [0.5, 1.0, 0.0], vec![0.5, 1.0], 40);
    step(&mut batch, &mut all);
    assert_eq!(batch.load_adapter(&naming.open(&loras[2].path).unwrap()).unwrap(), 2);
    submit(&mut batch, [0.5, 0.0, 1.0], vec![0.5, 0.0, 1.0], 30);
    submit(&mut batch, [0.0, -0.5, 2.0], vec![0.0, -0.5, 2.0], 30);
    submit(&mut batch, [0.5, 0.0, 0.0], vec![0.5, 0.0, 0.0], 25);
    (0..4).for_each(|_| step(&mut batch, &mut all));
    // Two texts have it.
    batch.unload_adapter(1).unwrap();
    submit(&mut batch, [0.5, 0.0, 1.0], vec![0.5, 0.0, 1.0], 20);
    finish(&mut batch, &mut all);
    let mut different = std::collections::BTreeSet::new();
    for (id, strengths, len) in &wanted {
        let want = alone(&with(*strengths), &tokenizer, &prompt, *len, Sampler::greedy());
        assert_eq!(all[id].tokens, want, "{strengths:?}");
        different.insert(want[..15.min(want.len())].to_vec());
    }
    assert_eq!(different.len(), 4, "the adapters change nothing");
    // What was read is of use to those with the same, and an adapter that came later changes nothing for the others.
    assert_eq!((all[&wanted[4].0].cached, all[&wanted[5].0].cached), (89, 89));

    for wrong in [0, 1, 3] {
        assert!(batch.submit(Request { strengths: Some(vec![0.5, 1.0]), ..greedy(vec![1], 1) }).is_err());
        assert!(batch.unload_adapter(wrong).is_err(), "{wrong}");
    }
    // Of other sizes, and of another format.
    let wide = small::adapter(&dir, "self_attn.q_proj", [64, 32], 1.0);
    assert!(batch.load_adapter(&naming.open(&wide.path).unwrap()).is_err());
    let other = small::adapter(&dir, "self_attn.other", [64, 64], 1.0);
    assert!(naming.open(&other.path).and_then(|a| batch.load_adapter(&a)).is_err());
    assert!(naming.open(&dir.0).is_err());
    let id = batch.submit(Request { strengths: Some(vec![0.5, 0.0, 1.0]), ..greedy(prompt.clone(), 20) }).unwrap();
    finish(&mut batch, &mut all);
    assert_eq!(all[&id].tokens, all[&wanted[5].0].tokens);
}

/// Pieces of a cache in blocks go to other positions, and a head that does not fill words is refused before anything.
#[test]
fn pieces_of_a_cache_in_blocks() {
    let (model, tokenizer) = open_heads("blocks", 1, 1);
    let mut batch = Batch::new(&model, &tokenizer, 1, 4096, Some(DType::Q8_0));
    let mut all = All::new();
    let (a, b, c) = (tokens(100, 1), tokens(70, 2), tokens(90, 3));
    for (prompt, cached) in [([&a[..], &b, &c].concat(), 0), ([&a[..], &c].concat(), 189)] {
        let id = batch.submit_with(greedy(prompt, 5), Extra { reuse: 16, start: None }).unwrap();
        finish(&mut batch, &mut all);
        assert_eq!(all[&id].cached, cached);
    }

    let dir = small::Dir::new("short-heads");
    small::write(&dir, 2);
    let place = |cache| Source::open(&dir.0, &small::setup()).unwrap().place(&small::setup(), 64, Some(cache));
    assert!(place(DType::F16).is_ok());
    assert!(place(DType::Q8_0).err().unwrap().to_string().contains("multiple of 64"));
}
