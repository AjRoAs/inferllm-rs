//! What a batch does when the device has no memory for all of it. Apart from the other tests,
//! because the limit is for the whole program.

mod small;
#[path = "small/texts.rs"]
mod texts;

use inferllm_rs::Source;
use inferllm_rs::batch::{Batch, Event, Request};
use small::setup;
use texts::{All, finish, greedy, open, step, tokens};

/// With memory for some of the texts, all of them come out, the same as alone; one that does not fit
/// alone fails and the next one works. What was read is not read again if it can wait on the host.
#[test]
fn without_memory_the_texts_take_turns() {
    let device = setup().device;
    if device.memory_usage().is_none() {
        eprintln!("{} has no limit of memory: nothing to test", device.name());
        return;
    }
    let small = |name: &str| {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
        let source = Source::open(dir, &setup()).unwrap();
        let mut model = source.load().unwrap();
        model.config.context = 4096;
        (model, source.tokenizer().unwrap())
    };
    for (name, (model, tokenizer)) in [("small", open("memory")), ("small-qwen35", small("small-qwen35"))] {
        let text = |seed, n| tokens(n, seed).iter().map(|t| t % model.vocabulary() as u32).collect();
        let texts: Vec<Vec<u32>> = [60, 1300, 61, 1200, 62].iter().map(|&n| text(n as u64, n)).collect();
        let run = |limit: Option<u64>, shelf: usize, draft: bool| {
            device.release_memory().unwrap();
            assert!(device.limit_memory(limit));
            let mut batch = Batch::new(&model, &tokenizer, 3, 4096, None).park(shelf);
            if draft {
                batch = batch.draft(&model, 3, 0.0).guess_always();
            }
            let (mut all, mut read, mut left) = (All::new(), 0, texts.iter());
            // One after another: reading them all at once takes more than what they keep.
            while !(batch.is_idle() && left.len() == 0) {
                if let Some(t) = left.next() {
                    batch.submit(Request { ignore_end: true, mark: Some(50), ..greedy(t.clone(), 30) }).unwrap();
                }
                step(&mut batch, &mut all);
                read += batch.last().read;
            }
            // The first one goes on, after others had its slot.
            let next = [&texts[0][..], &all[&1].tokens, &[1, 2, 3]].concat();
            let id = batch.submit(Request { ignore_end: true, mark: Some(92), ..greedy(next, 5) }).unwrap();
            finish(&mut batch, &mut all);
            assert!(device.limit_memory(None));
            let last = all.remove(&id).unwrap();
            (all, read, last)
        };
        let (want, total, last) = run(None, 0, false);
        let want: Vec<_> = want.into_values().map(|g| g.tokens).collect();
        assert!(want.iter().all(|t| t.len() == 30) && last.cached < 60);
        device.release_memory().unwrap();
        let used = device.memory_usage().unwrap().used;
        let (mut turns, mut again) = (0, [0; 2]);
        for extra in [1, 3, 4, 6].map(|i| i * (640 << 10)) {
            for (i, shelf) in [0, usize::MAX].into_iter().enumerate() {
                let (all, read, last) = run(Some(used + extra), shelf, false);
                let failed = all.values().filter(|g| matches!(g.last, Some(Event::Failed(_)))).count();
                println!("{name}, {} KiB, {shelf}: {failed} failed, {read} read of {total}, then {}", extra >> 10, last.cached);
                // The long ones do not fit, and the short ones still come out.
                for ((got, want), text) in all.values().zip(&want).zip(&texts) {
                    match got.last {
                        Some(Event::Failed(_)) => assert!(text.len() > 1000, "{name}, {extra} bytes: {got:?}"),
                        _ => assert_eq!(&got.tokens, want, "{name}, {extra} bytes"),
                    }
                }
                if failed == 0 {
                    turns += 1;
                    again[i] += read.saturating_sub(total);
                }
            }
        }
        // What the draft model keeps gives way before the texts do.
        if model.session(None).can_rewind() {
            let (all, ..) = run(Some(used + 3 * (640 << 10)), 0, true);
            for ((got, want), text) in all.values().zip(&want).zip(&texts) {
                match got.last {
                    Some(Event::Failed(_)) => assert!(text.len() > 1000, "{name} with a draft: {got:?}"),
                    _ => assert_eq!(&got.tokens, want, "{name} with a draft"),
                }
            }
        }
        println!("{name}: {turns} without failures, tokens read again {again:?}");
        assert!(turns > 3, "{name}: few limits let the texts end");
        assert!(again[1] <= again[0], "{name}: {again:?} tokens read again");
        assert!(run(None, 0, false).0.values().map(|g| &g.tokens).eq(&want));
    }
}
