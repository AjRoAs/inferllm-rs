//! What a batch does when the device has no memory for all of it. Apart from the other tests,
//! because the limit is for the whole program.

mod small;
#[path = "small/texts.rs"]
mod texts;

use inferllm_rs::Sampler;
use inferllm_rs::batch::{Batch, Event};
use small::setup;
use texts::{All, alone, finish, greedy, open, tokens};

/// With memory for some of the texts, all of them come out, the same as alone; one that does not fit
/// alone fails and the next one works.
#[test]
fn without_memory_the_texts_take_turns() {
    let (model, tokenizer) = open("memory");
    let device = setup().device;
    let Some(usage) = device.memory_usage() else {
        eprintln!("{} has no limit of memory: nothing to test", device.name());
        return;
    };
    let texts: Vec<Vec<u32>> = (0..5).map(|i| tokens(300 + i, 20 + i as u64)).collect();
    let want: Vec<_> = texts.iter().map(|t| alone(&model, &tokenizer, t, 40, Sampler::greedy())).collect();
    let run = |limit: Option<u64>| {
        device.release_memory().unwrap();
        assert!(device.limit_memory(limit));
        let mut batch = Batch::new(&model, &tokenizer, 5, 4096, None);
        let mut all = All::new();
        texts.iter().for_each(|t| {
            batch.submit(greedy(t.clone(), 40)).unwrap();
        });
        finish(&mut batch, &mut all);
        assert!(device.limit_memory(None));
        all
    };
    let mut turns = 0;
    for extra in [64 << 10, 1 << 20, 3 << 19, 2 << 20, 5 << 19, 3 << 20, 6 << 20, 12 << 20, 24 << 20] {
        let all = run(Some(usage.used + extra));
        let failed = all.values().filter(|g| matches!(g.last, Some(Event::Failed(_)))).count();
        println!("{} KiB: {failed} failed", extra >> 10);
        if failed == 0 {
            turns += 1;
            assert!(all.values().map(|g| &g.tokens).eq(&want), "{extra} bytes");
        }
    }
    assert!(turns > 0, "no limit let the texts end");
    assert!(run(None).values().map(|g| &g.tokens).eq(&want));
}
