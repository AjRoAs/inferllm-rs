//! `/metrics`: what the server has done, in the text format of Prometheus and with the names of llama.cpp.
//!
//! A text that writes adds the time of each step it is in, so with several at once the seconds of writing are more
//! than those of the clock, and the rate is that of one text.

use super::*;
use crate::batch::Pass;
use std::fmt::Write;

/// What there is since the server started, with any model.
#[derive(Clone, Copy, Default)]
struct Totals {
    read: usize,
    cached: usize,
    reading: Duration,
    written: usize,
    writing: Duration,
    /// Tokens of each text that writes, but for the first.
    turns: usize,
    drafted: usize,
    accepted: usize,
    passes: usize,
    busy: usize,
    longest: usize,
}

#[derive(Default)]
pub(super) struct Metrics {
    now: Totals,
    /// As they were the last time that somebody asked: the rates are those since then.
    before: Totals,
}

impl Metrics {
    /// Adds a step of the batch, which took `time`.
    pub fn add(&mut self, pass: Pass, time: Duration, events: &[(u64, Event)]) {
        let now = &mut self.now;
        for (_, event) in events {
            match event {
                Event::Start { cached } => now.cached += cached,
                Event::Token(_) => now.written += 1,
                _ => {}
            }
        }
        if pass.busy == 0 {
            return;
        }
        now.read += pass.read;
        if pass.read > 0 {
            now.reading += time;
        }
        now.turns += pass.writing + pass.accepted;
        now.drafted += pass.drafted;
        now.accepted += pass.accepted;
        now.writing += time * pass.writing as u32;
        now.passes += 1;
        now.busy += pass.busy;
        now.longest = now.longest.max(pass.longest);
    }

    /// The text of `/metrics`, with how many texts have a slot and how many wait for one.
    pub fn text(&mut self, processing: usize, deferred: usize) -> String {
        let (now, before) = (self.now, std::mem::replace(&mut self.before, self.now));
        let rate = |n: usize, time: Duration| if time.is_zero() { 0.0 } else { n as f64 / time.as_secs_f64() };
        let mut out = String::new();
        let mut one = |name: &str, kind: &str, help: &str, value: f64| {
            let _ = write!(out, "# HELP llamacpp:{name} {help}\n# TYPE llamacpp:{name} {kind}\nllamacpp:{name} {value}\n");
        };
        one("prompt_tokens_total", "counter", "Prompt tokens read, without those in the cache", now.read as f64);
        one("prompt_tokens_cached_total", "counter", "Prompt tokens that were in the cache", now.cached as f64);
        one("prompt_seconds_total", "counter", "Time of the steps that read prompts", now.reading.as_secs_f64());
        one("tokens_predicted_total", "counter", "Tokens generated", now.written as f64);
        one("tokens_predicted_seconds_total", "counter", "Time generating, added for each text", now.writing.as_secs_f64());
        one("n_decode_total", "counter", "Steps of the model", now.passes as f64);
        one("spec_decode_num_draft_tokens_total", "counter", "Tokens guessed by the draft model", now.drafted as f64);
        one("spec_decode_num_accepted_tokens_total", "counter", "Those that were right", now.accepted as f64);
        one("n_tokens_max", "gauge", "Tokens of the longest text, with its prompt", now.longest as f64);
        let read = rate(now.read - before.read, now.reading - before.reading);
        one("prompt_tokens_seconds", "gauge", "Prompt tokens per second since the last time", read);
        let written = rate(now.turns - before.turns, now.writing - before.writing);
        one("predicted_tokens_seconds", "gauge", "Tokens per second of a text since the last time", written);
        one("requests_processing", "gauge", "Texts that have a slot", processing as f64);
        one("requests_deferred", "gauge", "Texts that wait for a slot", deferred as f64);
        let busy = now.busy as f64 / now.passes.max(1) as f64;
        one("n_busy_slots_per_decode", "gauge", "Mean of texts in each step of the model", busy);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_are_since_the_last_time() {
        let mut metrics = Metrics::default();
        let second = Duration::from_secs(1);
        let of = |text: &str, name: &str| -> f64 {
            let line = text.lines().find_map(|l| l.strip_prefix(&format!("llamacpp:{name} ")));
            line.unwrap().parse().unwrap()
        };
        // A prompt of 10 tokens beside two texts that write, and then only those.
        let events = [(3, Event::Start { cached: 4 }), (1, Event::Token(0)), (2, Event::Token(0)), (3, Event::Token(0))];
        metrics.add(Pass { read: 10, writing: 2, busy: 3, longest: 14, ..Pass::default() }, second, &events);
        metrics.add(Pass { read: 0, writing: 2, busy: 2, longest: 9, ..Pass::default() }, second, &[(1, Event::Token(0)), (2, Event::End)]);
        // One without anything to run.
        metrics.add(Pass::default(), second, &[]);
        let text = metrics.text(2, 5);
        for (name, want) in [
            ("prompt_tokens_total", 10.0), ("prompt_tokens_cached_total", 4.0), ("prompt_seconds_total", 1.0),
            ("tokens_predicted_total", 4.0), ("tokens_predicted_seconds_total", 4.0), ("n_decode_total", 2.0),
            ("n_tokens_max", 14.0), ("prompt_tokens_seconds", 10.0), ("predicted_tokens_seconds", 1.0),
            ("requests_processing", 2.0), ("requests_deferred", 5.0), ("n_busy_slots_per_decode", 2.5),
        ] {
            assert_eq!(of(&text, name), want, "{name}");
        }
        metrics.add(Pass { read: 6, writing: 0, busy: 1, longest: 6, ..Pass::default() }, second * 2, &[]);
        let text = metrics.text(0, 0);
        assert_eq!((of(&text, "prompt_tokens_seconds"), of(&text, "predicted_tokens_seconds")), (3.0, 0.0));
        assert_eq!((of(&text, "prompt_tokens_total"), of(&text, "n_tokens_max")), (16.0, 14.0));
    }
}
