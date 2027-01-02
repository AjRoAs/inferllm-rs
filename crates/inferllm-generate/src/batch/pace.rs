//! How many tokens to guess for the texts of a [`Batch`](super::Batch) at each step: as many as give the most tokens per
//! second, by the time that the steps of before took and how many of their guesses were right. None is an answer too.

use std::collections::BTreeMap;

/// Trying another number than the best takes one part in this many of the time.
const TRIES: f64 = 32.0;
/// What is left of what was seen at a position each time that it is seen again.
const KEEP: f64 = 0.97;
/// How many guesses a position counts as having had already, as right as those of the position before it.
const PRIOR: f64 = 2.0;

#[derive(Default)]
pub(super) struct Pace {
    /// Tokens to guess for a text, at most.
    pub most: usize,
    /// Whether to guess always the most, whatever it takes.
    pub always: bool,
    /// Seconds of a step of the large model, by its rows.
    steps: BTreeMap<usize, f64>,
    /// Seconds of the small model for each token of the guesses.
    guess: Option<f64>,
    /// By position in a guess, how many times what was before it was right, and how many of them it was too.
    seen: Vec<[f64; 2]>,
    /// The best number of the last step.
    best: usize,
    /// The number that is being tried, until it gives an answer. The small model may have a text to read first.
    trying: Option<usize>,
    /// Whether the last try was of more than the best, and the next number for the others, which go through all: a size
    /// of step can take less than what those around it say.
    more: bool,
    turn: usize,
    /// Seconds to pay, with [`TRIES`] times as many of the best number, before trying again.
    debt: f64,
}

/// The mean of `old` and the later ones. What takes longer for once, such as building a kernel, counts little.
fn mean(old: Option<f64>, new: f64) -> f64 {
    old.map_or(new, |old| old + (new - old) * if new < old { 0.5 } else { 0.125 })
}

impl Pace {
    /// The seconds of a step of `rows`: on the line between the sizes around it, or on the one of all beyond them.
    pub fn step(&self, rows: usize) -> f64 {
        let size = |(&rows, &time): (&usize, &f64)| (rows as f64, time);
        let slope = |a: (f64, f64), b: (f64, f64)| (b.1 - a.1) / (b.0 - a.0).max(1.0);
        let (Some(first), Some(last)) = (self.steps.first_key_value().map(size), self.steps.last_key_value().map(size)) else {
            return 0.0;
        };
        let (below, above) = (self.steps.range(..=rows).next_back().map(size), self.steps.range(rows..).next().map(size));
        let ((at, time), slope) = match (below, above) {
            (Some(below), Some(above)) => (below, slope(below, above)),
            (near, _) => (near.unwrap_or(first), slope(first, last).max(0.0)),
        };
        // Fewer rows are not faster than each one of them.
        (time + slope * (rows as f64 - at)).max(time * (rows as f64 / at).min(1.0))
    }

    /// How many tokens to guess for texts that can have up to as many as `rooms` says of each.
    fn choose(&self, rooms: &[usize]) -> usize {
        let most = rooms.iter().copied().max().unwrap_or(0).min(self.most);
        let (mut rows, mut tokens) = (rooms.len(), rooms.len() as f64);
        let (mut best, mut speed) = (0, tokens / self.step(rows));
        // How likely a guess is if those before it are right, and that all are.
        let (mut next, mut all) = (0.5, 1.0);
        for k in 1..=most {
            let [reached, right] = self.seen.get(k - 1).copied().unwrap_or_default();
            next = (right + PRIOR * next) / (reached + PRIOR);
            all *= next;
            let texts = rooms.iter().filter(|&&room| room >= k).count();
            (rows, tokens) = (rows + texts, tokens + all * texts as f64);
            let new = tokens / (self.step(rows) + self.guess.unwrap_or(0.0) * k as f64);
            if new > speed {
                (best, speed) = (k, new);
            }
        }
        best
    }

    /// [`Pace::choose`], and now and then another number to see if something has changed.
    pub fn next(&mut self, rooms: &[usize]) -> usize {
        let most = rooms.iter().copied().max().unwrap_or(0).min(self.most);
        if self.always || most == 0 {
            return most;
        }
        // With a single size there is nothing to compare.
        self.best = if self.steps.len() < 2 { 0 } else { self.choose(rooms) };
        if self.trying.is_none() && self.debt <= 0.0 && !self.steps.is_empty() {
            self.more = !self.more;
            self.trying = Some(if self.more { (2 * self.best).max(1) } else { self.turn });
            self.turn = if self.more { self.turn } else { (self.turn + 1) % (self.most + 1) };
        }
        self.trying.unwrap_or(self.best).min(most)
    }

    /// Whether the small model has to read the prompts with the large one: otherwise it does when it is its turn.
    pub fn follows(&self) -> bool {
        self.always || self.best > 0 || self.trying.is_some_and(|k| k > 0) || self.steps.len() < 2
    }

    /// Takes what a step did: the seconds of the large model for `rows`, if it had nothing else, those of the small one
    /// for a token if they are known, those of all, and for each guess how many tokens it could have and how many were
    /// right.
    pub fn learn(&mut self, step: Option<(usize, f64)>, guess: Option<f64>, total: f64, guesses: &[(usize, usize)]) {
        if let Some((rows, time)) = step {
            let time = mean(self.steps.get(&rows).copied(), time);
            self.steps.insert(rows, time);
        }
        if let Some(time) = guess {
            self.guess = Some(mean(self.guess, time));
        }
        for &(tried, right) in guesses {
            for at in 0..tried.min(right + 1) {
                if self.seen.len() <= at {
                    self.seen.push([0.0; 2]);
                }
                let [reached, good] = &mut self.seen[at];
                (*reached, *good) = (*reached * KEEP + 1.0, *good * KEEP + f64::from(u8::from(at < right)));
            }
        }
        match self.trying {
            Some(k) => {
                self.debt += total;
                self.trying = self.trying.filter(|_| k > 0 && guesses.iter().all(|g| g.0 == 0));
            }
            None => self.debt = (self.debt - total / TRIES).max(0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps of a model and a small one that take `time(rows)` and `small` for each token, whose guesses are right one
    /// after another with the chance `good`. Returns the tokens per second, and how many were guessed in each step.
    fn run(pace: &mut Pace, steps: usize, texts: usize, time: impl Fn(usize) -> f64, small: f64, good: f64) -> (f64, Vec<usize>) {
        let (mut x, mut all, mut tokens, mut seconds) = (1u64, Vec::new(), 0, 0.0);
        for _ in 0..steps {
            let k = pace.next(&vec![pace.most; texts]);
            let guesses: Vec<(usize, usize)> = (0..texts)
                .map(|_| {
                    let right = (0..k).take_while(|_| {
                        x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                        ((x >> 33) as f64 / f64::from(1u32 << 31)) < good
                    });
                    (k, right.count())
                })
                .collect();
            let rows = texts * (1 + k);
            let total = time(rows) + small * k as f64;
            pace.learn(Some((rows, time(rows))), (k > 0).then_some(small), total, &guesses);
            tokens += texts + guesses.iter().map(|g| g.1).sum::<usize>();
            seconds += total;
            all.push(k);
        }
        (tokens as f64 / seconds, all)
    }

    /// Tokens per second of always guessing `k`, by the chances.
    fn speed(k: usize, texts: usize, time: impl Fn(usize) -> f64, small: f64, good: f64) -> f64 {
        let tokens: f64 = (0..=k).map(|j| good.powi(j as i32)).sum();
        texts as f64 * tokens / (time(texts * (1 + k)) + small * k as f64)
    }

    /// With any chances and times it is almost as fast as the best number for them, and when they change it finds the new
    /// one.
    #[test]
    fn the_number_of_guesses_follows_what_they_give() {
        let flat = |rows: usize| 0.010 + 0.0002 * rows as f64;
        let line = |rows: usize| 0.002 + 0.008 * rows as f64;
        let jump = |rows: usize| 0.010 * rows.div_ceil(4) as f64;
        let times: [(&str, &dyn Fn(usize) -> f64); 3] = [("flat", &flat), ("line", &line), ("jump", &jump)];
        let most = 8;
        let (mut none, mut several, mut whole) = (0, 0, 0);
        for (name, time) in times {
            for small in [0.0, 0.001, 0.02] {
                for texts in [1, 3] {
                    let mut pace = Pace { most, ..Pace::default() };
                    for good in [0.0, 0.95, 0.5, 0.0, 0.8] {
                        // What it takes to notice.
                        run(&mut pace, 600, texts, time, small, good);
                        let (got, all) = run(&mut pace, 3000, texts, time, small, good);
                        let speeds: Vec<f64> = (0..=most).map(|k| speed(k, texts, time, small, good)).collect();
                        let best = (0..=most).max_by(|&a, &b| speeds[a].total_cmp(&speeds[b])).unwrap();
                        let mean = all.iter().sum::<usize>() as f64 / all.len() as f64;
                        assert!(got > 0.9 * speeds[best], "{name} {small} {texts} {good}: {got} with {mean}, {best} is {}", speeds[best]);
                        assert!(all.iter().any(|&k| k > 0) && all.iter().all(|&k| k <= most));
                        match best {
                            0 => none += 1,
                            8 => whole += 1,
                            _ => several += 1,
                        }
                    }
                }
            }
        }
        assert!(none > 10 && several > 10 && whole > 2, "{none} {several} {whole}");
    }

    /// Only the texts with something to guess count, and with no time there is nothing to compare.
    #[test]
    fn rooms_of_the_texts() {
        let mut pace = Pace { most: 8, ..Pace::default() };
        assert_eq!(pace.next(&[8]), 0);
        pace.learn(Some((1, 0.01)), None, 0.01, &[(0, 0)]);
        assert_eq!(pace.next(&[0, 0]), 0);
        assert_eq!(pace.next(&[3]), 1);
        pace.learn(Some((2, 0.011)), None, 0.011, &[(1, 1)]);
        pace.learn(None, None, 0.0, &vec![(8, 8); 50]);
        assert_eq!((pace.next(&[3]), pace.next(&[0, 5]), pace.next(&[20])), (3, 5, 8));
        pace.learn(None, None, 0.0, &vec![(8, 0); 200]);
        assert_eq!(pace.next(&[8]), 0);
    }
}
