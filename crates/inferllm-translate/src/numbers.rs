//! Whether a translation keeps the numbers of its source, and how to put back one that changed.
//!
//! Spanish writes `1.234,5` and English `1,234.5`: those are the same number, so they are compared
//! by value. What is not a quantity (dates, versions, times) has to be the same text.

use crate::Language;
use std::ops::Range;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Number {
    pub range: Range<usize>,
    pub text: String,
}

#[derive(Debug, PartialEq)]
enum Value {
    /// Digits before and after the decimal mark, without leading or trailing zeros.
    Quantity(String, String),
    Verbatim(String),
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\u{a0}' | '\u{202f}' | '\u{2009}')
}

/// The numbers of a text: digits with single `.`, `,`, `:` or `/` between them, or groups of three
/// separated by spaces.
pub(crate) fn find(text: &str) -> Vec<Number> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let digit = |i: usize| chars.get(i).is_some_and(|c| c.1.is_ascii_digit());
    let run = |i: usize| (i..).take_while(|&j| digit(j)).count();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !digit(i) {
            i += 1;
            continue;
        }
        let first = i;
        i += run(i);
        if i - first <= 3 && chars[first].1 != '0' {
            while chars.get(i).is_some_and(|c| is_space(c.1)) && run(i + 1) == 3 {
                i += 4;
            }
        }
        while chars.get(i).is_some_and(|c| matches!(c.1, '.' | ',' | ':' | '/')) && digit(i + 1) {
            i += 1 + run(i + 1);
        }
        let range = chars[first].0..chars.get(i).map_or(text.len(), |c| c.0);
        out.push(Number { text: text[range.clone()].to_string(), range });
    }
    out
}

/// Decimal and thousands marks.
fn marks(language: Language) -> Option<(char, char)> {
    match language {
        Language::Spanish => Some((',', '.')),
        Language::English => Some(('.', ',')),
        Language::Other => None,
    }
}

fn value(text: &str, language: Language) -> Value {
    let joined: String = text.chars().filter(|&c| !is_space(c)).collect();
    let quantity = |whole: &str, fraction: &str| {
        let whole: String = whole.chars().filter(char::is_ascii_digit).collect();
        Value::Quantity(whole.trim_start_matches('0').into(), fraction.trim_end_matches('0').into())
    };
    let grouped = |s: &str, mark: char| {
        let mut parts = s.split(mark);
        let first = parts.next().unwrap_or("");
        (1..=3).contains(&first.len()) && !first.starts_with('0') && parts.all(|p| p.len() == 3)
    };
    let verbatim = || Value::Verbatim(joined.clone());
    if joined.contains([':', '/']) {
        return verbatim();
    }
    let marks_in: Vec<char> = joined.chars().filter(|c| !c.is_ascii_digit()).collect();
    match marks_in[..] {
        [] => quantity(&joined, ""),
        [mark] => {
            let (whole, fraction) = joined.split_once(mark).unwrap();
            let thousands = match marks(language) {
                Some((_, thousands)) => mark == thousands,
                // Unknown language: only the text can be compared.
                None => return verbatim(),
            };
            if thousands && grouped(&joined, mark) { quantity(&joined, "") } else { quantity(whole, fraction) }
        }
        [first, .., last] if first != last => {
            let (whole, fraction) = joined.rsplit_once(last).unwrap();
            if grouped(whole, first) { quantity(whole, fraction) } else { verbatim() }
        }
        [mark, ..] if grouped(&joined, mark) => quantity(&joined, ""),
        _ => verbatim(),
    }
}

/// The number as the target language writes it. Only the marks change.
fn localized(text: &str, from: Language, to: Language) -> String {
    let (Some((decimal, thousands)), Some((to_decimal, to_thousands))) = (marks(from), marks(to)) else {
        return text.to_string();
    };
    if from == to || matches!(value(text, from), Value::Verbatim(_)) {
        return text.to_string();
    }
    // The last mark is the decimal one if what `value` read has a fraction.
    let has_fraction = matches!(value(text, from), Value::Quantity(_, f) if !f.is_empty())
        || text.contains(decimal) && !text.ends_with(decimal);
    let last = text.rfind([decimal, thousands]);
    let swap = |(i, c): (usize, char)| match c {
        _ if has_fraction && Some(i) == last => to_decimal,
        '.' | ',' => to_thousands,
        c => c,
    };
    text.char_indices().map(swap).collect()
}

const SPANISH: [&[&str]; 21] = [
    &["cero"],
    &["un", "uno", "una", "primer", "primero", "primera"],
    &["dos", "segundo", "segunda"],
    &["tres", "tercer", "tercero", "tercera"],
    &["cuatro", "cuarto", "cuarta"],
    &["cinco", "quinto", "quinta"],
    &["seis", "sexto", "sexta"],
    &["siete", "séptimo", "séptima"],
    &["ocho", "octavo", "octava"],
    &["nueve", "noveno", "novena"],
    &["diez", "décimo", "décima"],
    &["once"],
    &["doce", "mediodía", "medianoche"],
    &["trece"],
    &["catorce"],
    &["quince"],
    &["dieciséis"],
    &["diecisiete"],
    &["dieciocho"],
    &["diecinueve"],
    &["veinte"],
];
const ENGLISH: [&[&str]; 21] = [
    &["zero"],
    &["one", "a", "an", "first"],
    &["two", "second"],
    &["three", "third"],
    &["four", "fourth"],
    &["five", "fifth"],
    &["six", "sixth"],
    &["seven", "seventh"],
    &["eight", "eighth"],
    &["nine", "ninth"],
    &["ten", "tenth"],
    &["eleven", "eleventh"],
    &["twelve", "twelfth", "noon", "midnight"],
    &["thirteen", "thirteenth"],
    &["fourteen", "fourteenth"],
    &["fifteen", "fifteenth"],
    &["sixteen", "sixteenth"],
    &["seventeen", "seventeenth"],
    &["eighteen", "eighteenth"],
    &["nineteen", "nineteenth"],
    &["twenty", "twentieth"],
];

/// Whether `output` writes a small number in words.
fn in_words(number: &Value, output: &str, language: Language) -> bool {
    let table = match language {
        Language::Spanish => &SPANISH,
        Language::English => &ENGLISH,
        Language::Other => return false,
    };
    let Value::Quantity(whole, fraction) = number else { return false };
    let n = if whole.is_empty() { Some(0) } else { whole.parse::<usize>().ok() };
    let Some(n) = n.filter(|_| fraction.is_empty()) else { return false };
    let words = || output.split(|c: char| !c.is_alphanumeric());
    // Centuries: `17th` and `XVII`, `1800s` and `XIX`.
    let century = if n >= 1000 && n.is_multiple_of(100) { n / 100 + 1 } else { n };
    roman(century).is_some_and(|r| words().any(|w| w == r))
        || table.get(n).is_some_and(|table| words().any(|w| table.contains(&w.to_lowercase().as_str())))
}

/// Roman numerals up to 30: above, some are common letters or words.
fn roman(n: usize) -> Option<String> {
    let ones = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"];
    (1..=30).contains(&n).then(|| "X".repeat(n / 10) + ones[n % 10])
}

/// Different ways to say the same: `1990s` and `años 90`, `2 billion` and `2000 millones`, 15:30
/// and 3:30.
fn equivalent(a: &Value, b: &Value, output: &str) -> bool {
    use Value::*;
    match (a, b) {
        (Quantity(a, fa), Quantity(b, fb)) => {
            let decade = |long: &str, short: &str| {
                long.len() == 4 && short.len() == 2 && long.ends_with(short) && short.ends_with('0')
            };
            if fa.is_empty() && fb.is_empty() && (decade(a, b) || decade(b, a)) {
                return true;
            }
            let output = output.to_lowercase();
            let scale =
                ["mil", "millones", "millón", "thousand", "million", "billion", "trillion", "millardos", "billones"];
            let scaled = output.split(|c: char| !c.is_alphanumeric()).any(|w| scale.contains(&w));
            // Moves the decimal mark three places.
            let shifted = |w: &str, f: &str| {
                let f = format!("{f:0<3}");
                let whole = format!("{w}{}", &f[..3]);
                (whole.trim_start_matches('0').to_string(), f[3..].trim_end_matches('0').to_string())
            };
            scaled && (shifted(a, fa) == (b.clone(), fb.clone()) || shifted(b, fb) == (a.clone(), fa.clone()))
        }
        (Verbatim(a), Verbatim(b)) => {
            let time = |t: &str| {
                let (h, rest) = t.split_once(':')?;
                Some((h.parse::<u32>().ok()? % 12, rest.to_string()))
            };
            time(a).is_some() && time(a) == time(b)
        }
        // `15.30` is also an hour.
        (Quantity(h, m), Verbatim(t)) | (Verbatim(t), Quantity(h, m)) => {
            t.split_once(':').is_some_and(|(th, tm)| th.trim_start_matches('0') == h && tm.trim_end_matches('0') == m)
        }
    }
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Check {
    /// Numbers of the source that the translation does not have.
    pub missing: Vec<Number>,
    /// Numbers of the translation that do not come from the source.
    pub extra: Vec<Number>,
}

pub(crate) fn check(source: &str, from: Language, output: &str, to: Language) -> Check {
    let mut wanted = find(source);
    let mut extra = find(output);
    let mut settle = |same: &dyn Fn(&Number, &Number) -> bool| {
        wanted.retain(|n| {
            let found = extra.iter().position(|m| same(n, m));
            found.map(|i| extra.remove(i)).is_none()
        });
    };
    settle(&|n, m| value(&n.text, from) == value(&m.text, to));
    settle(&|n, m| equivalent(&value(&n.text, from), &value(&m.text, to), output));
    wanted.retain(|n| !in_words(&value(&n.text, from), output, to));
    extra.retain(|m| !in_words(&value(&m.text, to), source, from));
    Check { missing: wanted, extra }
}

/// Adds to what [`repair`] changes the numbers that the translation copies with the marks of the
/// source, such as `1.234,5` in English: their value is clear, so [`check`] accepts them.
pub(crate) fn rewrite(c: &mut Check, source: &str, from: Language, output: &str, to: Language) {
    let source = find(source);
    let copied = |m: &Number| {
        let n = source.iter().find(|n| n.text == m.text)?;
        let two_marks = n.text.contains('.') && n.text.contains(',');
        (two_marks && localized(&n.text, from, to) != n.text).then(|| n.clone())
    };
    let found: Vec<(Number, Number)> = find(output).into_iter().filter_map(|m| Some((copied(&m)?, m))).collect();
    // Only when nothing else is wrong: which number is which has to be clear.
    if c.missing.is_empty() && c.extra.is_empty() {
        (c.missing, c.extra) = found.into_iter().unzip();
    }
}

/// Whether one looks like a wrong copy of the other: the same digits in another order, or at most
/// half of them changed. `37` and `17` do; `5` and `1998` do not.
fn alike(a: &str, b: &str) -> bool {
    let digits = |s: &str| s.bytes().filter(u8::is_ascii_digit).collect::<Vec<u8>>();
    let (a, b) = (digits(a), digits(b));
    let sorted = |v: &[u8]| {
        let mut v = v.to_vec();
        v.sort_unstable();
        v
    };
    // Edit distance.
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut corner = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let change = corner + (x != y) as usize;
            corner = row[j + 1];
            row[j + 1] = change.min(row[j] + 1).min(corner + 1);
        }
    }
    sorted(&a) == sorted(&b) || 2 * row[b.len()] <= a.len().max(b.len())
}

/// Replaces the wrong numbers of a translation with those that it lacks, in order, when there are
/// as many of both and they look alike. `None` if it cannot tell which is which.
pub(crate) fn repair(output: &str, c: &Check, from: Language, to: Language) -> Option<String> {
    if c.missing.len() != c.extra.len() || !c.missing.iter().zip(&c.extra).all(|(n, m)| alike(&n.text, &m.text)) {
        return None;
    }
    let mut out = output.to_string();
    for (n, m) in c.missing.iter().zip(&c.extra).rev() {
        out.replace_range(m.range.clone(), &localized(&n.text, from, to));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Language::*;

    #[test]
    fn finds() {
        let texts = |t: &str| find(t).into_iter().map(|n| n.text).collect::<Vec<_>>();
        assert_eq!(
            texts("El 12/05/2020 a las 15:30, 1.234,56 € y 10 000 (o 2 500 000,5), COVID-19, v2.5.1."),
            ["12/05/2020", "15:30", "1.234,56", "10 000", "2 500 000,5", "19", "2.5.1"]
        );
        assert_eq!(texts("En 1998 300 personas, 5, 6 y 7."), ["1998", "300", "5", "6", "7"]);
    }

    #[test]
    fn same_numbers() {
        for (es, en) in [
            ("1.234,56", "1,234.56"),
            ("1.234", "1,234"),
            ("1.234", "1234"),
            ("10 000", "10,000"),
            ("3,5", "3.5"),
            ("3.5", "3.5"),
            ("0,250", "0.25"),
            ("1.234.567", "1,234,567"),
            ("2.5.1", "2.5.1"),
            ("12/05/2020", "12/05/2020"),
            ("a las 15:30", "at 3:30 p.m."),
            ("a las 15.30", "at 15:30"),
            ("los años 90", "the 1990s"),
            ("2.000 millones", "2 billion"),
            ("1.500 millones", "1.5 billion"),
            ("los 5 gatos", "the five cats"),
            ("el 1.er día", "the first day"),
        ] {
            assert_eq!(check(es, Spanish, en, English).missing, [], "{es} -> {en}");
            assert_eq!(check(en, English, es, Spanish).missing, [], "{en} -> {es}");
        }
    }

    #[test]
    fn centuries() {
        for (en, es) in [
            ("between the 10th - 11th centuries and the 14th century", "entre los siglos X y XI y el siglo XIV"),
            ("since the 1800s", "desde el siglo XIX"),
            ("in the 20th century", "en el siglo XX"),
        ] {
            assert_eq!(check(en, English, es, Spanish), Check::default());
        }
    }

    #[test]
    fn changed_numbers() {
        for (es, en, fixed) in [
            ("Son 1.234 casas", "They are 1.234 houses", "They are 1,234 houses"),
            ("Son 1.234.567,89 pesos", "It is 1.23456789 pesos", "It is 1,234,567.89 pesos"),
            ("De 3,50 a 4,75", "From 3.50 to 4.57", "From 3.50 to 4.75"),
            ("El 12/05/2020 a las 9:15", "On 12/05/2002 at 9:51", "On 12/05/2020 at 9:15"),
            ("Tel. 4567-8901", "Tel. 4567-8910", "Tel. 4567-8901"),
            ("Pesa 1.500 kg", "It weighs 1500000 kg", "It weighs 1,500 kg"),
        ] {
            let c = check(es, Spanish, en, English);
            assert_eq!(repair(en, &c, Spanish, English).as_deref(), Some(fixed));
            assert!(!c.missing.is_empty());
            assert_eq!(check(es, Spanish, fixed, English), Check::default());
        }
        let en = "It needs 1.234,5 kg of 3.5";
        let mut c = check("Necesita 1.234,5 kg de 3,5", Spanish, en, English);
        assert_eq!(c, Check::default());
        rewrite(&mut c, "Necesita 1.234,5 kg de 3,5", Spanish, en, English);
        assert_eq!(repair(en, &c, Spanish, English).as_deref(), Some("It needs 1,234.5 kg of 3.5"));
        // Not a wrong copy: only a warning.
        let en = "In 1998 there were ships";
        assert_eq!(repair(en, &check("Hubo 5 barcos", Spanish, en, English), Spanish, English), None);
        let en = "In the 17th century ships came";
        let c = check("En el siglo XVII llegaron 37 barcos", Spanish, en, English);
        assert_eq!((c.missing.len(), c.extra.len(), repair(en, &c, Spanish, English)), (1, 0, None));
        let c = check("Tiene 37 gatos", Spanish, "He has cats", English);
        assert_eq!((c.missing.len(), repair("He has cats", &c, Spanish, English)), (1, None));
    }
}
