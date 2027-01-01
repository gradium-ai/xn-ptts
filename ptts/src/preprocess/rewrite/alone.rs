//! An English time or percentage that is the whole text, as a clock, a battery meter or a screen
//! reader sends it: "9:41" becomes "nine forty-one" and "Battery 80%" "Battery eighty percent".
//!
//! In a sentence the models read the digits. Alone they give some voices, cloned ones most of
//! all, too little to go on, and come out as noise or in another language. Splitting them, "9 41",
//! does not help; words do.

use super::{all_digits, split_suffix};

/// The words a label before a percentage may have: "Battery 80%", "Battery level: 80%". A longer
/// text is a sentence, which the models read.
const LABEL_WORDS: usize = 3;

/// "9:41", "9:41 PM", "9:41pm". The hours that are read already, "18:00" and "09:00", are left to
/// the local dates rule, and so is a time with seconds.
pub(super) fn time(text: &str) -> Option<String> {
    let (hour, rest) = text.split_once(':')?;
    let (minutes, rest) = rest.split_at_checked(2)?;
    let (meridiem, end) = match split_suffix(rest) {
        ("", end) => (None, end),
        (body, end) => {
            // The point of "p.m." is part of it, not the end of the sentence.
            let (body, end) = match end.strip_prefix('.') {
                Some(end) if body.contains('.') => (&rest[..body.len() + 1], end),
                _ => (body, end),
            };
            let body = body.trim_start();
            let known = ["am", "pm", "a.m", "p.m", "a.m.", "p.m."];
            (Some(known.contains(&body.to_lowercase().as_str()).then_some(body)?), end)
        }
    };
    let h = number(hour, 23).filter(|_| hour.len() <= 2)?;
    let m = number(minutes, 59)?;
    let read = match (m, meridiem) {
        (0, Some(_)) => words(h),
        (0, None) if (1..=12).contains(&h) && !hour.starts_with('0') => {
            format!("{} o'clock", words(h))
        }
        (0, None) => return None,
        // With the hyphen, "oh" is not heard as "or".
        (1..=9, _) => format!("{} oh-{}", words(h), words(m)),
        _ => format!("{} {}", words(h), words(m)),
    };
    let meridiem = meridiem.map(|m| format!(" {m}")).unwrap_or_default();
    Some(format!("{read}{meridiem}{end}"))
}

/// "80%", or a short label and a percentage, "Battery 80%". The character pass has made a colon
/// after the label a comma by now.
pub(super) fn percentage(text: &str) -> Option<String> {
    let (label, amount) = match text.rsplit_once(' ') {
        Some((label, amount)) => (Some(label), amount),
        None => (None, text),
    };
    let (body, end) = split_suffix(amount);
    let amount = words(number(body.strip_suffix('%')?, 100)?);
    let Some(label) = label else { return Some(format!("{amount} percent{end}")) };
    let name = label.strip_suffix(',').unwrap_or(label);
    let short = name.split(' ').count() <= LABEL_WORDS
        && name.split(' ').all(|w| !w.is_empty() && w.chars().all(char::is_alphabetic));
    short.then(|| format!("{label} {amount} percent{end}"))
}

/// The number `s` writes in one to three digits, up to `max`.
fn number(s: &str, max: usize) -> Option<usize> {
    (s.len() <= 3 && all_digits(s)).then(|| s.parse().ok()).flatten().filter(|n| *n <= max)
}

/// `n`, up to 100, in words.
fn words(n: usize) -> String {
    const SMALL: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 8] =
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
    match n {
        0..20 => SMALL[n].into(),
        100 => "one hundred".into(),
        _ if n.is_multiple_of(10) => TENS[n / 10 - 2].into(),
        _ => format!("{}-{}", TENS[n / 10 - 2], SMALL[n % 10]),
    }
}
