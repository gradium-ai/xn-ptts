//! French readings of written forms the model otherwise misreads: amounts in M€, numeric dates,
//! short ranges, codes, version numbers, Roman numerals and a few abbreviations.

use super::{Rules, abbreviations::roman, all_digits, numbers, split_suffix};
use crate::preprocess::Lang;

/// The French reading of the span `words` starts with, and how many words it used; `before` are
/// the words of the text before it, as written.
pub(super) fn span(before: &[&str], words: &[&str], rules: Rules) -> Option<(String, usize)> {
    let prev = before.last().copied();
    let numbers = rules.has("numbers");
    let abbreviations = rules.has("abbreviations");
    None.or_else(|| numbers.then(|| money(words)).flatten())
        .or_else(|| numbers.then(|| date(words[0])).flatten().map(|r| (r, 1)))
        .or_else(|| numbers.then(|| range(before, words[0])).flatten().map(|r| (r, 1)))
        .or_else(|| numbers.then(|| ordinal_range(words[0])).flatten().map(|r| (r, 1)))
        .or_else(|| numbers.then(|| roman_ordinal(prev, words)).flatten().map(|r| (r, 1)))
        .or_else(|| numbers.then(|| regnal(prev, words[0])).flatten().map(|r| (r, 1)))
        .or_else(|| numbers.then(|| scale(before, words[0])).flatten().map(|r| (r, 1)))
        .or_else(|| numbers.then(|| version(prev, words[0])).flatten().map(|r| (r, 1)))
        .or_else(|| numbers.then(|| code(words[0])).flatten().map(|r| (r, 1)))
        .or_else(|| abbreviations.then(|| abbreviation(prev, words)).flatten())
}

const MONTHS: [&str; 12] = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
];

/// The French ordinals from 1 to 21, enough for centuries and school years.
fn ordinal(n: u32) -> Option<&'static str> {
    const ORDINALS: [&str; 21] = [
        "premier",
        "deuxième",
        "troisième",
        "quatrième",
        "cinquième",
        "sixième",
        "septième",
        "huitième",
        "neuvième",
        "dixième",
        "onzième",
        "douzième",
        "treizième",
        "quatorzième",
        "quinzième",
        "seizième",
        "dix-septième",
        "dix-huitième",
        "dix-neuvième",
        "vingtième",
        "vingt et unième",
    ];
    ORDINALS.get((n as usize).checked_sub(1)?).copied()
}

/// "3,5 M€" as "3,5 millions d'euros", "12 Md€" as "12 milliards d'euros", "85 k€" as "85 mille
/// euros"; a million and a milliard stay singular below two. The model has not seen these
/// symbols and reads "M€" as metres.
fn money(words: &[&str]) -> Option<(String, usize)> {
    let [amount, symbol, ..] = words else { return None };
    let (symbol, end) = split_suffix(symbol);
    let value: f64 = amount.replace(',', ".").parse().ok()?;
    let plural = if value >= 2.0 { "s" } else { "" };
    let unit = match symbol {
        "M€" => format!("million{plural} d'euros"),
        "Md€" | "Mds€" => format!("milliard{plural} d'euros"),
        "k€" => "mille euros".into(),
        _ => return None,
    };
    let amount = numbers::numbers(amount, Lang::Fr).unwrap_or_else(|| amount.to_string());
    Some((format!("{amount} {unit}{end}"), 2))
}

/// A date written with a two-digit day and month, "01/07" or "03/02/2026", read with the name of
/// the month, "premier juillet". A one-digit part may be a fraction, "1/2", and stays.
fn date(word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    let mut parts = body.split('/');
    let (day, month, year) = (parts.next()?, parts.next()?, parts.next());
    let year_ok = year.is_none_or(|y| (y.len() == 2 || y.len() == 4) && all_digits(y));
    if parts.next().is_some() || day.len() != 2 || month.len() != 2 || !year_ok {
        return None;
    }
    let (day, month): (u32, usize) = (day.parse().ok()?, month.parse().ok()?);
    if !(1..=31).contains(&day) || !(1..=12).contains(&month) {
        return None;
    }
    let day = if day == 1 { "premier".to_string() } else { day.to_string() };
    let year = year.map(|y| format!(" {y}")).unwrap_or_default();
    Some(format!("{day} {}{year}{end}", MONTHS[month - 1]))
}

/// The words that make a short range nearby a score, "gagné 3-2", which the model already reads
/// as one.
const SCORE_WORDS: &[&str] =
    &["score", "gagné", "gagne", "remporté", "mené", "battu", "victoire", "vainqueur", "mi-temps"];

/// A range from a single digit, "1-3", read "1 à 3"; "du 3-17" is "du 3 au 17" and "entre 2-4"
/// "entre 2 et 4". The numbers rule reads the ranges of longer numbers; written as one word,
/// these are read as a number, "treize".
fn range(before: &[&str], word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    let (from, to) = body.split_once(['-', '–'])?;
    if from.len() != 1 || !all_digits(from) || to.is_empty() || to.len() > 2 || !all_digits(to) {
        return None;
    }
    let near = &before[before.len().saturating_sub(6)..];
    if near.iter().any(|w| SCORE_WORDS.contains(&split_suffix(&w.to_lowercase()).0)) {
        return None;
    }
    let link = match before.last().map(|w| w.to_lowercase()).as_deref() {
        Some("le") => return None,
        Some("du") => "au",
        Some("entre") => "et",
        _ => "à",
    };
    Some(format!("{from} {link} {to}{end}"))
}

/// "5e-3e" as "cinquième à troisième".
fn ordinal_range(word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    let (from, to) = body.split_once(['-', '–'])?;
    let read = |s: &str| ordinal(s.strip_suffix('e').filter(|n| all_digits(n))?.parse().ok()?);
    Some(format!("{} à {}{end}", read(from)?, read(to)?))
}

/// The words a Roman ordinal is read before: "XVe siècle" is "quinzième siècle".
const ORDINAL_BEFORE: &[&str] =
    &["siècle", "siècles", "millénaire", "millénaires", "arrondissement", "dynastie", "République"];

/// A Roman ordinal, "XVe siècle", "Ve République", and "Ier" or "Ire" after a name, "François
/// Ier". The model reads the numeral of a century as another one, "XVe" as "XIXe".
fn roman_ordinal(prev: Option<&str>, words: &[&str]) -> Option<String> {
    let (body, end) = split_suffix(words[0]);
    if let Some(first) = match body {
        "Ier" => Some("premier"),
        "Ire" => Some("première"),
        _ => None,
    } {
        let after_name = prev.is_some_and(|p| p.starts_with(char::is_uppercase));
        let before_ordinal_word =
            words.get(1).is_some_and(|w| ORDINAL_BEFORE.contains(&split_suffix(w).0));
        return (after_name || before_ordinal_word).then(|| format!("{first}{end}"));
    }
    let numeral = ["ème", "e"].iter().find_map(|s| body.strip_suffix(s))?;
    let next = split_suffix(words.get(1)?).0;
    ORDINAL_BEFORE.contains(&next).then_some(())?;
    Some(format!("{}{end}", ordinal(roman(numeral)?)?))
}

/// The names a Roman numeral is a regnal number after, read as a cardinal in French: "Louis XIV"
/// is "Louis quatorze". "I" is "premier", written "Ier" and read by [`roman_ordinal`].
const RULERS: &[&str] = &[
    "Louis",
    "Henri",
    "Charles",
    "François",
    "Philippe",
    "Napoléon",
    "Jean",
    "Jean-Paul",
    "Pie",
    "Benoît",
    "Léon",
    "Grégoire",
    "Clément",
    "Innocent",
    "Édouard",
    "Guillaume",
    "Frédéric",
    "Richard",
    "Elizabeth",
    "Élisabeth",
    "George",
    "Georges",
    "Jacques",
    "Alexandre",
    "Nicolas",
    "Pierre",
    "Victor-Emmanuel",
    "Ferdinand",
    "Alphonse",
    "Juan",
    "Carlos",
];

fn regnal(prev: Option<&str>, word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    RULERS.contains(&prev?).then_some(())?;
    let n = roman(body).filter(|&n| n >= 2)?;
    Some(format!("{n}{end}"))
}

/// A map scale after "échelle", "1:25000", read "un sur 25000" rather than as a time.
fn scale(before: &[&str], word: &str) -> Option<String> {
    let near = &before[before.len().saturating_sub(3)..];
    near.iter().any(|w| w.to_lowercase().ends_with("échelle")).then_some(())?;
    let (body, end) = split_suffix(word);
    let n = body.strip_prefix("1:").filter(|n| all_digits(n))?;
    Some(format!("un sur {n}{end}"))
}

/// The words a version number follows.
const SOFTWARE: &[&str] = &[
    "version", "v.", "patch", "Node", "Java", "Python", "iOS", "Android", "Windows", "macOS",
    "Linux", "Chrome", "Firefox", "Ubuntu",
];

/// A version number after a software word, "version 10.0.19045", read with its points: "10 point
/// 0 point 19045". Read as a number, it loses its groups.
fn version(prev: Option<&str>, word: &str) -> Option<String> {
    SOFTWARE.contains(&prev?).then_some(())?;
    let (body, end) = split_suffix(word);
    let parts: Vec<&str> = body.split('.').collect();
    (parts.len() >= 2 && parts.iter().all(|p| all_digits(p))).then_some(())?;
    Some(format!("{}{end}", parts.join(" point ")))
}

/// A code made of a letter prefix and dashed groups, "INV-2026-144", "AB-4471-Z", spelled out:
/// letters and digits one by one, a comma between groups, "I N V, 2 0 2 6, 1 4 4". Needs three
/// digits in a group or two groups after the prefix, so "COVID-19" and "F-16" stay words.
fn code(word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    let mut groups = body.split(['-', '‑']);
    let prefix = groups.next()?;
    let rest: Vec<&str> = groups.collect();
    let letters = |s: &str| s.chars().all(|c| c.is_ascii_uppercase());
    let long_digits = rest.iter().any(|g| g.len() >= 3 && all_digits(g));
    if !(1..=4).contains(&prefix.len())
        || !letters(prefix)
        || rest.is_empty()
        || rest.iter().any(|g| g.is_empty() || !g.chars().all(|c| c.is_ascii_alphanumeric()))
        || !rest.iter().any(|g| all_digits(g))
        || !(long_digits || rest.len() >= 2)
    {
        return None;
    }
    let spell = |g: &str| g.chars().map(String::from).collect::<Vec<_>>().join(" ");
    let groups: Vec<String> = std::iter::once(prefix).chain(rest).map(spell).collect();
    Some(format!("{}{end}", groups.join(", ")))
}

/// Street, place and kitchen abbreviations: "bd Gambetta", "av. Foch", "8 imp. de l'Église",
/// "Mt Everest", "fg. Saint-Denis", "2 c. à c.", "av. J.-C.".
fn abbreviation(prev: Option<&str>, words: &[&str]) -> Option<(String, usize)> {
    let next = words.get(1).copied();
    let capital = next.is_some_and(|w| w.starts_with(char::is_uppercase));
    let after_number = prev.is_some_and(|p| p.ends_with(|c: char| c.is_ascii_digit()));
    match (words[0], next) {
        ("av.", Some(jc)) if split_suffix(jc).0 == "J.-C" || jc.starts_with("J.-C.") => {
            let end = jc.strip_prefix("J.-C.").unwrap_or("");
            Some((format!("avant Jésus-Christ{end}"), 2))
        }
        ("bd" | "bd.", _) if capital => Some(("boulevard".into(), 1)),
        ("av.", _) if capital => Some(("avenue".into(), 1)),
        ("fg.", _) if capital => Some(("faubourg".into(), 1)),
        ("Mt", _) if capital && !after_number => Some(("mont".into(), 1)),
        ("imp.", Some(n)) if capital || ["de", "du", "des"].contains(&n) || n.starts_with("d'") => {
            Some(("impasse".into(), 1))
        }
        ("c.", Some("à")) => {
            let (kind, end) = split_suffix(words.get(2)?);
            let what = match kind {
                "c" => "café",
                "s" => "soupe",
                _ => return None,
            };
            let one = prev.is_none_or(|p| matches!(p, "1" | "une" | "Une"));
            let spoon = if one { "cuillère" } else { "cuillères" };
            Some((format!("{spoon} à {what}{}", end.strip_prefix('.').unwrap_or(end)), 3))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Option<String> {
        let words: Vec<&str> = text.split(' ').collect();
        let i = words.len() - words.iter().rev().position(|w| w.starts_with('#'))? - 1;
        let target: Vec<&str> =
            std::iter::once(&words[i][1..]).chain(words[i + 1..].iter().copied()).collect();
        span(&words[..i], &target, Rules::DEFAULT).map(|(r, _)| r)
    }

    #[test]
    fn french_spans() {
        let cases = [
            ("vendue #3,5 M€.", Some("3 virgule 5 millions d'euros.")),
            ("vaut #1,5 M€", Some("1 virgule 5 million d'euros")),
            ("levé #12 Md€", Some("12 milliards d'euros")),
            ("gagne #85 k€", Some("85 mille euros")),
            ("la période du #01/07", Some("premier juillet")),
            ("né le #03/02/2026.", Some("3 février 2026.")),
            ("Expédié, #09/10.", Some("9 octobre.")),
            ("prenez #1/2", None),
            ("le #31/13", None),
            ("Les vols #1-3", Some("1 à 3")),
            ("se déroule du #3-17", Some("3 au 17")),
            ("entre #2-4", Some("2 et 4")),
            ("L'équipe a gagné #3-2", None),
            ("le #5-5", None),
            ("les #12-18", None),
            ("classes de #5e-3e", Some("cinquième à troisième")),
            ("au #XVe siècle", Some("quinzième")),
            ("la #Ve République", Some("cinquième")),
            ("Malcolm #X", None),
            ("François #Ier,", Some("premier,")),
            ("#Louis XIV", None),
            ("Louis #XIV", Some("14")),
            ("Jean-Paul #II.", Some("2.")),
            ("Model #X", None),
            ("L'échelle est de #1:25000.", Some("un sur 25000.")),
            ("il est #1:30", None),
            ("La version #10.0.19045", Some("10 point 0 point 19045")),
            ("Node #20.11", Some("20 point 11")),
            ("le #21.2.1998", None),
            ("facture #INV-2026-144.", Some("I N V, 2 0 2 6, 1 4 4.")),
            ("lot #L-2208-K7", Some("L, 2 2 0 8, K 7")),
            ("le #COVID-19", None),
            ("un #F-16", None),
            ("le #Wi-Fi", None),
            ("se trouve #bd Gambetta", Some("boulevard")),
            ("une #bd géniale", None),
            ("se trouve #av. Foch", Some("avenue")),
            ("au 8 #imp. de", Some("impasse")),
            ("le #Mt Everest", Some("mont")),
            ("50 #Mt de", None),
            ("Mettez 2 #c. à c. de", Some("cuillères à café")),
            ("1 #c. à s.", Some("cuillère à soupe")),
            ("5 000 ans #av. J.-C. !", Some("avant Jésus-Christ")),
        ];
        for (text, expected) in cases {
            assert_eq!(read(text).as_deref(), expected, "{text:?}");
        }
    }
}
