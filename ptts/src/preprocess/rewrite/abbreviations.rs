use super::split_suffix;
use crate::preprocess::Lang;

/// The days of the week in [`EN`].
const DAYS: &[(&str, &str)] = &[
    ("Mon.", "Monday"),
    ("Tue.", "Tuesday"),
    ("Wed.", "Wednesday"),
    ("Thu.", "Thursday"),
    ("Fri.", "Friday"),
    ("Sat.", "Saturday"),
    ("Sun.", "Sunday"),
];

const EN: &[(&str, &str)] = &[
    ("Lt", "Lieutenant"),
    ("Lt.", "Lieutenant"),
    ("Col.", "Colonel"),
    ("Sgt.", "Sergeant"),
    ("Sgt", "Sergeant"),
    ("Capt.", "Captain"),
    ("Cpl.", "Corporal"),
    ("Gen.", "General"),
    ("Adm.", "Admiral"),
    ("Sen.", "Senator"),
    ("Sens.", "Senators"),
    ("Rep.", "Representative"),
    ("Reps.", "Representatives"),
    ("Gov.", "Governor"),
    ("Pres.", "President"),
    ("Det.", "Detective"),
    ("Insp.", "Inspector"),
    ("Supt.", "Superintendent"),
    ("Ft.", "Fort"),
    ("Mt.", "Mount"),
    ("Jan.", "January"),
    ("Feb.", "February"),
    ("Mar.", "March"),
    ("Apr.", "April"),
    ("Jun.", "June"),
    ("Jul.", "July"),
    ("Aug.", "August"),
    ("Sep.", "September"),
    ("Sept.", "September"),
    ("Oct.", "October"),
    ("Nov.", "November"),
    ("Dec.", "December"),
    ("Mon.", "Monday"),
    ("Tue.", "Tuesday"),
    ("Tues.", "Tuesday"),
    ("Wed.", "Wednesday"),
    ("Thu.", "Thursday"),
    ("Thur.", "Thursday"),
    ("Thurs.", "Thursday"),
    ("Fri.", "Friday"),
    ("Sat.", "Saturday"),
    ("Sun.", "Sunday"),
    ("vol.", "volume"),
    ("Vol.", "Volume"),
    ("ed.", "edition"),
    ("approx.", "approximately"),
    ("Approx.", "Approximately"),
    ("dept.", "department"),
    ("Dept.", "Department"),
    ("vs.", "versus"),
    ("Est.", "Estimated"),
    ("w/", "with"),
    ("W/", "With"),
    ("w/o", "without"),
    ("W/o", "Without"),
];

/// French abbreviations: "vs." is "contre", which the model otherwise reads as letters or a word
/// ("vers").
const FR: &[(&str, &str)] = &[("vs.", "contre"), ("vs", "contre")];

/// Swedish abbreviations as Svenska Akademiens ordlista gives them, each with whether it can end
/// a list and so a sentence, which keeps its point: "osv." is as often the end of a sentence as
/// not, "t.ex." never is.
const SV: &[(&str, &str, bool)] = &[
    ("t.ex.", "till exempel", false),
    ("bl.a.", "bland annat", false),
    ("f.Kr.", "före Kristus", false),
    ("e.Kr.", "efter Kristus", false),
    ("f.v.t.", "före vår tideräkning", false),
    ("e.v.t.", "efter vår tideräkning", false),
    ("d.v.s.", "det vill säga", false),
    ("dvs.", "det vill säga", false),
    ("fr.o.m.", "från och med", false),
    ("t.o.m.", "till och med", false),
    ("p.g.a.", "på grund av", false),
    ("pga.", "på grund av", false),
    ("f.d.", "före detta", false),
    ("ca.", "cirka", false),
    ("ca", "cirka", false),
    ("kl.", "klockan", false),
    ("jfr", "jämför", false),
    ("jfr.", "jämför", false),
    ("resp.", "respektive", false),
    ("m.m.", "med mera", true),
    ("m.fl.", "med flera", true),
    ("o.s.v.", "och så vidare", true),
    ("osv.", "och så vidare", true),
    ("etc.", "etcetera", true),
];

/// Norwegian Bokmål abbreviations as Bokmålsordboka gives them, as [`SV`].
const NO: &[(&str, &str, bool)] = &[
    ("f.eks.", "for eksempel", false),
    ("bl.a.", "blant annet", false),
    ("d.v.s.", "det vil si", false),
    ("dvs.", "det vil si", false),
    ("ca.", "cirka", false),
    ("ca", "cirka", false),
    ("f.Kr.", "før Kristus", false),
    ("e.Kr.", "etter Kristus", false),
    ("kl.", "klokka", false),
    ("p.g.a.", "på grunn av", false),
    ("pga.", "på grunn av", false),
    ("evt.", "eventuelt", false),
    ("inkl.", "inkludert", false),
    ("ifm.", "i forbindelse med", false),
    ("mht.", "med hensyn til", false),
    ("iflg.", "ifølge", false),
    ("jf.", "jamfør", false),
    ("mill.", "millioner", false),
    ("mrd.", "milliarder", false),
    ("jr.", "junior", false),
    ("f.o.m.", "fra og med", false),
    ("t.o.m.", "til og med", false),
    ("o.s.v.", "og så videre", true),
    ("osv.", "og så videre", true),
    ("o.l.", "og lignende", true),
    ("m.m.", "med mer", true),
    ("mv.", "med videre", true),
    ("etc.", "etcetera", true),
];

/// The Swedish or Norwegian reading of `word`, a dotted abbreviation with any punctuation after
/// it, capitalized as the abbreviation is: "T.ex.," becomes "Till exempel,".
pub(super) fn nordic(word: &str, lang: Lang) -> Option<String> {
    let table = match lang {
        Lang::Sv => SV,
        Lang::No => NO,
        _ => return None,
    };
    let lower: String = {
        let mut c = word.chars();
        c.next().map(|f| f.to_lowercase().chain(c).collect()).unwrap_or_default()
    };
    // The character pass leaves one mark of ".," and the like, so the closing point may be gone.
    let tail = |rest: &str, closed: bool| {
        rest.chars().all(|c| ",;:!?)".contains(c)) && (closed || !rest.is_empty())
    };
    let (short, long, ends, rest) = table.iter().find_map(|&(short, long, ends)| {
        let rest = match lower.strip_prefix(short) {
            Some(rest) if tail(rest, true) => rest,
            _ => lower.strip_prefix(short.strip_suffix('.')?).filter(|rest| tail(rest, false))?,
        };
        Some((short, long, ends, rest))
    })?;
    let capital = word.starts_with(char::is_uppercase) && !short.starts_with(char::is_uppercase);
    let long = if capital {
        let mut c = long.chars();
        c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
    } else {
        long.to_string()
    };
    let point = if ends && short.ends_with('.') && rest.is_empty() { "." } else { "" };
    Some(format!("{long}{point}{rest}"))
}

/// Swedish "s.k.", "so-called", which agrees with the word it describes, as the article before
/// it shows: "ett s.k. utmarksområde" is "så kallat", "en s.k. expert" "så kallad", and "de s.k.
/// experterna" "så kallade".
pub(super) fn so_called(prev: Option<&str>, word: &str, lang: Lang) -> Option<String> {
    if lang != Lang::Sv {
        return None;
    }
    let rest = word.strip_prefix("s.k.").or_else(|| word.strip_prefix("S.k."))?;
    if !rest.chars().all(|c| ",;:!?)".contains(c)) {
        return None;
    }
    let form = match prev.map(str::to_lowercase).as_deref() {
        Some("ett") => "kallat",
        Some("en") => "kallad",
        _ => "kallade",
    };
    let so = if word.starts_with('S') { "Så" } else { "så" };
    Some(format!("{so} {form}{rest}"))
}

pub(super) fn abbreviations(word: &str, lang: Lang) -> Option<String> {
    if matches!(lang, Lang::Sv | Lang::No) {
        return nordic(word, lang);
    }
    if lang == Lang::Fr {
        let (body, suffix) = split_suffix(word);
        let (abbreviation, suffix) = match suffix.strip_prefix('.') {
            Some(rest) => (&word[..body.len() + 1], rest),
            None => (body, suffix),
        };
        let (_, expansion) = FR.iter().find(|(short, _)| *short == abbreviation)?;
        return Some(format!("{expansion}{suffix}"));
    }
    if lang != Lang::En {
        return None;
    }
    let (body, suffix) = split_suffix(word);
    // A range of days, "Mon.-Fri.", read "Monday to Friday".
    if let Some((from, to)) = body.split_once('-') {
        let day = |s: &str| {
            let s = s.strip_suffix('.').unwrap_or(s);
            DAYS.iter().find(|(short, _)| short.strip_suffix('.') == Some(s)).map(|(_, day)| *day)
        };
        let suffix = suffix.strip_prefix('.').unwrap_or(suffix);
        return Some(format!("{} to {}{suffix}", day(from)?, day(to)?));
    }
    let (abbreviation, suffix) = match suffix.strip_prefix('.') {
        Some(rest) => (&word[..body.len() + 1], rest),
        None => (body, suffix),
    };
    let (_, expansion) = EN.iter().find(|(short, _)| *short == abbreviation)?;
    Some(format!("{expansion}{suffix}"))
}

/// English abbreviations read by the words around them: "fl. oz." is "fluid ounces", "fl." after
/// a floor's number "floor", "Est." before a year "Established", and "St." after a name and not
/// before one "Street" ("Main St.", but "St. Louis"). A Roman numeral after "Chapter", "Part",
/// "War" and the like is read as a number, "Chapter IV" as "Chapter 4".
pub(super) fn english(prev: Option<&str>, words: &[&str]) -> Option<(String, usize)> {
    let first = *words.first()?;
    let next = words.get(1).map(|w| split_suffix(w));
    let capitalized = |w: &str| w.chars().next().is_some_and(|c| c.is_ascii_uppercase());
    if let Some(prev) = prev
        && ROMAN_AFTER.contains(&split_suffix(prev).0)
        && let (body, end) = split_suffix(first)
        && let Some(n) = roman(body)
    {
        return Some((format!("{n}{end}"), 1));
    }
    match split_suffix(first) {
        ("St", end)
            if end.starts_with('.')
                && prev.is_some_and(capitalized)
                && next.is_none_or(|(body, _)| !capitalized(body)) =>
        {
            let end = if next.is_some() { &end[1..] } else { end };
            Some((format!("Street{end}"), 1))
        }
        ("fl", ".") if next.is_some_and(|(body, _)| body == "oz") => {
            let end = next?.1;
            Some((format!("fluid ounces{}", end.strip_prefix('.').unwrap_or(end)), 2))
        }
        ("fl", end) if prev.is_some_and(floor_number) => {
            Some((format!("floor{}", end.strip_prefix('.').unwrap_or(end)), 1))
        }
        ("Est", ".")
            if next.is_some_and(|(b, _)| b.len() == 4 && b.bytes().all(|c| c.is_ascii_digit())) =>
        {
            Some(("Established".into(), 1))
        }
        _ => None,
    }
}

/// The words a Roman numeral is a number after, capitalized as in a title: "Chapter IV", "World
/// War II". A lower case "chapter I" may be the pronoun.
const ROMAN_AFTER: &[&str] = &[
    "Chapter", "Part", "Volume", "Vol.", "Book", "Act", "Article", "Phase", "Episode", "Season",
    "War", "Section", "Appendix", "Stage", "Round", "Level", "Tier",
];

/// The value of a Roman numeral up to 89 written the usual way, "IV", "XIV"; a single letter only
/// for "I", "V" and "X".
pub(super) fn roman(s: &str) -> Option<u32> {
    let value = |c| match c {
        'I' => Some(1),
        'V' => Some(5),
        'X' => Some(10),
        'L' => Some(50),
        _ => None,
    };
    let values = s.chars().map(value).collect::<Option<Vec<u32>>>()?;
    let n = values.iter().enumerate().fold(0, |n, (i, &v)| match values.get(i + 1) {
        Some(&w) if w > v => n - v as i32,
        _ => n + v as i32,
    });
    let n = u32::try_from(n).ok().filter(|n| (1..90).contains(n))?;
    let tens = ["", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX"][n as usize / 10];
    let ones = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"][n as usize % 10];
    (format!("{tens}{ones}") == s && s != "L").then_some(n)
}

/// Whether `word` names a floor: "3rd", "ground", "top".
fn floor_number(word: &str) -> bool {
    let word = word.to_lowercase();
    let ordinal = ["st", "nd", "rd", "th"].iter().any(|s| {
        word.strip_suffix(s).is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
    });
    ordinal || matches!(word.as_str(), "ground" | "top" | "first" | "second" | "third" | "fourth")
}

pub(super) fn ranks(words: &[&str], lang: Lang) -> Option<(String, usize)> {
    let [first, second, ..] = words else { return None };
    let (rank, suffix) = split_suffix(second);
    match (lang, *first, rank) {
        (Lang::En, "Lt", "Col") => Some((format!("Lieutenant Colonel{suffix}"), 2)),
        // Italian has no "St." of its own: before a name it is the English or French "Saint",
        // "St. Louis", "St. Moritz".
        (Lang::It, "St.", _) if rank.starts_with(char::is_uppercase) => Some(("Saint".into(), 1)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abbreviations_are_expanded() {
        let cases = [
            ("Lt.", Some("Lieutenant")),
            ("Sgt.", Some("Sergeant")),
            ("Dec.", Some("December")),
            ("Dec.,", Some("December,")),
            ("Thu.", Some("Thursday")),
            ("ed.", Some("edition")),
            ("w/o", Some("without")),
            ("Mon.-Fri,", Some("Monday to Friday,")),
            ("Mon-Fri.", Some("Monday to Friday")),
            ("Mon.-Fri.", Some("Monday to Friday")),
            ("Mon-Foo", None),
            ("fl.", None),
            ("Est.", Some("Estimated")),
            ("Col", None),
            ("dec.", None),
            ("Sun", None),
            ("Dr.", None),
        ];
        for (input, expected) in cases {
            assert_eq!(abbreviations(input, Lang::En).as_deref(), expected, "{input:?}");
        }
        assert_eq!(abbreviations("Lt.", Lang::Fr), None);
        assert_eq!(abbreviations("vs.", Lang::Fr).as_deref(), Some("contre"));
        assert_eq!(abbreviations("vs", Lang::Fr).as_deref(), Some("contre"));
        assert_eq!(abbreviations("vs.,", Lang::Fr).as_deref(), Some("contre,"));
        assert_eq!(abbreviations("VS", Lang::Fr), None);
        assert_eq!(abbreviations("vs.", Lang::De), None);
        let nordic_cases = [
            (Lang::Sv, "t.ex.", Some("till exempel")),
            (Lang::Sv, "T.ex.,", Some("Till exempel,")),
            (Lang::Sv, "f.Kr.", Some("före Kristus")),
            (Lang::Sv, "s.k.", None),
            (Lang::Sv, "osv.", Some("och så vidare.")),
            (Lang::Sv, "osv.,", Some("och så vidare,")),
            (Lang::No, "f.eks.", Some("for eksempel")),
            (Lang::No, "bl.a.", Some("blant annet")),
            (Lang::No, "o.l.", Some("og lignende.")),
            (Lang::No, "t.ex.", None),
            (Lang::No, "f.Kr,", Some("før Kristus,")),
            (Lang::Sv, "tex", None),
            (Lang::Fi, "t.ex.", None),
        ];
        for (lang, input, expected) in nordic_cases {
            assert_eq!(abbreviations(input, lang).as_deref(), expected, "{input:?}");
        }
        assert_eq!(so_called(Some("ett"), "s.k.", Lang::Sv).as_deref(), Some("så kallat"));
        assert_eq!(so_called(Some("en"), "s.k.", Lang::Sv).as_deref(), Some("så kallad"));
        assert_eq!(so_called(Some("de"), "s.k.,", Lang::Sv).as_deref(), Some("så kallade,"));
        assert_eq!(so_called(Some("ett"), "s.k.", Lang::No), None);
        let en = english;
        assert_eq!(en(Some("8"), &["fl.", "oz."]), Some(("fluid ounces".into(), 2)));
        assert_eq!(en(Some("3rd"), &["fl."]), Some(("floor".into(), 1)));
        assert_eq!(en(Some("ground"), &["fl.,", "then"]), Some(("floor,".into(), 1)));
        assert_eq!(en(Some("the"), &["fl."]), None);
        assert_eq!(en(None, &["Est.", "1998."]), Some(("Established".into(), 1)));
        assert_eq!(en(Some("Main"), &["St."]), Some(("Street.".into(), 1)));
        assert_eq!(en(Some("Main"), &["St.", "now"]), Some(("Street".into(), 1)));
        assert_eq!(en(Some("Main"), &["St.,", "now"]), Some(("Street,".into(), 1)));
        assert_eq!(en(Some("Visit"), &["St.", "Louis"]), None);
        assert_eq!(en(Some("on"), &["St."]), None);
        assert_eq!(en(Some("Chapter"), &["IV"]), Some(("4".into(), 1)));
        assert_eq!(en(Some("War"), &["II."]), Some(("2.".into(), 1)));
        assert_eq!(en(Some("War"), &["I"]), Some(("1".into(), 1)));
        assert_eq!(en(Some("Part"), &["XIV"]), Some(("14".into(), 1)));
        assert_eq!(en(Some("chapter"), &["I"]), None);
        assert_eq!(en(Some("Chapter"), &["IIII"]), None);
        assert_eq!(en(Some("Chapter"), &["L"]), None);
        assert_eq!(en(Some("Chapter"), &["Seven"]), None);
        assert_eq!(en(None, &["Est.", "arrival"]), None);
        assert_eq!(ranks(&["Lt", "Col", "Vann"], Lang::En), Some(("Lieutenant Colonel".into(), 2)));
        assert_eq!(ranks(&["Lt", "Vann"], Lang::En), None);
    }
}
