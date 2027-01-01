//! Optional deterministic Russian Inverse Text Normalization (ITN).
//!
//! Converts spoken Russian cardinal/ordinal numbers, dates, years, decimals/versions,
//! and percentages into compact numeric form while preserving punctuation, Latin tokens,
//! URLs, filenames, already-numeric text, and common Russian idioms.

/// ITN mode selected by `--itn` / `TINYASR_ITN` or per-request `itn` parameter.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ItnMode {
    #[default]
    Off,
    Ru,
}

impl ItnMode {
    pub fn parse(raw: &str) -> Result<ItnMode, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Ok(ItnMode::Off),
            "ru" => Ok(ItnMode::Ru),
            other => Err(format!("itn: expected off or ru, got {other}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ItnMode::Off => "off",
            ItnMode::Ru => "ru",
        }
    }
}

/// Applies ITN according to `mode`. When `ItnMode::Off`, returns `text` untouched.
pub fn apply(text: &str, mode: ItnMode) -> String {
    match mode {
        ItnMode::Off => text.to_string(),
        ItnMode::Ru => normalize_ru(text),
    }
}

#[derive(Clone, Debug)]
struct Token<'a> {
    lead: &'a str,
    core: &'a str,
    trail: &'a str,
    lower: String, // lowercased with ё -> е
    ws_after: &'a str,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NumKind {
    Zero,
    Unit(u64),       // 1..=9
    Teen(u64),       // 10..=19
    Ten(u64),        // 20..=90
    Hundred(u64),    // 100..=900
    Scale(u64, bool), // (1000 | 1_000_000 | 1_000_000_000, is_singular_nom_acc)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Ordinal {
    value: u64,
    kind: OrdKind,
    suffix: &'static str,
    is_nom_masc: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OrdKind {
    Unit,    // 1..=9
    Teen,    // 10..=19
    Ten,     // 20..=90
    Hundred, // 100..=900
    Full,    // 2000 (двухтысячный)
}

#[derive(Clone, Debug)]
struct ParsedNum {
    value: u64,
    end: usize, // exclusive token index
    word_count: usize,
    ordinal: Option<Ordinal>,
    /// True if the parsed number consisted solely of a single `0` or `1` cardinal word.
    single_zero: bool,
    single_one: bool,
    /// True if the parsed number started with a bare multiplier (e.g. `тысяча`).
    bare_scale: bool,
}

/// Normalizes spoken Russian numbers in `text` while preserving non-numeric prose and formatting.
pub fn normalize_ru(text: &str) -> String {
    // A number phrase cannot span a line or paragraph boundary.
    text.split_inclusive('\n').map(normalize_line).collect()
}

fn normalize_line(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let (prefix_ws, tokens) = tokenize(text);
    if tokens.is_empty() {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    out.push_str(prefix_ws);

    let mut i = 0;
    while i < tokens.len() {
        if let Some((replacement, next_i)) = try_replace_at(&tokens, i) {
            out.push_str(&replacement);
            out.push_str(tokens[next_i - 1].ws_after);
            i = next_i;
        } else {
            let t = &tokens[i];
            out.push_str(t.lead);
            out.push_str(t.core);
            out.push_str(t.trail);
            out.push_str(t.ws_after);
            i += 1;
        }
    }
    out
}

fn tokenize(text: &str) -> (&str, Vec<Token<'_>>) {
    let mut tokens = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() && text[pos..].chars().next().is_some_and(char::is_whitespace) {
        pos += text[pos..].chars().next().unwrap().len_utf8();
    }
    let prefix_ws = &text[..pos];

    while pos < text.len() {
        let start = pos;
        while pos < text.len() && !text[pos..].chars().next().is_some_and(char::is_whitespace) {
            pos += text[pos..].chars().next().unwrap().len_utf8();
        }
        let raw = &text[start..pos];
        let ws_start = pos;
        while pos < text.len() && text[pos..].chars().next().is_some_and(char::is_whitespace) {
            pos += text[pos..].chars().next().unwrap().len_utf8();
        }
        let ws_after = &text[ws_start..pos];
        let (lead, core, trail) = split_punct(raw);
        let lower = normalize_word(core);
        tokens.push(Token { lead, core, trail, lower, ws_after });
    }
    (prefix_ws, tokens)
}

fn split_punct(raw: &str) -> (&str, &str, &str) {
    let mut lead_end = 0;
    for (idx, c) in raw.char_indices() {
        if c.is_alphanumeric() {
            lead_end = idx;
            break;
        }
        lead_end = idx + c.len_utf8();
    }
    if lead_end == raw.len() {
        return (raw, "", "");
    }
    let mut trail_start = raw.len();
    for (idx, c) in raw.char_indices().rev() {
        if c.is_alphanumeric() {
            trail_start = idx + c.len_utf8();
            break;
        }
        trail_start = idx;
    }
    (&raw[..lead_end], &raw[lead_end..trail_start], &raw[trail_start..])
}

fn normalize_word(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        for lc in c.to_lowercase() {
            out.push(if lc == 'ё' { 'е' } else { lc });
        }
    }
    out
}

fn is_pure_cyrillic(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| ('а'..='я').contains(&c) || ('А'..='Я').contains(&c) || c == 'ё' || c == 'Ё')
}

fn try_replace_at(tokens: &[Token<'_>], i: usize) -> Option<(String, usize)> {
    // Never start inside non-Cyrillic tokens (protects Latin, digits, URLs, filenames, hyphenated words like во-первых).
    if !is_pure_cyrillic(tokens[i].core) {
        return None;
    }

    let num = parse_number(tokens, i)?;
    let prev = (i > 0 && tokens[i - 1].trail.is_empty()).then(|| tokens[i - 1].lower.as_str());
    let next = (num.end < tokens.len() && tokens[num.end - 1].trail.is_empty()).then(|| tokens[num.end].lower.as_str());

    // Guard negative-polarity idioms: "ни одного", "ни один", "ни два".
    if prev == Some("ни") && num.word_count == 1 && num.value <= 2 {
        return None;
    }

    // 1. Decimal / version notation: "<cardinal> точка <cardinal> [точка <cardinal>]..."
    //    or "<cardinal> целых <cardinal> десятых|сотых|тысячных"
    if num.ordinal.is_none() && tokens[num.end - 1].trail.is_empty() {
        if let Some((dec, end)) = try_decimal_dot(tokens, i, &num) {
            return Some(finish_with_percent(tokens, i, dec, end));
        }
        if let Some((dec, end)) = try_decimal_fraction(tokens, i, &num) {
            return Some(finish_with_percent(tokens, i, dec, end));
        }
    }

    // 2. Ordinals
    if let Some(ord) = num.ordinal {
        // Date before a Russian month name: "тридцать первого декабря" -> "31 декабря", "первого января" -> "1 января".
        if (1..=31).contains(&num.value) && next.is_some_and(is_month_genitive) {
            let s = format!("{}{}{}", tokens[i].lead, num.value, tokens[num.end - 1].trail);
            return Some((s, num.end));
        }

        // Guard standalone small ordinals 1..=10 ("первым делом", "в первую очередь", "второй раз").
        if num.word_count == 1 && num.value <= 10 {
            let allow = next.is_some_and(|w| matches!(w, "числа" | "число" | "числу" | "числом" | "числе"))
                || prev.is_some_and(is_numeric_cue);
            if !allow {
                return None;
            }
        }

        // Guard standalone "тысячный" / "сотый" metaphors unless preceded by a cue.
        if num.word_count == 1 && matches!(num.value, 100 | 1000) && !prev.is_some_and(is_numeric_cue) {
            return None;
        }

        // Year in nominative masculine singular: "две тысячи двадцать шестой" -> "2026".
        let formatted = if (1900..=2100).contains(&num.value) && ord.is_nom_masc {
            format!("{}", num.value)
        } else {
            format!("{}{}", num.value, ord.suffix)
        };
        let s = format!("{}{}{}", tokens[i].lead, formatted, tokens[num.end - 1].trail);
        return Some((s, num.end));
    }

    // 3. Cardinals
    let has_percent = tokens[num.end - 1].trail.is_empty()
        && num.end < tokens.len()
        && tokens[num.end].lead.is_empty()
        && is_percent(&tokens[num.end].lower);
    let has_unit = next.is_some_and(is_unit_word);
    let has_cue = prev.is_some_and(is_numeric_cue);

    // Guard standalone 0 ("начать с нуля", "на нуле"): convert only with percent, unit, or cue.
    if num.single_zero && !(has_percent || has_unit || has_cue) {
        return None;
    }

    // Guard standalone 1 ("один из нас", "в одном файле", "одна проблема"): convert only with percent, unit, or cue.
    if num.single_one && !(has_percent || has_unit || has_cue) {
        return None;
    }

    // Guard bare multiplier ("тысяча" alone without trailing digits): require unit, percent, or cue.
    if num.bare_scale && num.word_count == 1 && !(has_percent || has_unit || has_cue) {
        return None;
    }

    Some(finish_with_percent(tokens, i, num.value.to_string(), num.end))
}

fn finish_with_percent(tokens: &[Token<'_>], start: usize, formatted: String, end: usize) -> (String, usize) {
    if tokens[end - 1].trail.is_empty()
        && end < tokens.len()
        && tokens[end].lead.is_empty()
        && is_pure_cyrillic(tokens[end].core)
        && is_percent(&tokens[end].lower)
    {
        let s = format!("{}{}%{}", tokens[start].lead, formatted, tokens[end].trail);
        return (s, end + 1);
    }
    let s = format!("{}{}{}", tokens[start].lead, formatted, tokens[end - 1].trail);
    (s, end)
}

/// Parses `<num> точка <num> [точка <num>]...` (e.g. "три точка двенадцать" -> "3.12",
/// "ноль точка ноль пять" -> "0.05", "три точка двенадцать точка один" -> "3.12.1").
fn try_decimal_dot(tokens: &[Token<'_>], _start: usize, first: &ParsedNum) -> Option<(String, usize)> {
    if first.value > 9999 {
        return None;
    }
    let mut cur = first.end;
    let mut parts = vec![first.value.to_string()];

    while cur + 1 < tokens.len() {
        if !tokens[cur - 1].trail.is_empty() {
            break;
        }
        let dot = &tokens[cur];
        if !dot.lead.is_empty() || !dot.trail.is_empty() || !is_pure_cyrillic(dot.core) {
            break;
        }
        if !matches!(dot.lower.as_str(), "точка" | "запятая") {
            break;
        }
        let mut p = cur + 1;
        if !tokens[p].lead.is_empty() || !is_pure_cyrillic(tokens[p].core) {
            break;
        }
        // Preserve leading zeros after the decimal separator, e.g. "ноль точка ноль пять" -> "0.05".
        let mut zeros = String::new();
        while p < tokens.len()
            && tokens[p].lead.is_empty()
            && is_pure_cyrillic(tokens[p].core)
            && matches!(lookup_cardinal(&tokens[p].lower), Some(NumKind::Zero))
        {
            if p + 1 < tokens.len()
                && tokens[p].trail.is_empty()
                && tokens[p + 1].lead.is_empty()
                && is_pure_cyrillic(tokens[p + 1].core)
                && parse_number(tokens, p + 1).is_some_and(|n| n.ordinal.is_none() && n.value <= 9999)
            {
                zeros.push('0');
                p += 1;
            } else {
                break;
            }
        }
        let Some(seg) = parse_number(tokens, p) else {
            break;
        };
        if seg.ordinal.is_some() || seg.value > 9999 {
            break;
        }
        parts.push(format!("{zeros}{}", seg.value));
        cur = seg.end;
        // "запятая" only connects two parts (decimal fraction), not a 3-part version string.
        if dot.lower == "запятая" {
            break;
        }
    }

    if parts.len() >= 2 {
        Some((parts.join("."), cur))
    } else {
        None
    }
}

/// Parses `<int> целых|целая <frac> десятых|сотых|тысячных` (e.g. "три целых пять десятых" -> "3.5").
fn try_decimal_fraction(tokens: &[Token<'_>], _start: usize, first: &ParsedNum) -> Option<(String, usize)> {
    let idx = first.end;
    if idx + 2 >= tokens.len() {
        return None;
    }
    let whole_word = &tokens[idx];
    if !whole_word.lead.is_empty() || !whole_word.trail.is_empty() || !is_pure_cyrillic(whole_word.core) {
        return None;
    }
    if !matches!(whole_word.lower.as_str(), "целых" | "целая" | "целое" | "целой") {
        return None;
    }
    let frac_start = idx + 1;
    if !tokens[frac_start].lead.is_empty() || !is_pure_cyrillic(tokens[frac_start].core) {
        return None;
    }
    let frac = parse_number(tokens, frac_start)?;
    if frac.ordinal.is_some() || !tokens[frac.end - 1].trail.is_empty() || frac.end >= tokens.len() {
        return None;
    }
    let denom = &tokens[frac.end];
    if !denom.lead.is_empty() || !is_pure_cyrillic(denom.core) {
        return None;
    }
    let width = match denom.lower.as_str() {
        "десятая" | "десятых" | "десятой" if frac.value < 10 => 1,
        "сотая" | "сотых" | "сотой" if frac.value < 100 => 2,
        "тысячная" | "тысячных" | "тысячной" if frac.value < 1000 => 3,
        _ => return None,
    };
    Some((format!("{}.{:0width$}", first.value, frac.value), frac.end + 1))
}

/// Parses one strictly structured Russian cardinal or ordinal number starting at `start`.
fn parse_number(tokens: &[Token<'_>], start: usize) -> Option<ParsedNum> {
    let first = &tokens[start];
    if !is_pure_cyrillic(first.core) {
        return None;
    }

    // Standalone zero: never combines with following words inside a single integer.
    if matches!(lookup_cardinal(&first.lower), Some(NumKind::Zero)) {
        return Some(ParsedNum {
            value: 0,
            end: start + 1,
            word_count: 1,
            ordinal: None,
            single_zero: true,
            single_one: false,
            bare_scale: false,
        });
    }

    let mut pos = start;
    let mut total: u64 = 0;
    let mut max_scale: u64 = u64::MAX; // strict descending scale order: 1e9 > 1e6 > 1e3 > 1
    let mut bare_scale = false;
    let mut ordinal: Option<Ordinal> = None;

    // Group state (< 1000): optional hundred, then (teen | ten + optional unit | unit).
    let mut group: u64 = 0;
    let mut has_hundred = false;
    let mut has_ten = false;
    let mut has_unit_or_teen = false;
    let mut group_has_any = false;

    while pos < tokens.len() {
        if pos > start {
            // Cannot cross punctuation boundaries inside a single number.
            if !tokens[pos - 1].trail.is_empty() || !tokens[pos].lead.is_empty() {
                break;
            }
            if !is_pure_cyrillic(tokens[pos].core) {
                break;
            }
        }

        let w = tokens[pos].lower.as_str();

        // Check cardinal first.
        if let Some(kind) = lookup_cardinal(w) {
            match kind {
                NumKind::Zero => break,
                NumKind::Hundred(v) => {
                    if has_hundred || has_ten || has_unit_or_teen {
                        break;
                    }
                    group += v;
                    has_hundred = true;
                    group_has_any = true;
                    pos += 1;
                }
                NumKind::Ten(v) => {
                    if has_ten || has_unit_or_teen {
                        break;
                    }
                    group += v;
                    has_ten = true;
                    group_has_any = true;
                    pos += 1;
                }
                NumKind::Teen(v) => {
                    if has_ten || has_unit_or_teen {
                        break;
                    }
                    group += v;
                    has_unit_or_teen = true;
                    group_has_any = true;
                    pos += 1;
                }
                NumKind::Unit(v) => {
                    if has_unit_or_teen {
                        break;
                    }
                    group += v;
                    has_unit_or_teen = true;
                    group_has_any = true;
                    pos += 1;
                }
                NumKind::Scale(scale, is_singular_nom_acc) => {
                    if scale >= max_scale {
                        break;
                    }
                    if !group_has_any {
                        // A bare multiplier ("тысяча двадцать четыре") is only valid in singular nom/acc,
                        // never bare plural ("тысячи людей", "миллионы пользователей").
                        if !is_singular_nom_acc {
                            break;
                        }
                        if pos == start {
                            bare_scale = true;
                        }
                        total += scale;
                    } else {
                        total += group * scale;
                    }
                    max_scale = scale;
                    group = 0;
                    has_hundred = false;
                    has_ten = false;
                    has_unit_or_teen = false;
                    group_has_any = false;
                    pos += 1;
                }
            }
            continue;
        }

        // Otherwise check ordinal (always terminates the number!).
        if let Some(ord) = lookup_ordinal(w) {
            let valid = match ord.kind {
                OrdKind::Full => pos == start,
                OrdKind::Hundred => !has_hundred && !has_ten && !has_unit_or_teen,
                OrdKind::Ten => !has_ten && !has_unit_or_teen,
                OrdKind::Teen => !has_ten && !has_unit_or_teen,
                OrdKind::Unit => !has_unit_or_teen,
            };
            if valid {
                group += ord.value;
                ordinal = Some(ord);
                pos += 1;
            }
        }
        break;
    }

    if pos == start {
        return None;
    }
    total += group;
    let word_count = pos - start;
    Some(ParsedNum {
        value: total,
        end: pos,
        word_count,
        ordinal,
        single_zero: false,
        single_one: word_count == 1 && total == 1 && ordinal.is_none(),
        bare_scale,
    })
}

fn lookup_cardinal(w: &str) -> Option<NumKind> {
    Some(match w {
        "ноль" | "нуль" | "нуля" | "нулю" | "нулем" | "нуле" => NumKind::Zero,

        "один" | "одна" | "одно" | "одного" | "одной" | "одному" | "одним" | "одном" | "одну" => NumKind::Unit(1),
        "два" | "две" | "двух" | "двум" | "двумя" => NumKind::Unit(2),
        "три" | "трех" | "трем" | "тремя" => NumKind::Unit(3),
        "четыре" | "четырех" | "четырем" | "четырьмя" => NumKind::Unit(4),
        "пять" | "пяти" | "пятью" => NumKind::Unit(5),
        "шесть" | "шести" | "шестью" => NumKind::Unit(6),
        "семь" | "семи" | "семью" => NumKind::Unit(7),
        "восемь" | "восьми" | "восемью" | "восьмью" => NumKind::Unit(8),
        "девять" | "девяти" | "девятью" => NumKind::Unit(9),

        "десять" | "десяти" | "десятью" => NumKind::Teen(10),
        "одиннадцать" | "одиннадцати" | "одиннадцатью" => NumKind::Teen(11),
        "двенадцать" | "двенадцати" | "двенадцатью" => NumKind::Teen(12),
        "тринадцать" | "тринадцати" | "тринадцатью" => NumKind::Teen(13),
        "четырнадцать" | "четырнадцати" | "четырнадцатью" => NumKind::Teen(14),
        "пятнадцать" | "пятнадцати" | "пятнадцатью" => NumKind::Teen(15),
        "шестнадцать" | "шестнадцати" | "шестнадцатью" => NumKind::Teen(16),
        "семнадцать" | "семнадцати" | "семнадцатью" => NumKind::Teen(17),
        "восемнадцать" | "восемнадцати" | "восемнадцатью" => NumKind::Teen(18),
        "девятнадцать" | "девятнадцати" | "девятнадцатью" => NumKind::Teen(19),

        "двадцать" | "двадцати" | "двадцатью" => NumKind::Ten(20),
        "тридцать" | "тридцати" | "тридцатью" => NumKind::Ten(30),
        "сорок" | "сорока" => NumKind::Ten(40),
        "пятьдесят" | "пятидесяти" | "пятьюдесятью" => NumKind::Ten(50),
        "шестьдесят" | "шестидесяти" | "шестьюдесятью" => NumKind::Ten(60),
        "семьдесят" | "семидесяти" | "семьюдесятью" => NumKind::Ten(70),
        "восемьдесят" | "восьмидесяти" | "восемьюдесятью" | "восьмьюдесятью" => NumKind::Ten(80),
        "девяносто" | "девяноста" => NumKind::Ten(90),

        "сто" | "ста" => NumKind::Hundred(100),
        "двести" | "двухсот" | "двумстам" | "двумястами" | "двухстах" => NumKind::Hundred(200),
        "триста" | "трехсот" | "тремстам" | "тремястами" | "трехстах" => NumKind::Hundred(300),
        "четыреста" | "четырехсот" | "четыремстам" | "четырьмястами" | "четырехстах" => NumKind::Hundred(400),
        "пятьсот" | "пятисот" | "пятистам" | "пятьюстами" | "пятистах" => NumKind::Hundred(500),
        "шестьсот" | "шестисот" | "шестистам" | "шестьюстами" | "шестистах" => NumKind::Hundred(600),
        "семьсот" | "семисот" | "семистам" | "семьюстами" | "семистах" => NumKind::Hundred(700),
        "восемьсот" | "восьмисот" | "восьмистам" | "восемьюстами" | "восьмистах" => NumKind::Hundred(800),
        "девятьсот" | "девятисот" | "девятистам" | "девятьюстами" | "девятистах" => NumKind::Hundred(900),

        "тысяча" | "тысячу" => NumKind::Scale(1_000, true),
        "тысячи" | "тысяч" | "тысяче" | "тысячей" | "тысячью" | "тысячам" | "тысячами" | "тысячах" => NumKind::Scale(1_000, false),

        "миллион" => NumKind::Scale(1_000_000, true),
        "миллиона" | "миллионов" | "миллиону" | "миллионом" | "миллионе" | "миллионам" | "миллионами" | "миллионах" => {
            NumKind::Scale(1_000_000, false)
        }

        "миллиард" => NumKind::Scale(1_000_000_000, true),
        "миллиарда" | "миллиардов" | "миллиарду" | "миллиардом" | "миллиарде" | "миллиардам" | "миллиардами" | "миллиардах" => {
            NumKind::Scale(1_000_000_000, false)
        }

        _ => return None,
    })
}

fn lookup_ordinal(w: &str) -> Option<Ordinal> {
    // Special soft-stem ordinal "третий" / "третьего" / "третьей" ...
    if let Some(end) = w.strip_prefix("трет") {
        let (suffix, is_nom_masc) = match end {
            "ий" => ("-й", true),
            "ья" => ("-я", false),
            "ье" => ("-е", false),
            "ьего" => ("-го", false),
            "ьей" => ("-й", false),
            "ьему" => ("-му", false),
            "ьим" | "ьем" => ("-м", false),
            "ью" => ("-ю", false),
            "ьи" => ("-и", false),
            "ьих" => ("-х", false),
            "ьими" => ("-ми", false),
            _ => return None,
        };
        return Some(Ordinal { value: 3, kind: OrdKind::Unit, suffix, is_nom_masc });
    }

    const STEMS: &[(&str, u64, OrdKind)] = &[
        ("перв", 1, OrdKind::Unit),
        ("втор", 2, OrdKind::Unit),
        ("четверт", 4, OrdKind::Unit),
        ("пят", 5, OrdKind::Unit),
        ("шест", 6, OrdKind::Unit),
        ("седьм", 7, OrdKind::Unit),
        ("восьм", 8, OrdKind::Unit),
        ("девят", 9, OrdKind::Unit),
        ("десят", 10, OrdKind::Teen),
        ("одиннадцат", 11, OrdKind::Teen),
        ("двенадцат", 12, OrdKind::Teen),
        ("тринадцат", 13, OrdKind::Teen),
        ("четырнадцат", 14, OrdKind::Teen),
        ("пятнадцат", 15, OrdKind::Teen),
        ("шестнадцат", 16, OrdKind::Teen),
        ("семнадцат", 17, OrdKind::Teen),
        ("восемнадцат", 18, OrdKind::Teen),
        ("девятнадцат", 19, OrdKind::Teen),
        ("двадцат", 20, OrdKind::Ten),
        ("тридцат", 30, OrdKind::Ten),
        ("сороков", 40, OrdKind::Ten),
        ("пятидесят", 50, OrdKind::Ten),
        ("шестидесят", 60, OrdKind::Ten),
        ("семидесят", 70, OrdKind::Ten),
        ("восьмидесят", 80, OrdKind::Ten),
        ("девяност", 90, OrdKind::Ten),
        ("сот", 100, OrdKind::Hundred),
        ("двухсот", 200, OrdKind::Hundred),
        ("трехсот", 300, OrdKind::Hundred),
        ("четырехсот", 400, OrdKind::Hundred),
        ("пятисот", 500, OrdKind::Hundred),
        ("шестисот", 600, OrdKind::Hundred),
        ("семисот", 700, OrdKind::Hundred),
        ("восьмисот", 800, OrdKind::Hundred),
        ("девятисот", 900, OrdKind::Hundred),
        ("двухтысячн", 2000, OrdKind::Full),
    ];

    for &(stem, value, kind) in STEMS {
        let Some(end) = w.strip_prefix(stem) else { continue };
        let (suffix, is_nom_masc) = match end {
            "ый" | "ой" => ("-й", true),
            "ая" => ("-я", false),
            "ое" | "ые" => ("-е", false),
            "ого" => ("-го", false),
            "ому" => ("-му", false),
            "ым" | "ом" => ("-м", false),
            "ую" => ("-ю", false),
            "ых" => ("-х", false),
            "ыми" => ("-ми", false),
            _ => continue,
        };
        // Note: "-ой" can be masculine nominative ("второй", "шестой", "седьмой", "восьмой", "сороковой")
        // or feminine oblique ("первой", "тринадцатой"). Only treat as nominative masculine for stems
        // whose masculine nominative ends in "-ой" or "-ый".
        let nom_masc = if end == "ой" {
            matches!(stem, "втор" | "шест" | "седьм" | "восьм" | "сороков")
        } else {
            is_nom_masc
        };
        return Some(Ordinal { value, kind, suffix, is_nom_masc: nom_masc });
    }
    None
}

fn is_month_genitive(w: &str) -> bool {
    matches!(
        w,
        "января"
            | "февраля"
            | "марта"
            | "апреля"
            | "мая"
            | "июня"
            | "июля"
            | "августа"
            | "сентября"
            | "октября"
            | "ноября"
            | "декабря"
    )
}

fn is_percent(w: &str) -> bool {
    matches!(
        w,
        "процент" | "процента" | "процентов" | "проценту" | "процентом" | "проценте" | "процентам" | "процентами" | "процентах"
    )
}

fn is_numeric_cue(w: &str) -> bool {
    matches!(
        w,
        "порт"
            | "порту"
            | "порта"
            | "версия"
            | "версии"
            | "версию"
            | "номер"
            | "номером"
            | "номера"
            | "пункт"
            | "пункте"
            | "пункта"
            | "шаг"
            | "шаге"
            | "этап"
            | "этапе"
            | "уровень"
            | "уровня"
            | "глава"
            | "главе"
            | "раздел"
            | "разделе"
            | "строка"
            | "строке"
            | "строку"
            | "ошибка"
            | "код"
            | "канал"
            | "выход"
            | "вход"
            | "ядро"
            | "поток"
            | "gpu"
            | "cpu"
            | "гпу"
    )
}

fn is_unit_word(w: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "байт",
        "килобайт",
        "мегабайт",
        "гигабайт",
        "терабайт",
        "герц",
        "килогерц",
        "мегагерц",
        "гигагерц",
        "секунд",
        "миллисекунд",
        "микросекунд",
        "минут",
        "час",
        "рубл",
        "доллар",
        "евро",
        "пиксел",
        "бит",
        "ватт",
        "киловатт",
        "вольт",
        "ампер",
        "градус",
        "метр",
        "сантиметр",
        "миллиметр",
        "километр",
        "грамм",
        "килограмм",
        "тонн",
        "литр",
        "миллилитр",
        "штук",
        "поток",
        "токен",
        "ядр",
        "ядер",
        "запрос",
        "файл",
        "строк",
    ];
    if matches!(
        w,
        "кб" | "мб" | "гб" | "тб" | "гц" | "кгц" | "мгц" | "ггц" | "мс" | "с" | "kb" | "mb" | "gb" | "tb" | "hz" | "khz" | "mhz" | "ghz" | "ms" | "px"
    ) {
        return true;
    }
    PREFIXES.iter().any(|p| w.starts_with(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cardinals_and_compounds() {
        assert_eq!(normalize_ru("тридцать два мегабайта"), "32 мегабайта");
        assert_eq!(normalize_ru("четыре тысячи девяносто шесть"), "4096");
        assert_eq!(normalize_ru("двадцать пять процентов"), "25%");
        assert_eq!(normalize_ru("сто процентов."), "100%.");
        assert_eq!(normalize_ru("порт восемь тысяч семьсот шестьдесят пять"), "порт 8765");
        assert_eq!(normalize_ru("два миллиона триста тысяч"), "2300000");
        assert_eq!(normalize_ru("тысяча двадцать четыре байта"), "1024 байта");
        assert_eq!(normalize_ru("один гигабайт и ноль процентов"), "1 гигабайт и 0%");
        assert_eq!(normalize_ru("версия один, порт ноль"), "версия 1, порт 0");
    }

    #[test]
    fn ordinals_dates_and_years() {
        assert_eq!(normalize_ru("тринадцатого"), "13-го");
        assert_eq!(normalize_ru("двадцать второе"), "22-е");
        assert_eq!(normalize_ru("тридцать первого декабря"), "31 декабря");
        assert_eq!(normalize_ru("первого января"), "1 января");
        assert_eq!(normalize_ru("девятого мая"), "9 мая");
        assert_eq!(normalize_ru("две тысячи двадцать шестого"), "2026-го");
        assert_eq!(normalize_ru("две тысячи двадцать шестой"), "2026");
        assert_eq!(normalize_ru("две тысячи двадцать шестой год"), "2026 год");
        assert_eq!(normalize_ru("в две тысячи двадцать шестом году"), "в 2026-м году");
        assert_eq!(normalize_ru("пятого числа"), "5-го числа");
    }

    #[test]
    fn decimals_and_versions() {
        assert_eq!(normalize_ru("три точка двенадцать"), "3.12");
        assert_eq!(normalize_ru("три точка двенадцать точка один"), "3.12.1");
        assert_eq!(normalize_ru("ноль точка пять"), "0.5");
        assert_eq!(normalize_ru("ноль точка ноль пять"), "0.05");
        assert_eq!(normalize_ru("три целых пять десятых"), "3.5");
        assert_eq!(normalize_ru("ноль целых двадцать пять сотых"), "0.25");
        assert_eq!(normalize_ru("три точка пять процента"), "3.5%");
        // Punctuation prevents bogus decimal join.
        assert_eq!(normalize_ru("три. точка зрения"), "3. точка зрения");
    }

    #[test]
    fn false_positive_guards() {
        let unchanged = [
            "один из нас",
            "однажды",
            "раз в день",
            "ни одного",
            "первым делом",
            "во-первых, это быстро, а во-вторых, просто",
            "трижды",
            "дважды",
            "вдвоём",
            "всё равно",
            "пару раз",
            "несколько раз",
            "начать с нуля",
            "тысячи людей и миллионы пользователей",
            "в первую очередь",
            "на первый взгляд",
            "второй раз подряд",
            "RTX 3090, SHA-256, v4, 32 MB",
            "https://example.com/one/two file_v2.rs",
        ];
        for s in unchanged {
            assert_eq!(normalize_ru(s), s, "should stay unchanged: {s}");
        }
    }

    #[test]
    fn boundaries_and_punctuation_preserved() {
        assert_eq!(normalize_ru("два, пять, десять"), "2, 5, 10");
        assert_eq!(normalize_ru("два пять"), "2 5");
        assert_eq!(normalize_ru("двадцать тридцать"), "20 30");
        assert_eq!(normalize_ru("Тридцать два мегабайта!"), "32 мегабайта!");
        assert_eq!(normalize_ru("(двадцать пять процентов)"), "(25%)");
        assert_eq!(normalize_ru("двадцать два..."), "22...");
    }

    #[test]
    fn mode_off_is_identity() {
        assert_eq!(apply("тридцать два мегабайта", ItnMode::Off), "тридцать два мегабайта");
        assert_eq!(apply("тридцать два мегабайта", ItnMode::Ru), "32 мегабайта");
        assert_eq!(ItnMode::parse("off").unwrap(), ItnMode::Off);
        assert_eq!(ItnMode::parse("RU").unwrap(), ItnMode::Ru);
        assert!(ItnMode::parse("en").is_err());
    }
}
