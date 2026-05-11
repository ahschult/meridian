//! LENEX 3.0 heat-sheet parser.
//!
//! Parses the subset of LENEX 3.0 required for heat-sheet import: events,
//! heats, lane entries, and athletes. Output elements (results) are ignored.
//!
//! Reference: FINA/World Aquatics LENEX 3.0 specification.

use std::collections::HashMap;

use quick_xml::events::{attributes::Attribute, Event};
use quick_xml::Reader;

// ── Domain types ──────────────────────────────────────────────────────────────

/// Swimming stroke, as represented in the LENEX `SWIMSTYLE` element.
#[derive(Debug, Clone, PartialEq)]
pub enum Stroke {
    Free,
    Back,
    Breast,
    Fly,
    /// Individual medley.
    Medley,
    /// Catch-all for relay or unrecognised values.
    Other(String),
}

impl Stroke {
    pub fn label(&self) -> &str {
        match self {
            Stroke::Free => "Free",
            Stroke::Back => "Back",
            Stroke::Breast => "Breast",
            Stroke::Fly => "Fly",
            Stroke::Medley => "IM",
            Stroke::Other(s) => s.as_str(),
        }
    }
}

impl std::fmt::Display for Stroke {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Gender code from the `EVENT` element.
#[derive(Debug, Clone, PartialEq)]
pub enum Gender {
    Male,
    Female,
    Mixed,
}

impl Gender {
    pub fn label(&self) -> &str {
        match self {
            Gender::Male => "Men",
            Gender::Female => "Women",
            Gender::Mixed => "Mixed",
        }
    }
}

impl std::fmt::Display for Gender {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// An athlete from the `ATHLETES` block.
#[derive(Debug, Clone)]
pub struct Athlete {
    pub id: u32,
    pub first_name: String,
    pub last_name: String,
    pub club: String,
    pub birth_date: Option<String>,
    pub gender: Option<Gender>,
}

impl Athlete {
    pub fn full_name(&self) -> String {
        format!("{} {}", self.first_name, self.last_name)
    }
}

/// A single lane entry within a heat.
#[derive(Debug, Clone)]
pub struct LaneEntry {
    pub lane: u8,
    pub athlete_id: u32,
    /// Seed time in seconds, `None` for NT / SCR / DNS.
    pub seed_time_s: Option<f64>,
}

/// A heat within an event.
#[derive(Debug, Clone)]
pub struct Heat {
    pub number: u32,
    pub entries: Vec<LaneEntry>,
}

/// A swim event within a session.
#[derive(Debug, Clone)]
pub struct SwimEvent {
    pub number: u32,
    pub distance: u32,
    pub stroke: Stroke,
    pub gender: Gender,
    pub heats: Vec<Heat>,
}

impl SwimEvent {
    /// Short display label, e.g. "Ev 3 — Men 100m Free".
    pub fn label(&self) -> String {
        format!(
            "Ev {} — {} {}m {}",
            self.number, self.gender, self.distance, self.stroke
        )
    }
}

/// The parsed heat sheet from a LENEX file.
#[derive(Debug, Clone)]
pub struct HeatSheet {
    pub meet_name: String,
    pub events: Vec<SwimEvent>,
    /// Athletes keyed by their `athleteid` attribute.
    pub athletes: HashMap<u32, Athlete>,
}

impl HeatSheet {
    /// Resolve the athlete for a lane entry, if present.
    pub fn athlete_for_entry(&self, entry: &LaneEntry) -> Option<&Athlete> {
        self.athletes.get(&entry.athlete_id)
    }
}

// ── Error ─────────────────────────────────────────────────────────────────────

/// Errors that can occur during LENEX parsing.
#[derive(Debug)]
pub enum LenexError {
    Xml(quick_xml::Error),
    /// The file contained no MEET element and no events.
    Empty,
}

impl std::fmt::Display for LenexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LenexError::Xml(e) => write!(f, "XML parse error: {e}"),
            LenexError::Empty => write!(f, "no MEET found in LENEX file"),
        }
    }
}

impl From<quick_xml::Error> for LenexError {
    fn from(e: quick_xml::Error) -> Self {
        LenexError::Xml(e)
    }
}

// ── Parser ────────────────────────────────────────────────────────────────────

/// Parse a LENEX 3.0 XML string into a [`HeatSheet`].
///
/// Only the first `MEET` element is processed. Relay events (entries with
/// no `athleteid`) are included in the structural output but will have
/// `athlete_id = 0` which won't resolve in the athletes map.
pub fn parse_lenex(xml: &str) -> Result<HeatSheet, LenexError> {
    let mut reader = Reader::from_str(xml);
    // Ignore whitespace-only text nodes between elements.
    reader.config_mut().trim_text(true);

    let mut meet_name = String::new();
    let mut events: Vec<SwimEvent> = Vec::new();
    let mut athletes: HashMap<u32, Athlete> = HashMap::new();

    let mut in_meet = false;
    let mut current_event: Option<SwimEvent> = None;
    let mut current_heat: Option<Heat> = None;

    loop {
        match reader.read_event()? {
            // Start and self-closing elements share the same attribute processing.
            Event::Start(ref e) | Event::Empty(ref e) => {
                match e.name().as_ref() {
                    b"MEET" => {
                        in_meet = true;
                        for attr in e.attributes().flatten() {
                            if attr.key.as_ref() == b"name" {
                                meet_name = read_attr(&attr);
                            }
                        }
                    }
                    b"EVENT" if in_meet => {
                        let mut number = 0u32;
                        let mut gender = Gender::Mixed;
                        for attr in e.attributes().flatten() {
                            match attr.key.as_ref() {
                                b"number" => number = parse_attr(&attr).unwrap_or(0),
                                b"gender" => gender = gender_from_str(&read_attr(&attr)),
                                _ => {}
                            }
                        }
                        current_event = Some(SwimEvent {
                            number,
                            distance: 0,
                            stroke: Stroke::Free,
                            gender,
                            heats: Vec::new(),
                        });
                    }
                    b"SWIMSTYLE" => {
                        if let Some(ev) = &mut current_event {
                            for attr in e.attributes().flatten() {
                                match attr.key.as_ref() {
                                    b"distance" => {
                                        ev.distance = parse_attr(&attr).unwrap_or(0);
                                    }
                                    b"stroke" => {
                                        ev.stroke = stroke_from_str(&read_attr(&attr));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    b"HEAT" if current_event.is_some() => {
                        let mut number = 0u32;
                        for attr in e.attributes().flatten() {
                            if attr.key.as_ref() == b"number" {
                                number = parse_attr(&attr).unwrap_or(0);
                            }
                        }
                        current_heat = Some(Heat { number, entries: Vec::new() });
                    }
                    b"ENTRY" => {
                        if let Some(heat) = &mut current_heat {
                            let mut lane = 0u8;
                            let mut athlete_id = 0u32;
                            let mut seed_time_s = None;
                            for attr in e.attributes().flatten() {
                                match attr.key.as_ref() {
                                    b"lane" => lane = parse_attr(&attr).unwrap_or(0),
                                    b"athleteid" => {
                                        athlete_id = parse_attr(&attr).unwrap_or(0);
                                    }
                                    b"entrytime" => {
                                        seed_time_s = parse_swim_time(&read_attr(&attr));
                                    }
                                    _ => {}
                                }
                            }
                            heat.entries.push(LaneEntry { lane, athlete_id, seed_time_s });
                        }
                    }
                    b"ATHLETE" => {
                        let mut id = 0u32;
                        let mut first_name = String::new();
                        let mut last_name = String::new();
                        let mut club = String::new();
                        let mut birth_date = None;
                        let mut gender = None;
                        for attr in e.attributes().flatten() {
                            match attr.key.as_ref() {
                                b"athleteid" => id = parse_attr(&attr).unwrap_or(0),
                                b"firstname" => first_name = read_attr(&attr),
                                b"lastname" => last_name = read_attr(&attr),
                                b"club" => club = read_attr(&attr),
                                b"birthdate" => birth_date = Some(read_attr(&attr)),
                                b"gender" => {
                                    gender = Some(gender_from_str(&read_attr(&attr)));
                                }
                                _ => {}
                            }
                        }
                        if id > 0 {
                            athletes.insert(
                                id,
                                Athlete { id, first_name, last_name, club, birth_date, gender },
                            );
                        }
                    }
                    _ => {}
                }
            }
            Event::End(ref e) => match e.name().as_ref() {
                b"HEAT" => {
                    if let Some(heat) = current_heat.take() {
                        if let Some(ev) = &mut current_event {
                            ev.heats.push(heat);
                        }
                    }
                }
                b"EVENT" => {
                    if let Some(ev) = current_event.take() {
                        events.push(ev);
                    }
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
    }

    if meet_name.is_empty() && events.is_empty() {
        return Err(LenexError::Empty);
    }

    Ok(HeatSheet { meet_name, events, athletes })
}

// ── Attribute helpers ─────────────────────────────────────────────────────────

/// Unescape and decode an attribute value to an owned `String`.
/// Returns an empty string if the value contains invalid XML escapes.
fn read_attr(attr: &Attribute<'_>) -> String {
    attr.unescape_value()
        .map(|v| v.into_owned())
        .unwrap_or_default()
}

/// Parse an attribute value into any `FromStr` type.
fn parse_attr<T: std::str::FromStr>(attr: &Attribute<'_>) -> Option<T> {
    attr.unescape_value().ok()?.parse().ok()
}

// ── Conversion helpers ────────────────────────────────────────────────────────

fn stroke_from_str(s: &str) -> Stroke {
    match s.to_uppercase().as_str() {
        "FREE" | "FREESTYLE" => Stroke::Free,
        "BACK" | "BACKSTROKE" => Stroke::Back,
        "BREAST" | "BREASTSTROKE" => Stroke::Breast,
        "FLY" | "BUTTERFLY" => Stroke::Fly,
        "MEDLEY" | "INDIVIDUAL_MEDLEY" => Stroke::Medley,
        other => Stroke::Other(other.to_string()),
    }
}

fn gender_from_str(s: &str) -> Gender {
    match s.to_uppercase().as_str() {
        "M" | "MALE" | "MEN" => Gender::Male,
        "F" | "FEMALE" | "WOMEN" => Gender::Female,
        _ => Gender::Mixed,
    }
}

/// Parse a swim time string in `"MM:SS.ss"` or `"SS.ss"` form to seconds.
/// Returns `None` for NT, NS, DQ, SCR, DNS, and empty strings.
pub fn parse_swim_time(s: &str) -> Option<f64> {
    let s = s.trim();
    if s.is_empty() || matches!(s, "NT" | "NS" | "DQ" | "SCR" | "DNS") {
        return None;
    }
    if let Some((minutes, rest)) = s.split_once(':') {
        let m: f64 = minutes.parse().ok()?;
        let sec: f64 = rest.parse().ok()?;
        Some(m * 60.0 + sec)
    } else {
        s.parse().ok()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal but structurally complete LENEX 3.0 fixture.
    const FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<LENEX version="3.0">
  <MEETS>
    <MEET name="Test Championship">
      <SESSIONS>
        <SESSION number="1">
          <EVENTS>
            <EVENT number="1" gender="M">
              <SWIMSTYLE distance="100" stroke="FREE"/>
              <HEATS>
                <HEAT number="1">
                  <ENTRIES>
                    <ENTRY lane="4" athleteid="1" entrytime="52.50"/>
                    <ENTRY lane="5" athleteid="2" entrytime="NT"/>
                  </ENTRIES>
                </HEAT>
              </HEATS>
            </EVENT>
            <EVENT number="2" gender="F">
              <SWIMSTYLE distance="200" stroke="BACK"/>
              <HEATS>
                <HEAT number="1">
                  <ENTRIES>
                    <ENTRY lane="3" athleteid="3" entrytime="2:20.50"/>
                  </ENTRIES>
                </HEAT>
                <HEAT number="2">
                  <ENTRIES>
                    <ENTRY lane="4" athleteid="4" entrytime="2:18.00"/>
                  </ENTRIES>
                </HEAT>
              </HEATS>
            </EVENT>
          </EVENTS>
        </SESSION>
      </SESSIONS>
      <ATHLETES>
        <ATHLETE athleteid="1" firstname="Alex" lastname="Smith"
                 club="BEST" gender="M" birthdate="2000-03-15"/>
        <ATHLETE athleteid="2" firstname="Jordan" lastname="Lee"
                 club="BEST" gender="M"/>
        <ATHLETE athleteid="3" firstname="Jane" lastname="Doe"
                 club="FAST" gender="F"/>
        <ATHLETE athleteid="4" firstname="Sam" lastname="Jones"
                 club="FAST" gender="F"/>
      </ATHLETES>
    </MEET>
  </MEETS>
</LENEX>"#;

    #[test]
    fn top_level_fields() {
        let sheet = parse_lenex(FIXTURE).expect("parse failed");
        assert_eq!(sheet.meet_name, "Test Championship");
        assert_eq!(sheet.events.len(), 2);
        assert_eq!(sheet.athletes.len(), 4);
    }

    #[test]
    fn event_attributes() {
        let sheet = parse_lenex(FIXTURE).unwrap();
        let ev = &sheet.events[0];
        assert_eq!(ev.number, 1);
        assert_eq!(ev.distance, 100);
        assert_eq!(ev.stroke, Stroke::Free);
        assert_eq!(ev.gender, Gender::Male);
    }

    #[test]
    fn heat_structure() {
        let sheet = parse_lenex(FIXTURE).unwrap();
        // Ev 1: 1 heat
        assert_eq!(sheet.events[0].heats.len(), 1);
        // Ev 2: 2 heats
        assert_eq!(sheet.events[1].heats.len(), 2);
    }

    #[test]
    fn entry_fields() {
        let sheet = parse_lenex(FIXTURE).unwrap();
        let entry = &sheet.events[0].heats[0].entries[0];
        assert_eq!(entry.lane, 4);
        assert_eq!(entry.athlete_id, 1);
        let t = entry.seed_time_s.expect("should have seed time");
        assert!((t - 52.50).abs() < 0.001, "expected 52.50, got {t}");
    }

    #[test]
    fn nt_seed_time_is_none() {
        let sheet = parse_lenex(FIXTURE).unwrap();
        let entry = &sheet.events[0].heats[0].entries[1];
        assert!(entry.seed_time_s.is_none());
    }

    #[test]
    fn minute_time_parsed() {
        let sheet = parse_lenex(FIXTURE).unwrap();
        let entry = &sheet.events[1].heats[0].entries[0];
        let t = entry.seed_time_s.unwrap();
        assert!((t - 140.50).abs() < 0.001, "expected 140.50, got {t}");
    }

    #[test]
    fn athlete_fields() {
        let sheet = parse_lenex(FIXTURE).unwrap();
        let a = sheet.athletes.get(&1).expect("athlete 1 missing");
        assert_eq!(a.first_name, "Alex");
        assert_eq!(a.last_name, "Smith");
        assert_eq!(a.club, "BEST");
        assert_eq!(a.birth_date.as_deref(), Some("2000-03-15"));
        assert_eq!(a.full_name(), "Alex Smith");
    }

    #[test]
    fn athlete_for_entry() {
        let sheet = parse_lenex(FIXTURE).unwrap();
        let entry = &sheet.events[1].heats[0].entries[0];
        let athlete = sheet.athlete_for_entry(entry).expect("should resolve");
        assert_eq!(athlete.full_name(), "Jane Doe");
    }

    #[test]
    fn event_label_format() {
        let sheet = parse_lenex(FIXTURE).unwrap();
        assert_eq!(sheet.events[0].label(), "Ev 1 — Men 100m Free");
        assert_eq!(sheet.events[1].label(), "Ev 2 — Women 200m Back");
    }

    #[test]
    fn swim_time_formats() {
        assert!((parse_swim_time("52.50").unwrap() - 52.50).abs() < 0.001);
        assert!((parse_swim_time("1:52.50").unwrap() - 112.50).abs() < 0.001);
        assert!((parse_swim_time("2:20.50").unwrap() - 140.50).abs() < 0.001);
        assert!(parse_swim_time("NT").is_none());
        assert!(parse_swim_time("NS").is_none());
        assert!(parse_swim_time("DQ").is_none());
        assert!(parse_swim_time("SCR").is_none());
        assert!(parse_swim_time("").is_none());
    }

    #[test]
    fn empty_xml_is_error() {
        assert!(parse_lenex("<root/>").is_err());
    }

    #[test]
    fn athletes_without_meet_not_error() {
        // A MEET with no events but with athletes is still valid.
        let xml = r#"<LENEX version="3.0"><MEETS><MEET name="Empty">
          <ATHLETES>
            <ATHLETE athleteid="1" firstname="X" lastname="Y" club="Z" gender="M"/>
          </ATHLETES>
        </MEET></MEETS></LENEX>"#;
        let sheet = parse_lenex(xml).unwrap();
        assert_eq!(sheet.meet_name, "Empty");
        assert_eq!(sheet.athletes.len(), 1);
    }
}
