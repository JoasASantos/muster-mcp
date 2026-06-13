//! Content classification.
//!
//! Hard premise from the spec: *classify every piece of content as
//! re-fetchable, durable, or reasoning before deciding what to keep.*
//!
//! - **Re-fetchable** — tool output. Can be regenerated on demand, so it is
//!   discarded rather than stored in the blackboard / replay payloads.
//! - **Durable** — decisions and findings. Cheap to keep, expensive to lose;
//!   always persisted.
//! - **Reasoning** — chain-of-thought. Does not compress without loss, so it is
//!   persisted verbatim when kept at all.
//!
//! Producers usually know what they emit, so the primary path is tagging
//! content with a [`ContentKind`]. For untagged free text a small heuristic
//! ([`Classifier::heuristic`]) provides a best-effort guess.

use serde::{Deserialize, Serialize};

/// The three retention classes every piece of content falls into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentClass {
    /// Regenerable on demand (tool output). Discarded.
    ReFetchable,
    /// Decisions and findings. Persisted.
    Durable,
    /// Chain-of-thought. Persisted verbatim, never lossily compressed.
    Reasoning,
}

/// What to do with a piece of content once classified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetentionPolicy {
    /// Drop it; it can be re-fetched.
    Discard,
    /// Store it (may be summarized/compressed downstream).
    Persist,
    /// Store it byte-for-byte; compression would lose signal.
    PersistVerbatim,
}

impl ContentClass {
    /// The retention policy implied by this class.
    pub fn retention(self) -> RetentionPolicy {
        match self {
            ContentClass::ReFetchable => RetentionPolicy::Discard,
            ContentClass::Durable => RetentionPolicy::Persist,
            ContentClass::Reasoning => RetentionPolicy::PersistVerbatim,
        }
    }

    /// Whether content of this class should be persisted at all.
    pub fn should_persist(self) -> bool {
        !matches!(self.retention(), RetentionPolicy::Discard)
    }
}

/// A producer-supplied tag describing what a piece of content *is*. This is the
/// reliable signal; [`ContentClass`] is derived from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ContentKind {
    /// Raw output of a tool / API call. Re-fetchable.
    ToolOutput,
    /// A decision made by an agent. Durable.
    Decision,
    /// A finding / conclusion. Durable.
    Finding,
    /// Free-form chain-of-thought. Reasoning.
    Reasoning,
    /// Unknown; fall back to the heuristic.
    #[default]
    Other,
}

/// Maps content to its [`ContentClass`].
///
/// The default classifier trusts an explicit [`ContentKind`] when present and
/// otherwise applies a cheap textual heuristic.
#[derive(Debug, Clone, Copy, Default)]
pub struct Classifier;

impl Classifier {
    /// Classify by explicit producer tag. `Other` defers to the heuristic over
    /// the supplied text.
    pub fn classify(&self, kind: ContentKind, text: &str) -> ContentClass {
        match kind {
            ContentKind::ToolOutput => ContentClass::ReFetchable,
            ContentKind::Decision | ContentKind::Finding => ContentClass::Durable,
            ContentKind::Reasoning => ContentClass::Reasoning,
            ContentKind::Other => self.heuristic(text),
        }
    }

    /// Best-effort classification of untagged text.
    ///
    /// Intentionally conservative: when in doubt we treat content as `Durable`
    /// (persist) rather than risk discarding something that mattered.
    pub fn heuristic(&self, text: &str) -> ContentClass {
        let t = text.trim_start();
        let lower = t.to_ascii_lowercase();

        // Structured blobs (JSON / logs / large dumps) read as tool output.
        let looks_structured = t.starts_with('{')
            || t.starts_with('[')
            || lower.contains("http/1.1")
            || lower.contains("traceback (most recent call last)");
        if looks_structured {
            return ContentClass::ReFetchable;
        }

        // Deliberative language reads as reasoning.
        const REASONING_CUES: [&str; 6] = [
            "because",
            "therefore",
            "let me think",
            "step by step",
            "on the other hand",
            "i suspect",
        ];
        if REASONING_CUES.iter().any(|c| lower.contains(c)) {
            return ContentClass::Reasoning;
        }

        ContentClass::Durable
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tagged_kinds_map_to_expected_classes() {
        let c = Classifier;
        assert_eq!(
            c.classify(ContentKind::ToolOutput, ""),
            ContentClass::ReFetchable
        );
        assert_eq!(c.classify(ContentKind::Decision, ""), ContentClass::Durable);
        assert_eq!(c.classify(ContentKind::Finding, ""), ContentClass::Durable);
        assert_eq!(
            c.classify(ContentKind::Reasoning, ""),
            ContentClass::Reasoning
        );
    }

    #[test]
    fn retention_follows_class() {
        assert_eq!(
            ContentClass::ReFetchable.retention(),
            RetentionPolicy::Discard
        );
        assert_eq!(ContentClass::Durable.retention(), RetentionPolicy::Persist);
        assert_eq!(
            ContentClass::Reasoning.retention(),
            RetentionPolicy::PersistVerbatim
        );
        assert!(!ContentClass::ReFetchable.should_persist());
        assert!(ContentClass::Durable.should_persist());
    }

    #[test]
    fn heuristic_detects_structured_and_reasoning() {
        let c = Classifier;
        assert_eq!(c.heuristic("{\"a\":1}"), ContentClass::ReFetchable);
        assert_eq!(
            c.heuristic("Therefore we should retry the request"),
            ContentClass::Reasoning
        );
        assert_eq!(
            c.heuristic("Auth uses JWT in the gateway"),
            ContentClass::Durable
        );
    }
}
