use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

static PROCESS: LazyLock<u64> = LazyLock::new(|| RandomState::new().hash_one(std::process::id()));
static NEXT: AtomicU64 = AtomicU64::new(0);

/// An id for a tool call the provider left unnamed. The random part keeps it
/// unique in a conversation that is stored and resumed by another process.
pub(super) fn generate_tool_id() -> String {
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("tooluse_{:016x}{n:08x}", *PROCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_differ_and_fit_every_provider() {
        let (a, b) = (generate_tool_id(), generate_tool_id());
        assert_ne!(a, b);
        assert_eq!(a[..24], b[..24]);
        // OpenAI caps tool call ids at 40 characters.
        assert!(a.len() <= 40);
    }
}
