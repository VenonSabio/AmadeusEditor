//! Subtitle import into a captions track.

use crate::app::Shared;

pub fn import_subtitles(sh: &mut Shared, path: &std::path::Path) {
    sh.status(format!("Legendas ainda não integradas: {}", path.display()));
}
