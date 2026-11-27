use super::Dispatcher;

/// Concurrency of host-staged session operations, from dispatch to receipt.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum StagingLoad {
    Solo,
    Overlapping,
}

impl StagingLoad {
    pub(super) fn from_peak(peak: usize) -> Self {
        if peak > 1 {
            Self::Overlapping
        } else {
            Self::Solo
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Solo => "solo",
            Self::Overlapping => "overlapping",
        }
    }
}

impl Dispatcher {
    fn active_staging(&self) -> usize {
        self.relocations.len()
            + self
                .residents
                .values()
                .filter(|r| r.staging_peak > 0)
                .count()
    }

    pub(super) fn next_staging_load(&self) -> StagingLoad {
        StagingLoad::from_peak(self.active_staging() + 1)
    }

    // Record overlap for the earlier participants even if they receive their ACK last.
    pub(super) fn begin_staging(&mut self) -> usize {
        let active = self.active_staging() + 1;
        for grant in self.relocations.values_mut() {
            grant.staging_peak = grant.staging_peak.max(active);
        }
        for resident in self.residents.values_mut().filter(|r| r.staging_peak > 0) {
            resident.staging_peak = resident.staging_peak.max(active);
        }
        active
    }
}
